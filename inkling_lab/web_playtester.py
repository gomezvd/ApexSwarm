"""Interactive Playwright Playtester & Surgical Harness Step Engine for ApexSwarm.

Provides:
- ``PlaytestReport`` & ``interactive_playtest``: headless Chromium two-frame interactive
  playtest with offline Three.js r160 routing, automatic Start/Play trigger, keyboard +
  canvas mouse-drag simulation, HUD occlusion measurement, and Pillow frame-delta metrics.
- ``apply_surgical_blocks``: exact + whitespace-tolerant ``SEARCH/REPLACE`` patch applier
  with safe complete-HTML fallback.
- ``run_harness_step``: powers ``POST /v1/apex/harness_step`` with zero-token health checks,
  targeted runtime crash repair, and monotonic Vision-gated visual/UX polish.
"""

from __future__ import annotations

import sys

import asyncio
import atexit
import base64
import weakref
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import io
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.parse

from inkling_lab import visual_judge
from inkling_lab.routing import validate_web_artifact
try:
    from inkling_lab.studio_browser_lab import resolve_local_three_asset as _resolve_local_three_asset
except Exception:  # pragma: no cover - defensive fallback if studio_browser_lab unavailable
    _resolve_local_three_asset = None  # type: ignore[assignment]


def _accumulate_usage(agg: dict[str, int], sample: Any) -> None:
    """Safely sum token usage across repair, polish, and visual-judge calls."""
    if not isinstance(sample, dict):
        return
    p = int(sample.get("prompt_tokens") or 0)
    c = int(sample.get("completion_tokens") or 0)
    t = int(sample.get("swarm_total_tokens") or sample.get("total_tokens") or (p + c))
    agg["prompt_tokens"] = agg.get("prompt_tokens", 0) + p
    agg["completion_tokens"] = agg.get("completion_tokens", 0) + c
    agg["total_tokens"] = agg.get("total_tokens", 0) + t
    agg["swarm_total_tokens"] = agg["total_tokens"]

_BLANK_STDDEV_THRESHOLD = 4.5
_BLANK_FALLBACK_BYTES = 4500
_MAX_CAPTURED_ERRORS = 12
_MAX_ERROR_CHARS = 1200

_DEFAULT_THREE_JS_PATHS = (
    Path(__file__).resolve().parents[1] / "assets" / "webgl" / "three-r160" / "three.min.js",
    Path(__file__).resolve().parents[2] / "assets" / "webgl" / "three-r160" / "three.min.js",
    Path.home() / "Documents" / "next-lm_v1.0" / "assets" / "webgl" / "three-r160" / "three.min.js",
    Path.home() / "next-lm_v1.0" / "assets" / "webgl" / "three-r160" / "three.min.js",
)
_CACHED_THREE_JS_BYTES: bytes | None = None
_THREE_JS_PROBED: bool = False


@dataclass
class PlaytestReport:
    """Interactive two-frame Playwright verification report for an HTML5/SVG artifact."""

    ok: bool
    console_errors: list[str] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    is_blank: bool = True
    frame_delta: float = 0.0
    color_std: float = 0.0
    hud_overlap_ratio: float = 0.0
    dom_summary: str = ""
    frame_t0_b64: str = ""
    frame_t1_b64: str = ""
    elapsed_ms: float = 0.0
    error: str = ""
    canvas_non_zero_px: int = 0
    canvas_moved: bool = False


def playtest_to_compact_dict(report: PlaytestReport) -> dict[str, Any]:
    """Serialize ``PlaytestReport`` without large base64 frame payloads for API responses."""
    return {
        "ok": bool(report.ok),
        "console_errors": list(report.console_errors),
        "page_errors": list(report.page_errors),
        "is_blank": bool(report.is_blank),
        "frame_delta": float(report.frame_delta),
        "color_std": float(report.color_std),
        "hud_overlap_ratio": float(report.hud_overlap_ratio),
        "dom_summary": str(report.dom_summary),
        "elapsed_ms": float(report.elapsed_ms),
        "error": str(report.error),
        "canvas_non_zero_px": int(report.canvas_non_zero_px),
        "canvas_moved": bool(report.canvas_moved),
    }


def _load_async_playwright() -> Any | None:
    """Lazily import ``playwright.async_api.async_playwright``; return None if unavailable."""
    try:
        from playwright.async_api import async_playwright

        return async_playwright
    except Exception:
        return None


def _get_local_three_js_bytes() -> bytes | None:
    """Load and memoize local ``three.min.js`` bytes for 0ms offline route fulfillment."""
    global _CACHED_THREE_JS_BYTES, _THREE_JS_PROBED
    if _THREE_JS_PROBED:
        return _CACHED_THREE_JS_BYTES
    _THREE_JS_PROBED = True
    for candidate in _DEFAULT_THREE_JS_PATHS:
        try:
            if candidate.is_file():
                _CACHED_THREE_JS_BYTES = candidate.read_bytes()
                break
        except Exception:
            continue
    return _CACHED_THREE_JS_BYTES


def _is_classic_three_bundle_url(url: str) -> bool:
    """Return True iff ``url`` requests a classic non-module ``three.js`` / ``three.min.js`` bundle."""
    try:
        parsed = urllib.parse.urlsplit(url or "")
        path_l = (parsed.path or "").lower()
    except Exception:
        path_l = (url or "").split("?", 1)[0].lower()
    if not path_l:
        return False
    if any(seg in path_l for seg in ("/addons/", "/jsm/", "/examples/")):
        return False
    fname = path_l.rsplit("/", 1)[-1]
    if "module" in fname:
        return False
    return fname in ("three.min.js", "three.js")


def _compute_frames_metrics(t0_bytes: bytes, t1_bytes: bytes) -> tuple[bool, float, float]:
    """Return ``(is_blank, frame_delta, color_std)`` from ``t0`` and ``t1`` JPEG buffers."""
    active_bytes = t1_bytes or t0_bytes
    if not active_bytes:
        return True, 0.0, 0.0
    try:
        from PIL import Image, ImageChops, ImageStat

        with Image.open(io.BytesIO(active_bytes)) as im1:
            rgb1 = im1.convert("RGB")
            stat1 = ImageStat.Stat(rgb1)
            stddevs = list(stat1.stddev or [0.0, 0.0, 0.0])
            color_std = round(float(max(stddevs)) if stddevs else 0.0, 2)
            is_blank = color_std < _BLANK_STDDEV_THRESHOLD

            frame_delta = 0.0
            if t0_bytes and t1_bytes:
                with Image.open(io.BytesIO(t0_bytes)) as im0:
                    rgb0 = im0.convert("RGB")
                    if rgb0.size != rgb1.size:
                        rgb0 = rgb0.resize(rgb1.size)
                    diff = ImageChops.difference(rgb0, rgb1)
                    diff_stat = ImageStat.Stat(diff)
                    means = list(diff_stat.mean or [0.0, 0.0, 0.0])
                    frame_delta = round(float(sum(means) / len(means)) if means else 0.0, 3)

            return is_blank, frame_delta, color_std
    except Exception:
        is_blank = len(active_bytes) < _BLANK_FALLBACK_BYTES
        approx_std = round(min(100.0, len(active_bytes) / 500.0), 2)
        delta_fallback = 1.0 if (t0_bytes and t1_bytes and t0_bytes != t1_bytes) else 0.0
        return is_blank, delta_fallback, approx_std


_WAIT_TWO_RAF_JS = """
() => new Promise((resolve) => {
    let settled = false;
    const finish = () => {
        if (!settled) {
            settled = true;
            resolve(true);
        }
    };
    setTimeout(finish, 180);
    if (typeof requestAnimationFrame === 'function') {
        requestAnimationFrame(() => requestAnimationFrame(finish));
    } else {
        finish();
    }
})
"""

_FIND_START_BUTTON_JS = """
() => {
    const includeRe = /\\b(start|play|begin|iniciar|jugar|launch)\\b/i;
    const excludeRe = /\\b(reset|restart)\\b/i;

    const isVisible = (el) => {
        if (!el || typeof el.getBoundingClientRect !== 'function') return false;
        const cs = window.getComputedStyle(el);
        if (!cs || cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') <= 0.05) {
            return false;
        }
        const r = el.getBoundingClientRect();
        return r.width >= 8 && r.height >= 8 && r.bottom > 0 && r.right > 0 &&
               r.top < window.innerHeight && r.left < window.innerWidth;
    };

    const labelOf = (el) => {
        const parts = [
            el.innerText || '',
            el.textContent || '',
            el.getAttribute('aria-label') || '',
            el.getAttribute('value') || '',
            el.getAttribute('title') || ''
        ];
        return parts.join(' ').replace(/\\s+/g, ' ').trim();
    };

    for (const old of document.querySelectorAll('[data-apex-start-target]')) {
        old.removeAttribute('data-apex-start-target');
    }

    const primaryCandidates = Array.from(document.querySelectorAll(
        'button, [role="button"], input[type="button"], input[type="submit"], a'
    ));
    const secondaryCandidates = Array.from(document.querySelectorAll(
        '[id*="start" i], [id*="play" i], [class*="start" i]'
    ));

    for (const group of [primaryCandidates, secondaryCandidates]) {
        for (const el of group) {
            if (!isVisible(el)) continue;
            if (group === secondaryCandidates && el.querySelector('button, [role="button"]')) {
                continue;
            }
            const label = labelOf(el);
            if (!label || label.length > 120) continue;
            if (includeRe.test(label) && !excludeRe.test(label)) {
                el.setAttribute('data-apex-start-target', '1');
                const r = el.getBoundingClientRect();
                return {
                    found: true,
                    x: Math.max(2, Math.min(window.innerWidth - 2, r.left + r.width / 2)),
                    y: Math.max(2, Math.min(window.innerHeight - 2, r.top + r.height / 2)),
                    label: label.slice(0, 60)
                };
            }
        }
    }
    return { found: false, x: 0, y: 0, label: '' };
}
"""

_PRIMARY_SURFACE_RECT_JS = """
() => {
    let best = null;
    let bestArea = 0;
    for (const el of document.querySelectorAll('canvas, svg')) {
        const cs = window.getComputedStyle(el);
        if (!cs || cs.display === 'none' || cs.visibility === 'hidden') continue;
        const r = el.getBoundingClientRect();
        const area = Math.max(0, r.width) * Math.max(0, r.height);
        if (area > bestArea) {
            bestArea = area;
            best = r;
        }
    }
    if (best && bestArea > 400) {
        return {
            hasSurface: true,
            left: best.left,
            top: best.top,
            width: best.width,
            height: best.height
        };
    }
    return {
        hasSurface: false,
        left: 0,
        top: 0,
        width: window.innerWidth || 1024,
        height: window.innerHeight || 640
    };
}
"""

_POST_PLAYTEST_TELEMETRY_JS = """
() => {
    const canvases = document.querySelectorAll('canvas').length;
    const svgs = document.querySelectorAll('svg').length;
    const controls = document.querySelectorAll(
        'button, input, select, textarea, a[href], [role="button"], [role="slider"]'
    ).length;
    const rawText = (document.body && document.body.innerText) ? document.body.innerText : '';
    const text = rawText.replace(/\\s+/g, ' ').trim().slice(0, 300);

    let surface = null;
    let surfaceArea = 0;
    for (const el of document.querySelectorAll('canvas, svg')) {
        const cs = window.getComputedStyle(el);
        if (!cs || cs.display === 'none' || cs.visibility === 'hidden') continue;
        const r = el.getBoundingClientRect();
        const area = Math.max(0, r.width) * Math.max(0, r.height);
        if (area > surfaceArea) {
            surfaceArea = area;
            surface = el;
        }
    }

    const sRect = surface
        ? surface.getBoundingClientRect()
        : { left: 0, top: 0, width: window.innerWidth || 1024, height: window.innerHeight || 640 };

    const parseBgAlpha = (bg) => {
        if (!bg || bg === 'transparent') return 0.0;
        const rgba = bg.match(/rgba\\(\\s*\\d+\\s*,\\s*\\d+\\s*,\\s*\\d+\\s*,\\s*([0-9.]+)\\s*\\)/i);
        if (rgba) return parseFloat(rgba[1]) || 0.0;
        if (/^rgb\\(/i.test(bg)) return 1.0;
        return 0.0;
    };

    let hudOverlap = 0.0;
    if (sRect.width >= 32 && sRect.height >= 32) {
        const scale = Math.SQRT1_2;
        const x0 = sRect.left + sRect.width * (1.0 - scale) * 0.5;
        const y0 = sRect.top + sRect.height * (1.0 - scale) * 0.5;
        const cw = sRect.width * scale;
        const ch = sRect.height * scale;
        const gridN = 10;
        let occluded = 0;
        let sampled = 0;

        for (let gy = 0; gy < gridN; gy++) {
            const py = y0 + ((gy + 0.5) / gridN) * ch;
            if (py < 0 || py >= window.innerHeight) continue;
            for (let gx = 0; gx < gridN; gx++) {
                const px = x0 + ((gx + 0.5) / gridN) * cw;
                if (px < 0 || px >= window.innerWidth) continue;
                sampled++;
                const stack = document.elementsFromPoint(px, py);
                let pointOccluded = false;
                for (const hit of stack) {
                    if (hit === surface || hit === document.body || hit === document.documentElement) {
                        break;
                    }
                    if (surface && surface.contains(hit)) {
                        break;
                    }
                    let cur = hit;
                    let inPositionedHud = false;
                    let maxOpaqueAlpha = 0.0;
                    let hiddenAncestor = false;
                    while (cur && cur !== document.body && cur !== document.documentElement) {
                        if (cur === surface) break;
                        const cs = window.getComputedStyle(cur);
                        if (!cs || cs.display === 'none' || cs.visibility === 'hidden' || parseFloat(cs.opacity || '1') <= 0.12) {
                            hiddenAncestor = true;
                            break;
                        }
                        if (cs.position === 'fixed' || cs.position === 'absolute') {
                            inPositionedHud = true;
                        }
                        const op = parseFloat(cs.opacity || '1');
                        let alpha = parseBgAlpha(cs.backgroundColor) * op;
                        if (cs.backgroundImage && cs.backgroundImage !== 'none') {
                            alpha = Math.max(alpha, 0.75 * op);
                        }
                        if (cur.tagName === 'BUTTON' || cur.tagName === 'INPUT' || cur.tagName === 'SELECT') {
                            alpha = Math.max(alpha, 0.85 * op);
                        }
                        if (alpha > maxOpaqueAlpha) maxOpaqueAlpha = alpha;
                        cur = cur.parentElement;
                    }
                    if (!hiddenAncestor && inPositionedHud && maxOpaqueAlpha >= 0.22) {
                        pointOccluded = true;
                        break;
                    }
                }
                if (pointOccluded) occluded++;
            }
        }
        if (sampled > 0) {
            hudOverlap = Math.round((occluded / sampled) * 1000) / 1000;
        }
    }

    return {
        canvases,
        svgs,
        controls,
        text,
        hudOverlap
    };
}
"""



_WARM_PW_BY_LOOP: dict[int, tuple[Any, Any]] = {}
_WARM_PW_LOOPS: dict[int, weakref.ReferenceType[asyncio.AbstractEventLoop]] = {}
_WARM_PW_LOCKS: dict[int, asyncio.Lock] = {}


def _prune_closed_warm_loops() -> None:
    """Drop cached entries whose event loop has already been closed or garbage-collected."""
    for lid in list(_WARM_PW_BY_LOOP.keys()):
        ref = _WARM_PW_LOOPS.get(lid)
        lp = ref() if ref is not None else None
        if lp is None or lp.is_closed():
            _WARM_PW_BY_LOOP.pop(lid, None)
            _WARM_PW_LOOPS.pop(lid, None)
            _WARM_PW_LOCKS.pop(lid, None)


async def close_warm_browsers(loop_id: int | None = None) -> None:
    """Cleanly close cached warm Chromium browser(s) and stop Playwright driver(s)."""
    targets = [loop_id] if loop_id is not None else list(_WARM_PW_BY_LOOP.keys())
    for lid in targets:
        entry = _WARM_PW_BY_LOOP.pop(lid, None)
        _WARM_PW_LOOPS.pop(lid, None)
        _WARM_PW_LOCKS.pop(lid, None)
        if entry is None:
            continue
        pw, br = entry
        try:
            await asyncio.wait_for(br.close(), timeout=2.0)
        except Exception:
            pass
        try:
            await asyncio.wait_for(pw.stop(), timeout=2.0)
        except Exception:
            pass


def _shutdown_warm_browsers_atexit() -> None:
    """Best-effort interpreter-exit cleanup so warm Chromium processes never leak."""
    entries = list(_WARM_PW_BY_LOOP.items())
    _WARM_PW_BY_LOOP.clear()
    _WARM_PW_LOOPS.clear()
    _WARM_PW_LOCKS.clear()
    for _lid, (pw, br) in entries:
        try:
            loop = asyncio.new_event_loop()
            try:
                loop.run_until_complete(asyncio.wait_for(br.close(), timeout=1.5))
            except Exception:
                pass
            try:
                loop.run_until_complete(asyncio.wait_for(pw.stop(), timeout=1.5))
            except Exception:
                pass
            finally:
                loop.close()
        except Exception:
            pass


atexit.register(_shutdown_warm_browsers_atexit)

_CANVAS_SNAP_JS = """
() => {
    const all = Array.from(document.querySelectorAll('canvas'));
    let c = null, bestA = -1;
    for (const el of all) {
        const a = (el.width || 0) * (el.height || 0);
        if (a > bestA) { bestA = a; c = el; }
    }
    if (!c) return { has: false, nz: 0, sig: '' };
    try {
        const ctx = c.getContext('2d');
        if (ctx && c.width > 0 && c.height > 0) {
            const w = Math.min(c.width, 320);
            const h = Math.min(c.height, 320);
            const d = ctx.getImageData(0, 0, w, h).data;
            let nz = 0, sum = 0;
            for (let i = 0; i < d.length; i += 16) {
                const v = d[i] + d[i + 1] + d[i + 2];
                if (v > 20) nz++;
                sum += v;
            }
            return { has: true, nz, sum, sig: c.toDataURL().slice(0, 1800) };
        }
        return { has: true, nz: c.width * c.height > 0 ? 1 : 0, sum: 0, sig: c.toDataURL().slice(0, 1800) };
    } catch (_e) {
        return { has: true, nz: 0, sum: 0, sig: '' };
    }
}
"""


async def _acquire_warm_browser(async_playwright: Any) -> Any | None:
    """Return a cached warm Chromium browser for the current event loop (cuts ~2.5s cold-start)."""
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return None
    if os.environ.get("APEX_PLAYTEST_WARM_BROWSER", "1").strip().lower() in ("0", "false", "no"):
        return None
    _prune_closed_warm_loops()
    running_loop = asyncio.get_running_loop()
    if running_loop.is_closed():
        return None
    loop_id = id(running_loop)
    lock = _WARM_PW_LOCKS.setdefault(loop_id, asyncio.Lock())
    async with lock:
        cached = _WARM_PW_BY_LOOP.get(loop_id)
        if cached is not None:
            _pw, _br = cached
            try:
                if _br.is_connected():
                    return _br
            except Exception:
                pass
            _WARM_PW_BY_LOOP.pop(loop_id, None)
            _WARM_PW_LOOPS.pop(loop_id, None)
            try:
                await asyncio.wait_for(_pw.stop(), timeout=1.5)
            except Exception:
                pass
        launch_args = (
            ["--use-gl=angle", "--use-angle=metal", "--enable-webgl", "--ignore-gpu-blocklist", "--enable-gpu-rasterization"]
            if sys.platform == "darwin"
            else ["--enable-webgl", "--ignore-gpu-blocklist"]
        )
        pw = await async_playwright().start()
        br = await pw.chromium.launch(headless=True, args=launch_args)
        _WARM_PW_BY_LOOP[loop_id] = (pw, br)
        _WARM_PW_LOOPS[loop_id] = weakref.ref(running_loop)
        return br


async def interactive_playtest(
    artifact: str,
    kind: str = "web_app",
    timeout_sec: float = 10.0,
    viewport: tuple[int, int] = (1024, 640),
) -> PlaytestReport:
    """Run an interactive two-frame Playwright playtest on an HTML5/SVG artifact.

    1. Serves classic ``three.min.js`` / ``three.js`` offline from local disk in 0ms while
       passing ES module imports (``three.module.js``, ``addons/``) through with a 4s timeout.
    2. Captures initial ``frame_t0`` after 500ms + 2 ``requestAnimationFrame`` ticks.
    3. Clicks any visible Start/Play trigger, dispatches realistic gameplay keys + smooth
       canvas mouse drag, waits 550ms + 2 ``requestAnimationFrame`` ticks, and captures ``frame_t1``.
    4. Measures ``frame_delta``, ``color_std``, ``hud_overlap_ratio``, and runtime/console errors.
    """
    t_start = time.perf_counter()

    def _elapsed_ms() -> float:
        return round((time.perf_counter() - t_start) * 1000.0, 2)

    if not artifact or not artifact.strip():
        return PlaytestReport(ok=False, is_blank=True, elapsed_ms=_elapsed_ms(), error="empty_artifact")

    async_playwright = _load_async_playwright()
    if async_playwright is None:
        return PlaytestReport(
            ok=False,
            is_blank=True,
            elapsed_ms=_elapsed_ms(),
            error="playwright_unavailable",
        )

    html = visual_judge._prepare_html_document(artifact, kind)
    width = max(240, int(viewport[0]))
    height = max(180, int(viewport[1]))
    budget_sec = max(2.0, float(timeout_sec))
    deadline = t_start + budget_sec
    local_three_bytes = _get_local_three_js_bytes()

    console_errors: list[str] = []
    page_errors: list[str] = []
    resources: dict[str, Any] = {
        "pw": None,
        "browser": None,
        "context": None,
        "page": None,
    }

    async def _run() -> PlaytestReport:
        browser = await _acquire_warm_browser(async_playwright)
        if browser is None:
            pw = await async_playwright().start()
            resources["pw"] = pw
            browser = await pw.chromium.launch(headless=True, args=(["--use-gl=angle", "--use-angle=metal", "--enable-webgl", "--ignore-gpu-blocklist", "--enable-gpu-rasterization"] if sys.platform == "darwin" else ["--enable-webgl", "--ignore-gpu-blocklist"]))
            resources["browser"] = browser
        context = await browser.new_context(
            viewport={"width": width, "height": height},
            device_scale_factor=1,
        )
        resources["context"] = context
        page = await context.new_page()
        resources["page"] = page

        def _on_console(msg: Any) -> None:
            try:
                if getattr(msg, "type", "") == "error" and len(console_errors) < _MAX_CAPTURED_ERRORS:
                    txt = str(getattr(msg, "text", "") or "").strip()[:_MAX_ERROR_CHARS]
                    if txt and txt not in console_errors:
                        console_errors.append(txt)
            except Exception:
                pass

        def _on_pageerror(err: Any) -> None:
            try:
                if len(page_errors) < _MAX_CAPTURED_ERRORS:
                    txt = str(err).strip()[:_MAX_ERROR_CHARS]
                    if txt and txt not in page_errors:
                        page_errors.append(txt)
            except Exception:
                pass

        def _on_dialog(dialog: Any) -> None:
            asyncio.create_task(dialog.dismiss())

        page.on("console", _on_console)
        page.on("pageerror", _on_pageerror)
        page.on("dialog", _on_dialog)

        async def _handle_three_route(route: Any) -> None:
            req_url = str(getattr(route.request, "url", "") or "")
            if req_url.startswith(("data:", "blob:")):
                await route.continue_()
                return
            resolved_three = _resolve_local_three_asset(req_url) if _resolve_local_three_asset is not None else None
            if resolved_three is not None:
                asset_bytes, asset_ct = resolved_three
                await route.fulfill(
                    status=200,
                    content_type=asset_ct,
                    headers={"Access-Control-Allow-Origin": "*"},
                    body=asset_bytes,
                )
                return
            if local_three_bytes and _is_classic_three_bundle_url(req_url):
                await route.fulfill(
                    status=200,
                    content_type="application/javascript; charset=utf-8",
                    headers={"Access-Control-Allow-Origin": "*"},
                    body=local_three_bytes,
                )
                return
            req_low = req_url.lower()
            if req_url.startswith(("http://", "https://")) and (
                "three" in req_low or "orbitcontrols" in req_low or "roomenvironment" in req_low
            ):
                try:
                    resp = await route.fetch(timeout=4000)
                    await route.fulfill(response=resp)
                    return
                except Exception:
                    try:
                        await route.abort("timedout")
                    except Exception:
                        pass
                    return
            await route.continue_()

        await page.route("**/*", _handle_three_route)

        rem = max(0.5, deadline - time.perf_counter())
        content_timeout_ms = int(min(rem * 0.45, 4.5) * 1000)
        _loaded_via_origin = False
        if not os.environ.get("PYTEST_CURRENT_TEST") and hasattr(page, "goto"):
            try:
                async def _serve_apex_doc(route: Any) -> None:
                    await route.fulfill(status=200, content_type="text/html; charset=utf-8", body=html)
                await page.route("http://apex.local/index.html", _serve_apex_doc)
                await page.goto("http://apex.local/index.html", wait_until="domcontentloaded", timeout=max(500, content_timeout_ms))
                _loaded_via_origin = True
            except Exception:
                _loaded_via_origin = False
        if not _loaded_via_origin:
            try:
                await page.set_content(html, wait_until="domcontentloaded", timeout=max(500, content_timeout_ms))
            except Exception as exc:
                exc_name = type(exc).__name__
                if "Timeout" not in exc_name and "timeout" not in str(exc).lower():
                    raise

        # Phase 1: Wait 500ms + 2 requestAnimationFrame ticks, then capture frame_t0
        wait_t0_ms = int(min(500.0, max(100.0, (deadline - time.perf_counter()) * 350.0)))
        if wait_t0_ms > 0:
            await page.wait_for_timeout(wait_t0_ms)
        try:
            await page.evaluate(_WAIT_TWO_RAF_JS)
        except Exception:
            pass

        shot_timeout_ms = int(max(600.0, min(2500.0, (deadline - time.perf_counter()) * 1000.0)))
        t0_bytes: bytes = await page.screenshot(type="jpeg", quality=80, timeout=shot_timeout_ms)
        canvas_snap0: dict[str, Any] = {}
        try:
            _cs0 = await page.evaluate(_CANVAS_SNAP_JS)
            if isinstance(_cs0, dict):
                canvas_snap0 = _cs0
        except Exception:
            pass

        # Phase 2: Simulate real player / user interaction
        try:
            start_info = await page.evaluate(_FIND_START_BUTTON_JS)
            if isinstance(start_info, dict) and start_info.get("found"):
                clicked = False
                try:
                    loc = page.locator('[data-apex-start-target="1"]').first
                    await loc.click(timeout=600)
                    clicked = True
                except Exception:
                    clicked = False
                if not clicked:
                    try:
                        await page.mouse.click(float(start_info["x"]), float(start_info["y"]))
                        clicked = True
                    except Exception:
                        pass
                if not clicked:
                    try:
                        await page.evaluate(
                            "() => { const el = document.querySelector('[data-apex-start-target=\"1\"]'); if (el) el.click(); }"
                        )
                    except Exception:
                        pass
                await page.wait_for_timeout(60)
                try:
                    await page.evaluate(_WAIT_TWO_RAF_JS)
                except Exception:
                    pass
        except Exception:
            pass

        # Keyboard gameplay inputs (short press hold so both event & rAF key-map games respond)
        for key in ("ArrowRight", "ArrowLeft", "ArrowDown", "Space", "KeyD"):
            if deadline - time.perf_counter() <= 0.35:
                break
            try:
                await page.keyboard.down(key)
                await page.wait_for_timeout(18)
                await page.keyboard.up(key)
            except Exception:
                pass

        # Smooth mouse drag across primary <canvas> (or body) for OrbitControls / physics / paddles
        if deadline - time.perf_counter() > 0.35:
            try:
                surf = await page.evaluate(_PRIMARY_SURFACE_RECT_JS)
                sx = float(surf.get("left", 0.0))
                sy = float(surf.get("top", 0.0))
                sw = max(60.0, float(surf.get("width", width)))
                sh = max(60.0, float(surf.get("height", height)))
                x0 = max(4.0, min(width - 4.0, sx + sw * 0.35))
                y0 = max(4.0, min(height - 4.0, sy + sh * 0.46))
                x1 = max(4.0, min(width - 4.0, sx + sw * 0.68))
                y1 = max(4.0, min(height - 4.0, sy + sh * 0.56))
                await page.mouse.move(x0, y0)
                await page.mouse.down()
                await page.mouse.move(x1, y1, steps=8)
                await page.mouse.up()
            except Exception:
                pass

        # Phase 3: Wait 550ms + 2 requestAnimationFrame ticks, then capture frame_t1 & telemetry
        wait_t1_ms = int(min(550.0, max(100.0, (deadline - time.perf_counter() - 0.2) * 650.0)))
        if wait_t1_ms > 0:
            await page.wait_for_timeout(wait_t1_ms)
        try:
            await page.evaluate(_WAIT_TWO_RAF_JS)
        except Exception:
            pass

        dom_summary = ""
        hud_overlap_ratio = 0.0
        try:
            tel = await page.evaluate(_POST_PLAYTEST_TELEMETRY_JS)
            if isinstance(tel, dict):
                vis_txt = str(tel.get("text") or "")[:300]
                dom_summary = (
                    f"canvas={int(tel.get('canvases', 0))} "
                    f"svg={int(tel.get('svgs', 0))} "
                    f"controls={int(tel.get('controls', 0))} "
                    f"text={vis_txt!r}"
                )
                hud_overlap_ratio = max(0.0, min(1.0, float(tel.get("hudOverlap") or 0.0)))
        except Exception:
            dom_summary = ""

        shot1_timeout_ms = int(max(600.0, min(2500.0, (deadline - time.perf_counter() + 0.5) * 1000.0)))
        t1_bytes: bytes = await page.screenshot(type="jpeg", quality=80, timeout=shot1_timeout_ms)
        canvas_snap1: dict[str, Any] = {}
        try:
            _cs1 = await page.evaluate(_CANVAS_SNAP_JS)
            if isinstance(_cs1, dict):
                canvas_snap1 = _cs1
        except Exception:
            pass

        is_blank, frame_delta, color_std = _compute_frames_metrics(t0_bytes, t1_bytes)
        t0_b64 = base64.b64encode(t0_bytes).decode("ascii") if t0_bytes else ""
        t1_b64 = base64.b64encode(t1_bytes).decode("ascii") if t1_bytes else ""
        ok = (not is_blank) and (len(console_errors) == 0) and (len(page_errors) == 0)
        canvas_nz = int(canvas_snap1.get("nz") or canvas_snap0.get("nz") or 0)
        canvas_moved = bool(
            canvas_snap1.get("has")
            and (
                (canvas_snap0.get("sig") and canvas_snap1.get("sig") and canvas_snap0.get("sig") != canvas_snap1.get("sig"))
                or (canvas_snap0.get("sum") is not None and canvas_snap1.get("sum") is not None and canvas_snap0.get("sum") != canvas_snap1.get("sum"))
            )
        )

        return PlaytestReport(
            ok=ok,
            console_errors=console_errors,
            page_errors=page_errors,
            is_blank=is_blank,
            frame_delta=frame_delta,
            color_std=color_std,
            hud_overlap_ratio=hud_overlap_ratio,
            dom_summary=dom_summary,
            frame_t0_b64=t0_b64,
            frame_t1_b64=t1_b64,
            elapsed_ms=_elapsed_ms(),
            error="",
            canvas_non_zero_px=canvas_nz,
            canvas_moved=canvas_moved,
        )

    try:
        return await asyncio.wait_for(_run(), timeout=budget_sec + 1.5)
    except asyncio.TimeoutError:
        return PlaytestReport(
            ok=False,
            console_errors=console_errors,
            page_errors=page_errors,
            is_blank=True,
            elapsed_ms=_elapsed_ms(),
            error=f"playtest_timeout ({budget_sec:.1f}s)",
        )
    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"[:_MAX_ERROR_CHARS]
        if "Executable doesn't exist" in err_msg or "playwright" in err_msg.lower():
            err_msg = f"playwright_unavailable ({err_msg})"
        return PlaytestReport(
            ok=False,
            console_errors=console_errors,
            page_errors=page_errors,
            is_blank=True,
            elapsed_ms=_elapsed_ms(),
            error=err_msg,
        )
    finally:
        for key in ("page", "context", "browser"):
            obj = resources.get(key)
            if obj is not None:
                try:
                    await obj.close()
                except Exception:
                    pass
        pw_obj = resources.get("pw")
        if pw_obj is not None:
            try:
                await pw_obj.stop()
            except Exception:
                pass


_SURGICAL_BLOCK_RE = re.compile(
    r"<{5,9}\s*SEARCH[^\r\n]*\r?\n(.*?)\r?\n={5,9}\r?\n(?:(.*?)\r?\n)?>{5,9}(?:\s*REPLACE[^\r\n]*)?",
    flags=re.S,
)
_LINE_PREFIX_RE = re.compile(r"^\s*\d+\s*[:|]\s?")


def _replace_whitespace_tolerant(source: str, search: str, replace: str) -> tuple[str, bool]:
    """Match ``search`` against ``source`` ignoring per-line leading/trailing whitespace."""
    raw_s_lines = [ln.strip() for ln in search.splitlines()]
    while raw_s_lines and not raw_s_lines[0]:
        raw_s_lines.pop(0)
    while raw_s_lines and not raw_s_lines[-1]:
        raw_s_lines.pop()
    if not raw_s_lines:
        return source, False

    src_lines = source.splitlines(keepends=True)
    m = len(raw_s_lines)

    if m <= len(src_lines):
        for idx in range(len(src_lines) - m + 1):
            if all(src_lines[idx + k].strip() == raw_s_lines[k] for k in range(m)):
                tail_has_nl = src_lines[idx + m - 1].endswith(("\n", "\r"))
                if replace == "":
                    rep_chunk = ""
                elif replace.endswith(("\n", "\r")) or not tail_has_nl:
                    rep_chunk = replace
                else:
                    rep_chunk = replace + "\n"
                updated = "".join(src_lines[:idx]) + rep_chunk + "".join(src_lines[idx + m :])
                return updated, True

    non_empty_search = [ln for ln in raw_s_lines if ln]
    if not non_empty_search:
        return source, False

    non_empty_src: list[tuple[int, str]] = [
        (i, ln.strip()) for i, ln in enumerate(src_lines) if ln.strip()
    ]
    ns = len(non_empty_search)
    if ns <= len(non_empty_src):
        for pos in range(len(non_empty_src) - ns + 1):
            if all(non_empty_src[pos + k][1] == non_empty_search[k] for k in range(ns)):
                start_line = non_empty_src[pos][0]
                end_line = non_empty_src[pos + ns - 1][0] + 1
                tail_has_nl = src_lines[end_line - 1].endswith(("\n", "\r"))
                if replace == "":
                    rep_chunk = ""
                elif replace.endswith(("\n", "\r")) or not tail_has_nl:
                    rep_chunk = replace
                else:
                    rep_chunk = replace + "\n"
                updated = "".join(src_lines[:start_line]) + rep_chunk + "".join(src_lines[end_line:])
                return updated, True

    return source, False


def _extract_complete_html_fallback(patch_text: str) -> str:
    """Extract a complete ``<!DOCTYPE html>...</html>`` document if present."""
    cleaned = visual_judge._strip_code_fences(patch_text)
    m = re.search(r"(<!doctype\s+html\b[\s\S]*?</html\s*>)", cleaned, flags=re.I)
    if m:
        return m.group(1).strip()
    m_html = re.search(r"(<html\b[\s\S]*?</html\s*>)", cleaned, flags=re.I)
    if m_html and cleaned.lstrip().lower().startswith("<html"):
        return m_html.group(1).strip()
    return ""


def apply_surgical_blocks(source: str, patch_text: str) -> tuple[str, int]:
    """Apply ``<<<<<<< SEARCH ... ======= ... >>>>>>> REPLACE`` blocks to ``source``.

    Tries exact match first, then stripped block match, then stripped-line whitespace-tolerant
    matching (plus accidental line-number prefix stripping). If zero ``SEARCH/REPLACE`` blocks
    were emitted, gracefully accepts a complete valid ``<!DOCTYPE html>...</html>`` replacement.
    Returns ``(updated_source, applied_count)``.
    """
    if not patch_text or not patch_text.strip():
        return source, 0

    # Line-oriented state machine prevents an unclosed block from bleeding conflict markers
    parsed_blocks: list[tuple[str, str]] = []
    state = "OUT"
    s_buf: list[str] = []
    r_buf: list[str] = []
    for raw_ln in patch_text.splitlines():
        stripped_ln = raw_ln.strip()
        if stripped_ln.startswith("<<<<<<<") and "SEARCH" in stripped_ln.upper():
            state = "SEARCH"
            s_buf = []
            r_buf = []
        elif state == "SEARCH" and stripped_ln.startswith("======="):
            state = "REPLACE"
        elif state == "REPLACE" and stripped_ln.startswith(">>>>>>>"):
            s_txt = "\n".join(s_buf)
            r_txt = "\n".join(r_buf)
            if s_txt and not any(m in r_txt for m in ("<<<<<<<", "=======", ">>>>>>>")):
                parsed_blocks.append((s_txt, r_txt))
            state = "OUT"
        elif state == "SEARCH":
            s_buf.append(raw_ln)
        elif state == "REPLACE":
            if stripped_ln.startswith("======="):
                # Malformed nested ======= inside replace -> discard broken block
                state = "OUT"
            else:
                r_buf.append(raw_ln)

    if not parsed_blocks:
        full_html = _extract_complete_html_fallback(patch_text)
        if full_html and full_html != source:
            valid_ok, _, _ = validate_web_artifact(full_html, "index.html")
            if valid_ok:
                return full_html, 1
        return source, 0

    out = source
    applied = 0
    for search, replace in parsed_blocks:
        if not search:
            continue

        if search in out:
            out = out.replace(search, replace, 1)
            applied += 1
            continue

        search_lf = search.replace("\r\n", "\n")
        replace_lf = replace.replace("\r\n", "\n")
        if search_lf in out:
            out = out.replace(search_lf, replace_lf, 1)
            applied += 1
            continue

        if search_lf.strip() and search_lf.strip() in out:
            out = out.replace(search_lf.strip(), replace_lf.strip(), 1)
            applied += 1
            continue

        out_tol, ok_tol = _replace_whitespace_tolerant(out, search_lf, replace_lf)
        if ok_tol:
            out = out_tol
            applied += 1
            continue

        s_lines = search_lf.splitlines()
        if s_lines and all((not ln.strip()) or bool(_LINE_PREFIX_RE.match(ln)) for ln in s_lines):
            stripped_s = "\n".join(_LINE_PREFIX_RE.sub("", ln) for ln in s_lines)
            r_lines = replace_lf.splitlines()
            stripped_r = (
                "\n".join(_LINE_PREFIX_RE.sub("", ln) for ln in r_lines)
                if r_lines and all((not ln.strip()) or bool(_LINE_PREFIX_RE.match(ln)) for ln in r_lines)
                else replace_lf
            )
            out_num, ok_num = _replace_whitespace_tolerant(out, stripped_s, stripped_r)
            if ok_num:
                out = out_num
                applied += 1

    return out, applied


def _to_image_data_url(b64_or_url: str) -> str:
    """Normalize raw base64 or an existing ``data:image/...`` string into a valid data URL."""
    s = (b64_or_url or "").strip()
    if not s:
        return ""
    if s.startswith("data:image/"):
        return s
    mime = "image/png" if s.startswith("iVBOR") else "image/jpeg"
    return f"data:{mime};base64,{s}"


def _extract_patch_summary(raw_reply: str, fallback: str) -> str:
    """Extract concise human-readable summary prose outside SEARCH/REPLACE or code blocks."""
    cleaned = _SURGICAL_BLOCK_RE.sub("", raw_reply or "")
    cleaned = re.sub(r"```[\s\S]*?```", "", cleaned)
    lines = [ln.strip(" \t-*#>") for ln in cleaned.splitlines() if ln.strip()]
    prose = " ".join(ln for ln in lines if not ln.lower().startswith("<!doctype"))
    prose = re.sub(r"\s+", " ", prose).strip()
    return prose[:260] if prose else fallback


def _playtest_to_visual_render(report: PlaytestReport) -> visual_judge.VisualRenderResult:
    """Adapt ``PlaytestReport`` into ``VisualRenderResult`` for ``visual_pairwise_judge``."""
    return visual_judge.VisualRenderResult(
        ok=not bool(report.error),
        png_b64=report.frame_t1_b64 or report.frame_t0_b64,
        mime="image/jpeg",
        console_errors=list(report.console_errors),
        page_errors=list(report.page_errors),
        is_blank=report.is_blank,
        color_std=report.color_std,
        dom_summary=report.dom_summary,
        render_ms=report.elapsed_ms,
        error=report.error,
    )


def _format_code_for_prompt(code: str, max_chars: int = 44000) -> str:
    """Return full HTML source when within budget, or head/script-focused window if huge."""
    if len(code) <= max_chars:
        return code
    half = max_chars // 2 - 80
    return f"{code[:half]}\n<!-- ... [middle omitted for context budget] ... -->\n{code[-half:]}"


def _extract_focused_repair_context(code: str, diag_blob: str, max_chars: int = 16000) -> str:
    """Layer 0: Extract ONLY the affected slot(s) or error-line window so fast/strong repair lanes skip 70KB boilerplate."""
    if len(code) <= 8000:
        return code

    slot_map: dict[str, tuple[str, str]] = {
        "SLOT_WORLD": ("slotWorld", "SLOT_WORLD"),
        "SLOT_ENTITIES": ("slotEntities", "SLOT_ENTITIES"),
        "SLOT_SIMULATION": ("slotSimulation", "SLOT_SIMULATION"),
        "SLOT_FX_HUD": ("slotFxAndLights", "SLOT_FX_HUD"),
    }
    found_slots: dict[str, str] = {}
    for sn in slot_map:
        bm = f"// === BEGIN_SLOT:{sn} ==="
        em = f"// === END_SLOT:{sn} ==="
        bi = code.find(bm)
        ei = code.find(em, bi + len(bm)) if bi >= 0 else -1
        if bi >= 0 and ei > bi:
            found_slots[sn] = code[bi : ei + len(em)]

    if len(found_slots) >= 2:
        low_diag = (diag_blob or "").lower()
        targeted = [
            sn for sn, (fn, tag) in slot_map.items()
            if sn in found_slots and (fn.lower() in low_diag or tag.lower() in low_diag)
        ]
        pick = targeted if targeted else list(found_slots.keys())
        joined = "\n\n".join(found_slots[sn] for sn in pick)
        if len(joined) <= max_chars:
            return joined

    line_nums = sorted({
        int(m.group(1))
        for m in re.finditer(r"(?:line\s+|index\.html:|:)(\d{1,5})(?:\b|:)", diag_blob or "", re.IGNORECASE)
        if 1 <= int(m.group(1)) <= 20000
    })
    if line_nums:
        lines = code.splitlines()
        n_lines = len(lines)
        spans: list[tuple[int, int]] = []
        for ln in line_nums[:4]:
            lo = max(0, ln - 71)
            hi = min(n_lines, ln + 70)
            if spans and lo <= spans[-1][1] + 5:
                spans[-1] = (spans[-1][0], max(spans[-1][1], hi))
            else:
                spans.append((lo, hi))
        chunks = [f"<!-- lines {lo + 1}..{hi} -->\n" + "\n".join(lines[lo:hi]) for lo, hi in spans]
        windowed = "\n\n".join(chunks)
        if len(windowed) <= max_chars:
            return windowed

    return _format_code_for_prompt(code, max_chars=max_chars)


async def run_harness_step(
    backend_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    backend_model: str,
    code: str,
    prompt: str = "",
    client_errors: list[str] | None = None,
    snapshot_b64: str | None = None,
    reference_b64: str | None = None,
    mode: str = "auto",
    fast_backend_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None = None,
    fast_backend_model: str = "",
) -> dict[str, Any]:
    """Execute one playtest-grounded repair or monotonic visual polish step.

    Modes:
    - ``"auto_fix"``: lightweight check — 0 LLM tokens when healthy; surgical repair if broken.
    - ``"auto_polish"`` / ``"polish"`` / ``"auto"``: surgical repair if broken, otherwise
      Vision-guided 3-improvement surgical polish guarded by a strict monotonic verification gate.
    """
    usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    norm_mode = (mode or "auto").strip().lower()
    ext_errors = [str(e).strip()[:_MAX_ERROR_CHARS] for e in (client_errors or []) if str(e).strip()]

    report = await interactive_playtest(code, kind="web_app")
    static_ok, static_errs, _ = await asyncio.to_thread(validate_web_artifact, code, "index.html")

    for err in ext_errors:
        if err not in report.console_errors and err not in report.page_errors:
            report.console_errors.append(err)
    if not static_ok:
        for s_err in static_errs:
            if s_err not in report.console_errors and s_err not in report.page_errors:
                report.console_errors.append(s_err)
    report.ok = (
        (not report.error)
        and (not report.is_blank)
        and (len(report.console_errors) == 0)
        and (len(report.page_errors) == 0)
    )

    # Case A — Runtime / Blank / Broken State
    if (not report.ok) or bool(ext_errors):
        diag_lines: list[str] = []
        if report.page_errors:
            diag_lines.append("Uncaught Page / rAF Exceptions:\n- " + "\n- ".join(report.page_errors))
        if report.console_errors:
            diag_lines.append("Console / Client Errors:\n- " + "\n- ".join(report.console_errors))
        if report.is_blank:
            diag_lines.append(
                f"Blank Render Detected: is_blank=True, color_std={report.color_std:.2f}, "
                f"frame_delta={report.frame_delta:.3f}"
            )
        if report.error:
            diag_lines.append(f"Playtester Error: {report.error}")
        diag_blob = "\n\n".join(diag_lines) or "Artifact failed health check."

        repair_sys = (
            "You are a principal HTML5/WebGL/Canvas debugging engineer. "
            "Diagnose the exact runtime crash, initialization bug, or blank-canvas defect in 1-2 brief sentences, "
            "then emit ONLY surgical SEARCH/REPLACE blocks using exact lines from the current file:\n"
            "<<<<<<< SEARCH\n<exact existing lines>\n=======\n<fixed replacement lines>\n>>>>>>> REPLACE\n"
            "Do NOT rewrite the entire file when a targeted patch suffices. Ensure 0 console/runtime errors."
        )
        focused_src = _extract_focused_repair_context(code, diag_blob, max_chars=24000)
        repair_user = (
            f"Original Task: {(prompt or 'Interactive HTML5 web app')[:2500]}\n\n"
            f"Observed Playtest Diagnostics:\n{diag_blob}\n"
            f"DOM Summary: {report.dom_summary or '(empty)'}\n"
            f"HUD Overlap Ratio: {report.hud_overlap_ratio:.3f}\n\n"
            f"Relevant HTML/JS Source (emit exact SEARCH/REPLACE blocks matching these lines):\n```html\n{focused_src}\n```"
        )

        async def _eval_repair_reply(raw_reply: str, action_label: str) -> tuple[dict[str, Any] | None, str]:
            patched_code, applied = apply_surgical_blocks(code, raw_reply)
            if applied <= 0 or patched_code.strip() == code.strip():
                return None, "no_blocks_applied"
            valid_ok, valid_errs, _ = await asyncio.to_thread(validate_web_artifact, patched_code, "index.html")
            if not valid_ok:
                return None, f"Repair candidate failed static validation ({'; '.join(valid_errs[:2])}); kept original."
            if "// === BEGIN_SLOT:SLOT_WORLD ===" in patched_code:
                try:
                    from inkling_lab import web_slot_swarm
                    dom_vm = "3d_scene" if ("THREE.WebGLRenderer" in patched_code or "three.min.js" in patched_code) else (
                        "shader_sdf" if "getContext('webgl2')" in patched_code else "game_2d"
                    )
                    vm_check = await asyncio.to_thread(web_slot_swarm.run_node_vm_harness, patched_code, dom_vm, frames=15)
                    if not vm_check.get("ok"):
                        return None, f"Node VM rejected repair ({vm_check.get('error', 'runtime error')}); kept original."
                except Exception:
                    pass
            new_report = await interactive_playtest(patched_code, kind="web_app")
            old_err_cnt = len(report.page_errors) + len(report.console_errors)
            new_err_cnt = len(new_report.page_errors) + len(new_report.console_errors)
            improved_partial = (
                (not new_report.error)
                and (not new_report.is_blank)
                and ((report.is_blank and not new_report.is_blank) or (new_err_cnt < old_err_cnt))
            )
            if new_report.ok or improved_partial:
                summary = _extract_patch_summary(
                    raw_reply,
                    f"Applied {applied} surgical repair block(s); runtime healthy={new_report.ok}.",
                )
                return {
                    "ok": new_report.ok,
                    "changed": True,
                    "action": action_label,
                    "code": patched_code,
                    "summary": summary,
                    "playtest": playtest_to_compact_dict(new_report),
                    "usage": usage,
                }, ""
            return None, "did_not_improve"

        use_fast_race = (
            fast_backend_chat is not None
            and (not report.is_blank)
            and (len(report.page_errors) + len(report.console_errors) > 0)
        )
        strong_payload = {
            "model": backend_model,
            "messages": [
                {"role": "system", "content": repair_sys},
                {"role": "user", "content": repair_user},
            ],
            "max_tokens": 4096,
            "temperature": 0.1,
            "reasoning_effort": "low",
        }
        fail_reason = ""
        if use_fast_race and fast_backend_chat is not None:
            fast_src = _extract_focused_repair_context(code, diag_blob, max_chars=12000)
            fast_user = (
                f"Diagnostics:\n{diag_blob}\n\n"
                f"Source snippet:\n```html\n{fast_src}\n```"
            )
            fast_payload = {
                "model": fast_backend_model or backend_model,
                "messages": [
                    {"role": "system", "content": repair_sys},
                    {"role": "user", "content": fast_user},
                ],
                "max_tokens": 2048,
                "temperature": 0.05,
                "reasoning_effort": "none",
                "enable_thinking": False,
            }
            fast_task = asyncio.create_task(fast_backend_chat(fast_payload))
            strong_task = asyncio.create_task(backend_chat(strong_payload))
            try:
                fast_resp = await fast_task
                if isinstance(fast_resp, dict):
                    _accumulate_usage(usage, fast_resp.get("usage"))
                    f_reply = str((((fast_resp.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
                    f_res, _ = await _eval_repair_reply(f_reply, "runtime_repair_fast")
                    if f_res is not None:
                        strong_task.cancel()
                        try:
                            await strong_task
                        except (asyncio.CancelledError, Exception):
                            pass
                        return f_res
            except Exception:
                pass
            resp = await strong_task
        else:
            resp = await backend_chat(strong_payload)

        _accumulate_usage(usage, resp.get("usage") if isinstance(resp, dict) else None)
        raw_reply = str((((resp.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
        s_res, fail_reason = await _eval_repair_reply(raw_reply, "runtime_repair")
        if s_res is not None:
            return s_res
        if fail_reason and fail_reason not in ("no_blocks_applied", "did_not_improve"):
            return {
                "ok": report.ok,
                "changed": False,
                "action": "kept_original",
                "code": code,
                "summary": fail_reason,
                "playtest": playtest_to_compact_dict(report),
                "usage": usage,
            }

        return {
            "ok": report.ok,
            "changed": False,
            "action": "kept_original",
            "code": code,
            "summary": "Surgical repair did not produce a healthier verified artifact; kept original.",
            "playtest": playtest_to_compact_dict(report),
            "usage": usage,
        }

    # Case C — Clean Runtime & lightweight background check (0 LLM tokens spent!)
    if norm_mode in ("auto_fix", "fix", "check"):
        return {
            "ok": True,
            "changed": False,
            "action": "already_healthy",
            "code": code,
            "summary": (
                f"Artifact is healthy (0 errors, frame_delta={report.frame_delta:.2f}, "
                f"color_std={report.color_std:.1f}); 0 LLM tokens spent."
            ),
            "playtest": playtest_to_compact_dict(report),
            "usage": usage,
        }

    # Case B — Clean Runtime & mode in ("auto_polish", "polish", "auto")
    active_shot = _to_image_data_url(report.frame_t1_b64 or snapshot_b64 or report.frame_t0_b64)
    ref_url = _to_image_data_url(reference_b64 or "")

    polish_sys = (
        "You are a principal creative technologist, 3D/2D graphics specialist, and UI/UX polish engineer. "
        "Inspect the live post-interaction screenshot (and optional aesthetic reference) alongside the source code. "
        "List 3 concrete high-impact visual/UX improvements across camera framing, lighting/contrast, HUD overlap "
        "(ensure central gameplay/canvas stays unobstructed), geometry/material detail, or tactile game feel. "
        "Then emit ONLY surgical SEARCH/REPLACE blocks implementing those 3 improvements cleanly:\n"
        "<<<<<<< SEARCH\n<exact existing lines>\n=======\n<improved replacement lines>\n>>>>>>> REPLACE\n"
        "Preserve all working mechanics and introduce ZERO syntax or runtime errors."
    )

    user_parts: list[dict[str, Any]] = [
        {
            "type": "text",
            "text": (
                f"User Request:\n{(prompt or 'Interactive HTML5 web experience')[:3000]}\n\n"
                f"Live Playtest Telemetry:\n"
                f"- frame_delta={report.frame_delta:.3f} (animation/motion activity)\n"
                f"- color_std={report.color_std:.2f}\n"
                f"- hud_overlap_ratio={report.hud_overlap_ratio:.3f} (central 50% canvas occlusion)\n"
                f"- dom_summary={report.dom_summary}\n\n"
                "Current Post-Interaction Screenshot:"
            ),
        }
    ]
    if active_shot:
        user_parts.append({"type": "image_url", "image_url": {"url": active_shot}})
    if ref_url:
        user_parts.append(
            {
                "type": "text",
                "text": "\nVisual Aesthetic Reference (align lighting, palette richness, and composition craft):",
            }
        )
        user_parts.append({"type": "image_url", "image_url": {"url": ref_url}})
    user_parts.append(
        {
            "type": "text",
            "text": f"\nCurrent HTML Source:\n```html\n{_format_code_for_prompt(code)}\n```",
        }
    )

    resp = await backend_chat(
        {
            "model": backend_model,
            "messages": [
                {"role": "system", "content": polish_sys},
                {"role": "user", "content": user_parts},
            ],
            "max_tokens": 6144,
            "temperature": 0.2,
            "reasoning_effort": "low",
        }
    )
    _accumulate_usage(usage, resp.get("usage") if isinstance(resp, dict) else None)
    raw_reply = str((((resp.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
    patched_code, applied = apply_surgical_blocks(code, raw_reply)

    if applied == 0 or patched_code.strip() == code.strip():
        return {
            "ok": report.ok,
            "changed": False,
            "action": "kept_original",
            "code": code,
            "summary": "No surgical polish blocks matched cleanly; kept verified original.",
            "playtest": playtest_to_compact_dict(report),
            "usage": usage,
        }

    valid_ok, valid_errs, _ = await asyncio.to_thread(validate_web_artifact, patched_code, "index.html")
    if not valid_ok:
        return {
            "ok": report.ok,
            "changed": False,
            "action": "kept_original",
            "code": code,
            "summary": f"Monotonic gate rejected polish patch due to static check ({'; '.join(valid_errs[:2])}).",
            "playtest": playtest_to_compact_dict(report),
            "usage": usage,
        }

    new_report = await interactive_playtest(patched_code, kind="web_app")
    if not new_report.ok:
        err_preview = (new_report.page_errors + new_report.console_errors + [new_report.error or "blank"])[0]
        return {
            "ok": report.ok,
            "changed": False,
            "action": "kept_original",
            "code": code,
            "summary": f"Monotonic gate rejected polish patch (runtime regression: {err_preview[:140]}).",
            "playtest": playtest_to_compact_dict(report),
            "usage": usage,
        }

    det_improved = (
        (new_report.hud_overlap_ratio + 0.05 < report.hud_overlap_ratio)
        or (report.frame_delta < 0.5 and new_report.frame_delta >= 1.0)
        or (
            new_report.color_std >= report.color_std + 2.0
            and new_report.hud_overlap_ratio <= report.hud_overlap_ratio + 0.05
        )
    )

    judge_res = await visual_judge.visual_pairwise_judge(
        backend_chat,
        backend_model,
        prompt or "Interactive HTML5 web application with crisp visual hierarchy, lighting, and responsive controls.",
        cand_a={"code": code, "kind": "web_app", "render": _playtest_to_visual_render(report)},
        cand_b={"code": patched_code, "kind": "web_app", "render": _playtest_to_visual_render(new_report)},
    )
    _accumulate_usage(usage, judge_res.get("usage") if isinstance(judge_res, dict) else None)
    winner = judge_res.get("winner") if isinstance(judge_res, dict) else None
    judge_confirms_ge = winner in ("B", "TIE")

    if judge_confirms_ge or (winner is None and det_improved):
        summary = _extract_patch_summary(
            raw_reply,
            f"Applied {applied} visual polish block(s) (judge={winner or 'det_metrics'}).",
        )
        return {
            "ok": new_report.ok,
            "changed": True,
            "action": "visual_polish",
            "code": patched_code,
            "summary": summary,
            "playtest": playtest_to_compact_dict(new_report),
            "usage": usage,
        }

    return {
        "ok": report.ok,
        "changed": False,
        "action": "kept_original",
        "code": code,
        "summary": f"Monotonic gate kept original candidate (pairwise visual judge preferred original: {winner}).",
        "playtest": playtest_to_compact_dict(report),
        "usage": usage,
    }
