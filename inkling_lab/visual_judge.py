"""Headless visual rendering, blank-screen gating, and symmetric Vision pairwise judging.

Provides resilient Playwright-backed preview rendering for HTML5 web apps and SVGs,
compact structural artifact summarization, 2->4 web-app cascade gating, and
position-swapped symmetric Vision pairwise judging.
"""

from __future__ import annotations

import sys

import asyncio
import base64
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
import io
import os
from pathlib import Path
import re
import time
from typing import Any
import urllib.parse

try:
    from inkling_lab import design_craft
except ModuleNotFoundError:
    import design_craft  # type: ignore[no-redef]

_BLANK_STDDEV_THRESHOLD = 4.5
_BLANK_FALLBACK_BYTES = 4500
_MIN_RICH_ARTIFACT_CHARS = 6000
_MAX_CAPTURED_ERRORS = 12
_MAX_ERROR_CHARS = 240
_MAX_VISIBLE_TEXT_CHARS = 300

_BENIGN_CONSOLE_RE = re.compile(
    r"AudioContext encountered an error from the audio device|WebAudio renderer|"
    r"favicon\.ico|Third-party cookie|deprecated with r150\+|"
    r"ERR_BLOCKED_BY_CLIENT|blockedbyclient|ERR_INTERNET_DISCONNECTED|"
    r"fonts\.googleapis|fonts\.gstatic",
    re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Process-local Warm Persistent Chromium Pool + Offline Three.js r187/r160
# ---------------------------------------------------------------------------

_WARM_BROWSER_BY_LOOP: dict[int, tuple[Any, Any]] = {}
_WARM_BROWSER_LOCKS: dict[int, asyncio.Lock] = {}

_LOCAL_WEBGL_DIR_CANDIDATES: tuple[Path, ...] = (
    Path(__file__).resolve().parents[1] / "assets" / "webgl",
    Path(__file__).resolve().parents[2] / "assets" / "webgl",
)
_LOCAL_THREE_CACHE: dict[str, bytes] = {}
_LOCAL_WEBGL_DIR_RESOLVED: Path | None = None
_LOCAL_WEBGL_PROBED = False


def _chromium_launch_args() -> list[str]:
    if sys.platform == "darwin":
        return [
            "--use-gl=angle",
            "--use-angle=metal",
            "--enable-webgl",
            "--ignore-gpu-blocklist",
            "--enable-gpu-rasterization",
        ]
    return ["--enable-webgl", "--ignore-gpu-blocklist"]


async def _invalidate_warm_browser(loop_id: int | None = None) -> None:
    """Close and evict a dead or wedged warm Chromium instance for the loop."""
    lid = loop_id if loop_id is not None else id(asyncio.get_running_loop())
    cached = _WARM_BROWSER_BY_LOOP.pop(lid, None)
    if cached is None:
        return
    pw, br = cached
    for obj, method in ((br, "close"), (pw, "stop")):
        if obj is not None:
            try:
                await asyncio.wait_for(getattr(obj, method)(), timeout=2.0)
            except Exception:
                pass


async def close_warm_browser() -> None:
    """Gracefully close the warm Chromium pool for the active event loop."""
    await _invalidate_warm_browser()


async def _get_warm_browser(
    async_playwright: Any | None = None,
    *,
    force_reconnect: bool = False,
) -> Any | None:
    """Return a process-local warm persistent Chromium browser for the active event loop.

    Automatically reconnects if Chromium has crashed or disconnected. Returns None only
    when Playwright is unavailable or warm pooling is explicitly disabled via env.
    """
    if os.environ.get("APEX_VISUAL_JUDGE_WARM_BROWSER", "1").strip().lower() in ("0", "false", "no"):
        return None
    pw_mod = async_playwright or _load_async_playwright()
    if pw_mod is None:
        return None
    # Skip pooling if caller monkeypatched Playwright with a unit-test mock.
    if os.environ.get("PYTEST_CURRENT_TEST") and not str(getattr(pw_mod, "__module__", "")).startswith("playwright"):
        return None

    loop_id = id(asyncio.get_running_loop())
    lock = _WARM_BROWSER_LOCKS.setdefault(loop_id, asyncio.Lock())
    async with lock:
        if force_reconnect:
            await _invalidate_warm_browser(loop_id)
        cached = _WARM_BROWSER_BY_LOOP.get(loop_id)
        if cached is not None:
            _pw, _br = cached
            try:
                if _br is not None and _br.is_connected():
                    return _br
            except Exception:
                pass
            await _invalidate_warm_browser(loop_id)
        try:
            pw = await pw_mod().start()
            br = await pw.chromium.launch(headless=True, args=_chromium_launch_args())
            _WARM_BROWSER_BY_LOOP[loop_id] = (pw, br)
            return br
        except Exception:
            await _invalidate_warm_browser(loop_id)
            return None


async def _open_warm_or_ephemeral_context(
    async_playwright: Any,
    *,
    viewport: dict[str, int],
) -> tuple[Any, Any | None, Any | None, bool]:
    """Open a BrowserContext on the warm browser (with 1 crash-reconnect) or ephemeral fallback.

    Returns ``(context, ephemeral_browser, ephemeral_pw, used_warm)``.
    """
    for attempt in range(2):
        br = await _get_warm_browser(async_playwright, force_reconnect=(attempt == 1))
        if br is None:
            break
        try:
            ctx = await br.new_context(viewport=viewport, device_scale_factor=1)
            return ctx, None, None, True
        except Exception:
            await _invalidate_warm_browser()
            continue

    pw = await async_playwright().start()
    br = await pw.chromium.launch(headless=True, args=_chromium_launch_args())
    ctx = await br.new_context(viewport=viewport, device_scale_factor=1)
    return ctx, br, pw, False


def _resolve_local_three_asset(url: str) -> tuple[bytes, str] | None:
    """Resolve classic r160 OR modern r187 ESM Three.js URLs from local offline disk.

    Prefers ``studio_browser_lab.resolve_local_three_asset`` when available, with a
    built-in portable fallback covering ``assets/webgl/three-r160`` and ``three-r187``.
    """
    try:
        from inkling_lab import studio_browser_lab  # noqa: PLC0415

        fn = getattr(studio_browser_lab, "resolve_local_three_asset", None)
        if callable(fn):
            res = fn(url)
            if isinstance(res, tuple) and len(res) == 2 and res[0]:
                return bytes(res[0]), str(res[1])
    except Exception:
        pass

    global _LOCAL_WEBGL_DIR_RESOLVED, _LOCAL_WEBGL_PROBED
    if not _LOCAL_WEBGL_PROBED:
        _LOCAL_WEBGL_PROBED = True
        for cand in _LOCAL_WEBGL_DIR_CANDIDATES:
            if (cand / "three-r187" / "three.module.min.js").is_file() or (
                cand / "three-r160" / "three.min.js"
            ).is_file():
                _LOCAL_WEBGL_DIR_RESOLVED = cand
                break

    if _LOCAL_WEBGL_DIR_RESOLVED is None:
        return None

    try:
        parsed = urllib.parse.urlsplit(url or "")
        host_l = (parsed.hostname or "").lower()
        path_l = (parsed.path or "").lower()
    except Exception:
        host_l = ""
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

    ct = "application/javascript; charset=utf-8"

    # Classic non-module UMD three.min.js / three.js
    if fname in ("three.min.js", "three.js") and not any(
        seg in path_l for seg in ("/examples/", "/addons/", "/jsm/")
    ):
        key = "r160/three.min.js"
        if key not in _LOCAL_THREE_CACHE:
            fp = _LOCAL_WEBGL_DIR_RESOLVED / "three-r160" / "three.min.js"
            if fp.is_file():
                _LOCAL_THREE_CACHE[key] = fp.read_bytes()
        data = _LOCAL_THREE_CACHE.get(key)
        return (data, ct) if data else None

    # Do NOT serve ESM OrbitControls into legacy classic /examples/js/ script tags
    if "/examples/js/" in path_l and "/jsm/" not in path_l:
        return None

    # Bare esm.sh/three@0.x or jsdelivr /three@0.x/+esm -> r187 three.module.min.js
    if (host_l == "esm.sh" and re.fullmatch(r"/three(?:@[^/]+)?/?", path_l)) or (
        path_l.endswith("/+esm")
        and "/three" in path_l
        and "/examples/" not in path_l
        and "/addons/" not in path_l
    ):
        rel = "three-r187/three.module.min.js"
        if rel not in _LOCAL_THREE_CACHE:
            fp = _LOCAL_WEBGL_DIR_RESOLVED / rel
            if fp.is_file():
                _LOCAL_THREE_CACHE[rel] = fp.read_bytes()
        data = _LOCAL_THREE_CACHE.get(rel)
        return (data, ct) if data else None

    r187_rel_map = {
        "three.module.min.js": "three-r187/three.module.min.js",
        "three.module.js": "three-r187/three.module.min.js",
        "three.core.min.js": "three-r187/three.core.min.js",
        "three.core.js": "three-r187/three.core.min.js",
        "three.webgpu.min.js": "three-r187/three.webgpu.min.js",
        "three.webgpu.js": "three-r187/three.webgpu.min.js",
        "three.tsl.min.js": "three-r187/three.tsl.min.js",
        "three.tsl.js": "three-r187/three.tsl.min.js",
        "orbitcontrols.js": "three-r187/addons/controls/OrbitControls.js",
        "roomenvironment.js": "three-r187/addons/environments/RoomEnvironment.js",
    }
    rel = r187_rel_map.get(fname)
    if not rel:
        return None
    if rel not in _LOCAL_THREE_CACHE:
        fp = _LOCAL_WEBGL_DIR_RESOLVED / rel
        if fp.is_file():
            _LOCAL_THREE_CACHE[rel] = fp.read_bytes()
    data = _LOCAL_THREE_CACHE.get(rel)
    return (data, ct) if data else None


async def _attach_offline_three_routes(
    page: Any,
    doc_html: str,
    *,
    allow_external_addons: bool = True,
) -> None:
    """Attach a 0ms offline-first route interceptor serving local HTML + r187/r160 Three.js with CORS."""

    async def _handler(route: Any) -> None:
        req_url = str(getattr(route.request, "url", "") or "")
        if req_url.startswith("http://apex.local"):
            await route.fulfill(
                status=200,
                content_type="text/html; charset=utf-8",
                body=doc_html,
            )
            return
        local_hit = _resolve_local_three_asset(req_url)
        if local_hit is not None:
            js_bytes, ct = local_hit
            await route.fulfill(
                status=200,
                content_type=ct,
                headers={"Access-Control-Allow-Origin": "*"},
                body=js_bytes,
            )
            return
        low_u = req_url.lower()
        res_type = str(getattr(route.request, "resource_type", "") or "").lower()
        if (
            res_type in ("stylesheet", "font")
            or "fonts.googleapis.com" in low_u
            or "fonts.gstatic.com" in low_u
            or low_u.split("?", 1)[0].endswith((".css", ".woff2", ".woff", ".ttf", ".otf"))
        ):
            ct_stub = (
                "text/css; charset=utf-8"
                if (res_type == "stylesheet" or "googleapis" in low_u or low_u.split("?", 1)[0].endswith(".css"))
                else "font/woff2"
            )
            try:
                await route.fulfill(
                    status=200,
                    content_type=ct_stub,
                    headers={"Access-Control-Allow-Origin": "*"},
                    body=b"",
                )
            except Exception:
                pass
            return
        if allow_external_addons and any(
            h in low_u for h in ("unpkg.com", "jsdelivr.net", "cdnjs.cloudflare.com", "esm.sh")
        ):
            try:
                resp = await route.fetch(timeout=3500)
                body = await resp.body()
                hdrs = dict(resp.headers or {})
                hdrs["Access-Control-Allow-Origin"] = "*"
                await route.fulfill(
                    status=resp.status,
                    headers=hdrs,
                    body=body,
                )
                return
            except Exception:
                pass
        try:
            await route.abort("blockedbyclient")
        except Exception:
            pass

    await page.route("**/*", _handler)


@dataclass
class VisualRenderResult:
    """Result of rendering an HTML5 web app or SVG artifact in headless Chromium."""

    ok: bool
    png_b64: str = ""
    mime: str = "image/jpeg"
    console_errors: list[str] = field(default_factory=list)
    page_errors: list[str] = field(default_factory=list)
    is_blank: bool = True
    color_std: float = 0.0
    dom_summary: str = ""
    render_ms: float = 0.0
    error: str = ""


def _load_async_playwright() -> Any | None:
    """Lazily import playwright.async_api.async_playwright; return None if unavailable."""
    try:
        from playwright.async_api import async_playwright

        return async_playwright
    except Exception:
        return None


def _analyze_image_blankness(img_bytes: bytes) -> tuple[bool, float]:
    """Return (is_blank, color_std) using Pillow RGB stddev, with byte-size fallback."""
    if not img_bytes:
        return True, 0.0
    try:
        from PIL import Image, ImageStat

        with Image.open(io.BytesIO(img_bytes)) as im:
            rgb = im.convert("RGB")
            stat = ImageStat.Stat(rgb)
            stddevs = list(stat.stddev or [0.0, 0.0, 0.0])
            color_std = round(float(max(stddevs)) if stddevs else 0.0, 2)
            return (color_std < _BLANK_STDDEV_THRESHOLD), color_std
    except Exception:
        is_blank = len(img_bytes) < _BLANK_FALLBACK_BYTES
        approx_std = round(min(100.0, len(img_bytes) / 500.0), 2)
        return is_blank, approx_std


def _strip_code_fences(text: str) -> str:
    """Strip optional leading/trailing markdown code fences from an artifact."""
    cleaned = (text or "").strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```[a-zA-Z0-9_-]*\s*\n?", "", cleaned)
        cleaned = re.sub(r"\n?```\s*$", "", cleaned)
    return cleaned.strip()


def _prepare_html_document(artifact: str, kind: str) -> str:
    """Prepare raw HTML or wrap raw SVG in a centered dark-background HTML shell."""
    body = _strip_code_fences(artifact)
    low = body.lower()
    if kind == "svg" and "<html" not in low and "<!doctype" not in low:
        return (
            "<!doctype html>\n"
            "<html>\n"
            "<head>\n"
            '  <meta charset="utf-8" />\n'
            "  <style>\n"
            "    html, body {\n"
            "      margin: 0; padding: 0; width: 100vw; height: 100vh;\n"
            "      background: #0d1117; display: flex;\n"
            "      align-items: center; justify-content: center; overflow: hidden;\n"
            "    }\n"
            "    svg {\n"
            "      width: 92vw; height: 92vh;\n"
            "      max-width: 96vw; max-height: 96vh;\n"
            "      display: block;\n"
            "    }\n"
            "  </style>\n"
            "</head>\n"
            f"<body>\n{body}\n</body>\n"
            "</html>\n"
        )
    return body


_DOM_SUMMARY_JS = """
() => {
    const canvases = document.querySelectorAll('canvas').length;
    const svgs = document.querySelectorAll('svg').length;
    const controls = document.querySelectorAll(
        'button, input, select, textarea, a[href], [role="button"], [role="slider"]'
    ).length;
    const rawText = (document.body && document.body.innerText) ? document.body.innerText : '';
    const text = rawText.replace(/\\s+/g, ' ').trim().slice(0, 300);
    return { canvases, svgs, controls, text };
}
"""


async def render_artifact_preview(
    artifact: str,
    kind: str = "web_app",
    timeout_sec: float = 8.0,
    viewport: tuple[int, int] = (1024, 640),
) -> VisualRenderResult:
    """Render an HTML5 web app or SVG in headless Chromium and capture a JPEG preview.

    Lazily imports Playwright so callers work gracefully even without Playwright installed.
    Always closes Playwright/browser/page resources cleanly in ``finally``.
    """
    t0 = time.perf_counter()

    def _elapsed_ms() -> float:
        return round((time.perf_counter() - t0) * 1000.0, 2)

    if not artifact or not artifact.strip():
        return VisualRenderResult(ok=False, error="empty_artifact", render_ms=_elapsed_ms())

    async_playwright = _load_async_playwright()
    if async_playwright is None:
        return VisualRenderResult(
            ok=False,
            error="playwright_unavailable",
            render_ms=_elapsed_ms(),
        )

    html = _prepare_html_document(artifact, kind)
    width = max(160, int(viewport[0]))
    height = max(120, int(viewport[1]))
    budget_sec = max(1.0, float(timeout_sec))
    deadline = t0 + budget_sec

    console_errors: list[str] = []
    page_errors: list[str] = []
    resources: dict[str, Any] = {
        "pw": None,
        "browser": None,
        "context": None,
        "page": None,
    }

    async def _run_render() -> VisualRenderResult:
        context, eph_browser, eph_pw, _used_warm = await _open_warm_or_ephemeral_context(
            async_playwright,
            viewport={"width": width, "height": height},
        )
        resources["pw"] = eph_pw
        resources["browser"] = eph_browser
        resources["context"] = context
        page = await context.new_page()
        resources["page"] = page

        def _on_console(msg: Any) -> None:
            try:
                if getattr(msg, "type", "") == "error" and len(console_errors) < _MAX_CAPTURED_ERRORS:
                    txt = str(getattr(msg, "text", "") or "").strip()[:_MAX_ERROR_CHARS]
                    if txt and not _BENIGN_CONSOLE_RE.search(txt):
                        console_errors.append(txt)
            except Exception:
                pass

        def _on_pageerror(err: Any) -> None:
            try:
                if len(page_errors) < _MAX_CAPTURED_ERRORS:
                    txt = str(err).strip()[:_MAX_ERROR_CHARS]
                    if txt and not _BENIGN_CONSOLE_RE.search(txt):
                        page_errors.append(txt)
            except Exception:
                pass

        def _on_dialog(dialog: Any) -> None:
            asyncio.create_task(dialog.dismiss())

        page.on("console", _on_console)
        page.on("pageerror", _on_pageerror)
        page.on("dialog", _on_dialog)

        _is_3d_html = bool(
            re.search(r"three(?:\.module)?(?:\.min)?\.js|from\s+['\"]three['\"]|webglrenderer", html, re.I)
        )
        rem = max(0.4, deadline - time.perf_counter())
        content_timeout_ms = int(min(rem * (0.72 if _is_3d_html else 0.55), 7.5 if _is_3d_html else 4.5) * 1000)
        try:
            if not _is_3d_html:
                async def _serve_local_preview(route: Any) -> None:
                    req_url = str(getattr(route.request, "url", "") or "")
                    if req_url.startswith("http://apex.local"):
                        await route.fulfill(status=200, content_type="text/html; charset=utf-8", body=html)
                    else:
                        await route.abort()

                await page.route("**/*", _serve_local_preview)
                await page.goto(
                    "http://apex.local/index.html",
                    wait_until="domcontentloaded",
                    timeout=max(600, content_timeout_ms),
                )
            else:
                await _attach_offline_three_routes(page, html, allow_external_addons=True)
                try:
                    await page.goto(
                        "http://apex.local/index.html",
                        wait_until="load",
                        timeout=max(600, content_timeout_ms),
                    )
                except Exception as goto_exc:
                    if "Timeout" in type(goto_exc).__name__ or "timeout" in str(goto_exc).lower():
                        raise
                    await page.set_content(
                        html,
                        wait_until="load",
                        timeout=max(600, content_timeout_ms),
                    )
        except Exception as exc:
            # Allow slow/blocked external CDNs to abort cleanly while still capturing inline output.
            exc_name = type(exc).__name__
            if "Timeout" not in exc_name and "timeout" not in str(exc).lower():
                raise
            if not _is_3d_html:
                try:
                    await page.route("**/*", lambda route: route.abort())
                except Exception:
                    pass

        # Wait ~800ms (~1600ms for 3D ES-module WebGL scenes) bounded by remaining budget for frames to paint.
        rem_paint = deadline - time.perf_counter()
        if rem_paint > 0.25:
            max_paint = 1600.0 if _is_3d_html else 800.0
            paint_ms = int(min(max_paint, max(150.0, (rem_paint - 0.25) * 650.0)))
            await page.wait_for_timeout(paint_ms)
            try:
                await page.evaluate(
                    "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"
                )
            except Exception:
                pass

        # Extract compact DOM summary.
        dom_summary = "canvas=0 svg=0 controls=0 | text: (none)"
        try:
            info = await page.evaluate(_DOM_SUMMARY_JS)
            if isinstance(info, dict):
                c_n = int(info.get("canvases") or 0)
                s_n = int(info.get("svgs") or 0)
                k_n = int(info.get("controls") or 0)
                vis = str(info.get("text") or "").strip()[:_MAX_VISIBLE_TEXT_CHARS]
                dom_summary = f"canvas={c_n} svg={s_n} controls={k_n} | text: {vis or '(none)'}"
        except Exception:
            pass

        rem_shot = max(0.3, deadline - time.perf_counter())
        shot_timeout_ms = int(max(500.0, rem_shot * 1000.0))
        img_bytes = await page.screenshot(
            type="jpeg",
            quality=80,
            full_page=False,
            timeout=shot_timeout_ms,
        )
        is_blank, color_std = _analyze_image_blankness(img_bytes)
        png_b64 = base64.b64encode(img_bytes).decode("ascii")

        return VisualRenderResult(
            ok=True,
            png_b64=png_b64,
            mime="image/jpeg",
            console_errors=console_errors,
            page_errors=page_errors,
            is_blank=is_blank,
            color_std=color_std,
            dom_summary=dom_summary,
            render_ms=_elapsed_ms(),
            error="",
        )

    try:
        return await asyncio.wait_for(_run_render(), timeout=budget_sec)
    except asyncio.TimeoutError:
        return VisualRenderResult(
            ok=False,
            console_errors=console_errors,
            page_errors=page_errors,
            is_blank=True,
            color_std=0.0,
            render_ms=_elapsed_ms(),
            error=f"render_timeout_{budget_sec:.1f}s",
        )
    except Exception as exc:
        return VisualRenderResult(
            ok=False,
            console_errors=console_errors,
            page_errors=page_errors,
            is_blank=True,
            color_std=0.0,
            render_ms=_elapsed_ms(),
            error=f"{type(exc).__name__}: {str(exc)[:180]}",
        )
    finally:
        for key in ("page", "context", "browser"):
            obj = resources.get(key)
            if obj is not None:
                try:
                    await asyncio.wait_for(obj.close(), timeout=2.0)
                except Exception:
                    pass
        pw = resources.get("pw")
        if pw is not None:
            try:
                await asyncio.wait_for(pw.stop(), timeout=2.0)
            except Exception:
                pass


_LIB_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("Three.js", re.compile(r"\bTHREE\b|three(?:\.module)?(?:\.min)?\.js|three@", re.I)),
    ("WebGL", re.compile(r"getContext\s*\(\s*['\"]webgl2?['\"]|WebGLRenderer|gl_Position", re.I)),
    ("Canvas2D", re.compile(r"getContext\s*\(\s*['\"]2d['\"]", re.I)),
    ("WebAudio", re.compile(r"\b(?:webkit)?AudioContext\b", re.I)),
    ("Chart.js", re.compile(r"chart(?:\.umd)?(?:\.min)?\.js|new\s+Chart\s*\(", re.I)),
    ("D3.js", re.compile(r"\bd3\.select|d3(?:\.v\d+)?(?:\.min)?\.js", re.I)),
    ("p5.js", re.compile(r"p5(?:\.min)?\.js|\bcreateCanvas\s*\(", re.I)),
    ("Matter.js", re.compile(r"\bMatter\.Engine\b|matter(?:\.min)?\.js", re.I)),
    ("Phaser", re.compile(r"\bPhaser\.Game\b|phaser(?:\.min)?\.js", re.I)),
    ("TailwindCSS", re.compile(r"cdn\.tailwindcss\.com|tailwindcss", re.I)),
)

_SVG_PRIM_NAMES = (
    "path",
    "circle",
    "rect",
    "polygon",
    "ellipse",
    "line",
    "polyline",
    "text",
    "linearGradient",
    "radialGradient",
    "filter",
    "animate",
)


def _dedupe_keep_order(items: list[str], limit: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for raw in items:
        val = re.sub(r"\s+", " ", raw).strip()
        if not val or val in seen:
            continue
        seen.add(val)
        out.append(val)
        if len(out) >= limit:
            break
    return out


def _extract_ui_controls(text: str) -> list[str]:
    controls: list[str] = []

    for m in re.finditer(r"<button\b([^>]*)>(.*?)</button>", text, flags=re.I | re.S):
        attrs, inner = m.group(1), m.group(2)
        label = re.sub(r"<[^>]+>", " ", inner)
        label = re.sub(r"\s+", " ", label).strip()[:40]
        if not label:
            m_id = re.search(r'(?:aria-label|id)\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
            label = m_id.group(1).strip()[:40] if m_id else "button"
        controls.append(f"btn:{label}")

    for m in re.finditer(r"<input\b([^>]*)/?>", text, flags=re.I):
        attrs = m.group(1)
        m_type = re.search(r'type\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        itype = m_type.group(1).lower() if m_type else "text"
        m_name = re.search(r'(?:aria-label|id|name)\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        iname = m_name.group(1).strip()[:32] if m_name else itype
        controls.append(f"input[{itype}]:{iname}")

    for m in re.finditer(r"<select\b([^>]*)>", text, flags=re.I):
        attrs = m.group(1)
        m_name = re.search(r'(?:aria-label|id|name)\s*=\s*["\']([^"\']+)["\']', attrs, re.I)
        sname = m_name.group(1).strip()[:32] if m_name else "select"
        controls.append(f"select:{sname}")

    return _dedupe_keep_order(controls, limit=18)


def _extract_js_symbols(text: str) -> list[str]:
    names: list[str] = []
    # Prefer scanning inside <script> blocks if present, else full text.
    scripts = re.findall(r"<script\b[^>]*>(.*?)</script>", text, flags=re.I | re.S)
    src = "\n".join(scripts) if scripts else text

    for m in re.finditer(r"\b(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(", src):
        names.append(m.group(1))
    for m in re.finditer(
        r"\b(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>",
        src,
    ):
        names.append(m.group(1))
    for m in re.finditer(r"\bclass\s+([A-Za-z_$][A-Za-z0-9_$]*)\b", src):
        names.append(f"class {m.group(1)}")

    return _dedupe_keep_order(names, limit=24)


def compact_artifact_summary(
    artifact: str,
    kind: str = "web_app",
    max_chars: int = 3200,
) -> str:
    """Build a compact structural + head/tail summary of an HTML or SVG artifact.

    Prevents judge prompts from ingesting 2x48KB of raw HTML while preserving
    architecture, libraries, interactive controls, JS functions, and head/tail context.
    """
    budget = max(120, int(max_chars))
    text = artifact or ""
    byte_len = len(text.encode("utf-8"))
    line_count = text.count("\n") + (1 if text else 0)

    libs: list[str] = [name for name, pat in _LIB_PATTERNS if pat.search(text)]
    svg_counts: list[str] = []
    for prim in _SVG_PRIM_NAMES:
        cnt = len(re.findall(rf"<{prim}\b", text, flags=re.I))
        if cnt:
            svg_counts.append(f"{prim}:{cnt}")
    if svg_counts and "SVG" not in libs:
        libs.append("SVG")

    header_lines: list[str] = [
        f"[Artifact Summary | kind={kind} | lines={line_count} | bytes={byte_len} | chars={len(text)}]",
        f"Tech/Libs: {', '.join(libs) if libs else 'Vanilla HTML/CSS/JS'}",
    ]

    if svg_counts:
        vb_match = re.search(r'viewBox\s*=\s*["\']([^"\']+)["\']', text, flags=re.I)
        vb_str = f" viewBox='{vb_match.group(1)}'" if vb_match else ""
        header_lines.append(f"SVG Primitives:{vb_str} {', '.join(svg_counts)}")

    controls = _extract_ui_controls(text)
    if controls:
        header_lines.append(f"UI Controls ({len(controls)}): {', '.join(controls)}")

    js_syms = _extract_js_symbols(text)
    if js_syms:
        header_lines.append(f"JS Functions/Classes ({len(js_syms)}): {', '.join(js_syms)}")

    header = "\n".join(header_lines)
    if len(header) >= budget:
        return header[:budget]

    remaining = budget - len(header) - 2
    if not text or remaining < 40:
        return header[:budget]

    if len(text) <= remaining:
        out = f"{header}\n\n{text}"
        return out[:budget]

    sep = "\n... [clipped middle] ...\n"
    usable = remaining - len(sep)
    if usable < 20:
        return header[:budget]
    head_len = usable // 2
    tail_len = usable - head_len
    snippet = text[:head_len] + sep + text[-tail_len:]
    out = f"{header}\n\n{snippet}"
    return out[:budget]


def _extract_render_obj(cand: dict[str, Any]) -> VisualRenderResult | None:
    render = cand.get("render")
    if isinstance(render, VisualRenderResult):
        return render
    if isinstance(render, dict):
        return VisualRenderResult(
            ok=bool(render.get("ok", False)),
            png_b64=str(render.get("png_b64") or ""),
            mime=str(render.get("mime") or "image/jpeg"),
            console_errors=list(render.get("console_errors") or []),
            page_errors=list(render.get("page_errors") or []),
            is_blank=bool(render.get("is_blank", True)),
            color_std=float(render.get("color_std") or 0.0),
            dom_summary=str(render.get("dom_summary") or ""),
            render_ms=float(render.get("render_ms") or 0.0),
            error=str(render.get("error") or ""),
        )
    return None


def _candidate_code_len(cand: dict[str, Any]) -> int:
    for key in ("code", "artifact"):
        val = cand.get(key)
        if isinstance(val, str):
            return len(val)
    for key in ("length", "len"):
        val = cand.get(key)
        if isinstance(val, (int, float)):
            return int(val)
    return 0


def _candidate_is_healthy(cand: dict[str, Any]) -> bool:
    if not bool(cand.get("valid", False)):
        return False

    render = _extract_render_obj(cand)
    if "is_blank" in cand:
        is_blank = bool(cand["is_blank"])
    elif render is not None:
        is_blank = bool(render.is_blank or not render.ok)
    else:
        is_blank = False

    if is_blank:
        return False

    page_errors = list(cand.get("page_errors") or [])
    console_errors = list(cand.get("console_errors") or [])
    if render is not None:
        page_errors.extend(render.page_errors)
        console_errors.extend(render.console_errors)

    if page_errors or console_errors:
        return False
    return True


def should_expand_web_lanes(
    wave1_results: list[dict[str, Any]],
    level: str = "deep",
) -> bool:
    """2->4 Web-App Cascade gate.

    - ``ultra`` always expands to the full 4 lanes.
    - Fewer than 2 valid, non-blank, zero-error candidates -> expand (True).
    - At least 2 wave-1 candidates valid, non-blank, 0 errors, and rich (>=6000 chars)
      -> skip wave 2 (False) to save 50% tokens & wall time.
    - Otherwise expand (True).
    """
    if (level or "deep").strip().lower() == "ultra":
        return True

    if not wave1_results or len(wave1_results) < 2:
        return True

    healthy = [c for c in wave1_results if isinstance(c, dict) and _candidate_is_healthy(c)]
    if len(healthy) < 2:
        return True

    rich_healthy = [c for c in healthy if _candidate_code_len(c) >= _MIN_RICH_ARTIFACT_CHARS]
    if len(rich_healthy) >= 2:
        return False

    return True


def _parse_ab_choice(text: str) -> str | None:
    """Extract leading A or B vote from a Vision judge response."""
    clean = (text or "").strip()
    if not clean:
        return None
    m = re.match(r"^[\s\*\"'\(\[`#]*([AB])(?:\b|[^A-Za-z])", clean, flags=re.I)
    if m:
        return m.group(1).upper()
    m2 = re.search(r"\b(?:candidate|winner|choice|answer)\s*[:\-]?\s*([AB])\b", clean, flags=re.I)
    if m2:
        return m2.group(1).upper()
    return None


def _merge_usage(usages: list[dict[str, Any]]) -> dict[str, int]:
    prompt_total = 0
    completion_total = 0
    total_tokens = 0
    swarm_total = 0
    any_seen = False
    for u in usages:
        if not isinstance(u, dict) or not u:
            continue
        any_seen = True
        p = int(u.get("prompt_tokens") or 0)
        c = int(u.get("completion_tokens") or 0)
        t = int(u.get("total_tokens") or (p + c))
        s = int(u.get("swarm_total_tokens") or t)
        prompt_total += p
        completion_total += c
        total_tokens += t
        swarm_total += s
    if not any_seen:
        return {}
    return {
        "prompt_tokens": prompt_total,
        "completion_tokens": completion_total,
        "total_tokens": total_tokens,
        "swarm_total_tokens": swarm_total,
    }


def _render_is_clean(render: VisualRenderResult) -> bool:
    return (not render.is_blank) and (not render.page_errors) and (not render.console_errors)


async def visual_pairwise_judge(
    backend_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    backend_model: str,
    user_prompt: str,
    cand_a: dict[str, Any],
    cand_b: dict[str, Any],
) -> dict[str, Any]:
    """Compare two rendered candidates via deterministic gating + symmetric Vision judge.

    Returns a dict:
        {
            "winner": "A" | "B" | "TIE" | None,
            "method": "deterministic_visual_gate" | "vision_symmetric" | "fallback_needed",
            "votes": [...],
            "usage": {...},
        }
    """
    render_a = _extract_render_obj(cand_a)
    render_b = _extract_render_obj(cand_b)

    if (
        render_a is None
        or render_b is None
        or not render_a.ok
        or not render_b.ok
        or not render_a.png_b64
        or not render_b.png_b64
    ):
        return {
            "winner": None,
            "method": "fallback_needed",
            "votes": [],
            "usage": {},
        }

    # 1. Deterministic short-circuit: 0 LLM tokens when one render is clean/non-blank and the other fails.
    a_clean = _render_is_clean(render_a)
    b_clean = _render_is_clean(render_b)
    if a_clean and not b_clean:
        return {
            "winner": "A",
            "method": "deterministic_visual_gate",
            "votes": [
                {
                    "order": "deterministic",
                    "vote": "A",
                    "reason": (
                        f"B penalized (is_blank={render_b.is_blank}, "
                        f"page_errors={len(render_b.page_errors)}, "
                        f"console_errors={len(render_b.console_errors)})"
                    ),
                }
            ],
            "usage": {},
        }
    if b_clean and not a_clean:
        return {
            "winner": "B",
            "method": "deterministic_visual_gate",
            "votes": [
                {
                    "order": "deterministic",
                    "vote": "B",
                    "reason": (
                        f"A penalized (is_blank={render_a.is_blank}, "
                        f"page_errors={len(render_a.page_errors)}, "
                        f"console_errors={len(render_a.console_errors)})"
                    ),
                }
            ],
            "usage": {},
        }
    if (not render_a.is_blank) and render_b.is_blank:
        return {
            "winner": "A",
            "method": "deterministic_visual_gate",
            "votes": [{"order": "deterministic", "vote": "A", "reason": "B rendered blank"}],
            "usage": {},
        }
    if (not render_b.is_blank) and render_a.is_blank:
        return {
            "winner": "B",
            "method": "deterministic_visual_gate",
            "votes": [{"order": "deterministic", "vote": "B", "reason": "A rendered blank"}],
            "usage": {},
        }

    # 2. Symmetric position-swapped Vision call (A vs B AND B vs A in parallel).
    kind_a = str(cand_a.get("kind") or "web_app")
    kind_b = str(cand_b.get("kind") or "web_app")
    summary_a = compact_artifact_summary(str(cand_a.get("code") or ""), kind=kind_a, max_chars=1800)
    summary_b = compact_artifact_summary(str(cand_b.get("code") or ""), kind=kind_b, max_chars=1800)

    meta = {
        "A": {
            "img_url": f"data:{render_a.mime};base64,{render_a.png_b64}",
            "dom": render_a.dom_summary or "(none)",
            "runtime": (
                f"is_blank={render_a.is_blank}, color_std={render_a.color_std:.1f}, "
                f"page_errors={len(render_a.page_errors)}, console_errors={len(render_a.console_errors)}"
            ),
            "summary": summary_a,
        },
        "B": {
            "img_url": f"data:{render_b.mime};base64,{render_b.png_b64}",
            "dom": render_b.dom_summary or "(none)",
            "runtime": (
                f"is_blank={render_b.is_blank}, color_std={render_b.color_std:.1f}, "
                f"page_errors={len(render_b.page_errors)}, console_errors={len(render_b.console_errors)}"
            ),
            "summary": summary_b,
        },
    }

    system_prompt = (
        "You are a principal visual UI/UX designer and front-end engineer judging two rendered web/SVG candidates. "
        "Compare BOTH live rendered screenshots first, alongside their DOM summaries, runtime error counts, and compact code summaries. "
        "Prefer: (1) faithful fulfillment of the user's request and requested theme/palette, "
        "(2) crisp, visually rich, non-blank rendering with zero overlapping text/HUD/controls and strong visual hierarchy, "
        "(3) zero runtime errors and responsive interactive controls.\n"
        f"{design_craft.ANTI_AI_VISUAL_JUDGE_RUBRIC}\n"
        "Start your reply immediately with ONLY one capital letter: A or B."
    )

    async def _call_pair(first_key: str, second_key: str, order_label: str) -> dict[str, Any]:
        first = meta[first_key]
        second = meta[second_key]
        payload = {
            "model": backend_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                f"User Request:\n{(user_prompt or '')[:4000]}\n\n"
                                f"=== Candidate A ===\n"
                                f"Runtime: {first['runtime']}\n"
                                f"DOM: {first['dom']}\n"
                                f"{first['summary']}\n"
                                f"Screenshot of Candidate A:"
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": first["img_url"]}},
                        {
                            "type": "text",
                            "text": (
                                f"\n=== Candidate B ===\n"
                                f"Runtime: {second['runtime']}\n"
                                f"DOM: {second['dom']}\n"
                                f"{second['summary']}\n"
                                f"Screenshot of Candidate B:"
                            ),
                        },
                        {"type": "image_url", "image_url": {"url": second["img_url"]}},
                        {
                            "type": "text",
                            "text": "\nWhich candidate is better overall? Answer with A or B first:",
                        },
                    ],
                },
            ],
            "max_tokens": 1024,
            "temperature": 0.0,
            "reasoning_effort": "low",
        }
        resp = await backend_chat(payload)
        choices = resp.get("choices") or [{}]
        raw_text = str(((choices[0] or {}).get("message") or {}).get("content") or "").strip()
        raw_slot = _parse_ab_choice(raw_text)
        mapped = first_key if raw_slot == "A" else (second_key if raw_slot == "B" else None)
        return {
            "order": order_label,
            "raw_choice": raw_slot,
            "mapped": mapped,
            "excerpt": raw_text[:120],
            "usage": resp.get("usage") if isinstance(resp.get("usage"), dict) else {},
        }

    res_fwd, res_rev = await asyncio.gather(
        _call_pair("A", "B", "A_vs_B"),
        _call_pair("B", "A", "B_vs_A"),
        return_exceptions=True,
    )

    votes: list[dict[str, Any]] = []
    usages: list[dict[str, Any]] = []
    mapped_votes: list[str] = []

    for label, res in (("A_vs_B", res_fwd), ("B_vs_A", res_rev)):
        if isinstance(res, Exception):
            votes.append({"order": label, "raw_choice": None, "mapped": None, "error": str(res)[:160]})
            continue
        usages.append(res.get("usage") or {})
        votes.append(
            {
                "order": res["order"],
                "raw_choice": res["raw_choice"],
                "mapped": res["mapped"],
                "excerpt": res["excerpt"],
            }
        )
        if res["mapped"] in ("A", "B"):
            mapped_votes.append(res["mapped"])

    agg_usage = _merge_usage(usages)

    if len(mapped_votes) < 2:
        return {
            "winner": None,
            "method": "fallback_needed",
            "votes": votes,
            "usage": agg_usage,
        }

    winner = mapped_votes[0] if mapped_votes[0] == mapped_votes[1] else "TIE"
    return {
        "winner": winner,
        "method": "vision_symmetric",
        "votes": votes,
        "usage": agg_usage,
    }


# ---------------------------------------------------------------------------
# 3D Multi-Angle Capture & Deterministic Geometry Auditor (0-token checks)
# ---------------------------------------------------------------------------

_THREE_RENDER_HOOK_RE = re.compile(
    r"\b([A-Za-z_$][\w$]*)\.render\s*\(\s*([A-Za-z_$][\w$]*)\s*,\s*([A-Za-z_$][\w$]*)\s*\)"
)

_GEO_AUDIT_JS = """
() => {
  const ctx = window.__APEX_3D__;
  if (!ctx || !ctx.scene || !ctx.camera || !ctx.renderer) {
    return { ok: false, error: "three_hook_not_captured" };
  }
  const { scene, camera, renderer } = ctx;
  scene.updateMatrixWorld(true);

  const issues = [];
  const meshInfos = [];
  let totalMeshes = 0;
  let totalCustomGeo = 0;

  const heroMeshes = [];
  scene.traverse((obj) => {
    if (!obj || !obj.isMesh || !obj.geometry || !obj.visible) return;
    totalMeshes++;
    const geo = obj.geometry;
    geo.computeBoundingBox();
    if (!geo.boundingBox) return;
    const wb = geo.boundingBox.clone().applyMatrix4(obj.matrixWorld);
    const sz = {
      x: wb.max.x - wb.min.x,
      y: wb.max.y - wb.min.y,
      z: wb.max.z - wb.min.z,
    };
    const maxDim = Math.max(sz.x, sz.y, sz.z);
    const cx = (wb.min.x + wb.max.x) * 0.5;
    const cy = (wb.min.y + wb.max.y) * 0.5;
    const cz = (wb.min.z + wb.max.z) * 0.5;
    if (maxDim < 55 && maxDim > 0.02) {
      heroMeshes.push({ obj, wb, sz, maxDim, center: [cx, cy, cz] });
    }

    const gtype = geo.type || "BufferGeometry";
    const mat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
    const matSide = mat && typeof mat.side === "number" ? mat.side : 0;

    if (gtype === "BufferGeometry" && geo.attributes && geo.attributes.position) {
      totalCustomGeo++;
      const pos = geo.attributes.position;
      const idx = geo.index;
      const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
      if (triCount >= 4 && triCount <= 40000) {
        let lx = 0, ly = 0, lz = 0;
        for (let i = 0; i < pos.count; i++) {
          lx += pos.getX(i); ly += pos.getY(i); lz += pos.getZ(i);
        }
        lx /= pos.count; ly /= pos.count; lz /= pos.count;

        let inwardCount = 0;
        let frontCapInward = 0;
        let frontCapTotal = 0;
        const maxZ = geo.boundingBox.max.z;
        const minZ = geo.boundingBox.min.z;
        const zSpan = Math.max(1e-4, maxZ - minZ);
        const edgeMap = new Map();

        const addEdge = (u, v) => {
          const k = u + "_" + v;
          edgeMap.set(k, (edgeMap.get(k) || 0) + 1);
        };

        for (let t = 0; t < triCount; t++) {
          const i0 = idx ? idx.getX(t * 3) : t * 3;
          const i1 = idx ? idx.getX(t * 3 + 1) : t * 3 + 1;
          const i2 = idx ? idx.getX(t * 3 + 2) : t * 3 + 2;
          if (idx) {
            addEdge(i0, i1); addEdge(i1, i2); addEdge(i2, i0);
          }
          const x0 = pos.getX(i0), y0 = pos.getY(i0), z0 = pos.getZ(i0);
          const x1 = pos.getX(i1), y1 = pos.getY(i1), z1 = pos.getZ(i1);
          const x2 = pos.getX(i2), y2 = pos.getY(i2), z2 = pos.getZ(i2);
          const e1x = x1 - x0, e1y = y1 - y0, e1z = z1 - z0;
          const e2x = x2 - x0, e2y = y2 - y0, e2z = z2 - z0;
          const nx = e1y * e2z - e1z * e2y;
          const ny = e1z * e2x - e1x * e2z;
          const nz = e1x * e2y - e1y * e2x;
          const fcx = (x0 + x1 + x2) / 3 - lx;
          const fcy = (y0 + y1 + y2) / 3 - ly;
          const fcz = (z0 + z1 + z2) / 3 - lz;
          const dot = nx * fcx + ny * fcy + nz * fcz;
          if (dot < -1e-5) inwardCount++;
          const avgZ = (z0 + z1 + z2) / 3;
          if (avgZ > maxZ - zSpan * 0.08) {
            frontCapTotal++;
            if (nz < -1e-5) frontCapInward++;
          }
        }

        let openEdges = 0;
        if (idx) {
          for (const [k, cnt] of edgeMap.entries()) {
            const parts = k.split("_");
            const rev = parts[1] + "_" + parts[0];
            if (!edgeMap.has(rev)) openEdges += cnt;
          }
        }

        const inwardRatio = inwardCount / triCount;
        if (matSide === 0 && (inwardRatio > 0.22 || (frontCapTotal >= 3 && frontCapInward / frontCapTotal > 0.45))) {
          issues.push(
            "BACKFACE_CULLED_HULL: custom BufferGeometry (tris=" + triCount + ", size=" + sz.x.toFixed(1) + "x" + sz.y.toFixed(1) + "x" + sz.z.toFixed(1) + ", FrontSide) has " + (inwardRatio*100).toFixed(0) + "% inward triangles and " + frontCapInward + "/" + frontCapTotal + " inverted +Z front-cap triangles -> front/shell looks HOLLOW/OPEN!"
          );
        }
        // P0-4: Only flag OPEN_BOUNDARY_MESH on thick volumetric FrontSide shells (hulls/bodies),
        // never on thin DoubleSide sails or flared upturned pagoda roof eaves.
        if (idx && openEdges > 0 && matSide === 0 && triCount >= 20 && maxDim > 3.0 && sz.y > 1.8) {
          issues.push(
            "OPEN_BOUNDARY_MESH: custom volumetric FrontSide BufferGeometry (tris=" + triCount + ", size=" + sz.x.toFixed(1) + "x" + sz.y.toFixed(1) + "x" + sz.z.toFixed(1) + ") has " + openEdges + " unclosed boundary half-edges (check bow/stern/deck closure)."
          );
        }
      }
    }

    meshInfos.push({
      type: gtype,
      side: matSide,
      transparent: !!(mat && mat.transparent),
      min: [wb.min.x, wb.min.y, wb.min.z],
      max: [wb.max.x, wb.max.y, wb.max.z],
      sz: [sz.x, sz.y, sz.z],
      center: [cx, cy, cz],
      maxDim,
    });
  });

  const sheets = meshInfos.filter(
    (m) => (m.type === "ShapeGeometry" || m.type === "PlaneGeometry") && !m.transparent && m.maxDim > 0.8 && m.maxDim < 18 && m.sz[1] > 0.6
  );
  const overlap3D = (a, b, pad = 0.08) => {
    const ox = Math.min(a.max[0], b.max[0]) - Math.max(a.min[0], b.min[0]);
    const oy = Math.min(a.max[1], b.max[1]) - Math.max(a.min[1], b.min[1]);
    const oz = Math.min(a.max[2], b.max[2]) - Math.max(a.min[2], b.min[2]);
    if (ox > pad && oy > pad && oz > pad) return { ox, oy, oz, vol: ox * oy * oz };
    return null;
  };
  for (let i = 0; i < sheets.length; i++) {
    for (let j = i + 1; j < sheets.length; j++) {
      const a = sheets[i], b = sheets[j];
      const ov = overlap3D(a, b, 0.15);
      if (ov && (a.type === "ShapeGeometry" || b.type === "ShapeGeometry" || ov.vol > 0.35)) {
        issues.push(
          "SHEET_CLIPPING: " + a.type + " (center=[" + a.center.map(v=>v.toFixed(1)).join(",") + "], size=[" + a.sz.map(v=>v.toFixed(1)).join(",") + "]) intersects " + b.type + " (center=[" + b.center.map(v=>v.toFixed(1)).join(",") + "], size=[" + b.sz.map(v=>v.toFixed(1)).join(",") + "]) by overlap=[" + ov.ox.toFixed(2) + "," + ov.oy.toFixed(2) + "," + ov.oz.toFixed(2) + "] -> check sail/fin rotation & placement!"
        );
      }
    }
  }

  // Exclude huge flat ground/ocean/base plates (> 18u wide with thin Y) so close-up views frame the actual hero assembly!
  const coreMeshes = heroMeshes.filter((h) => {
    const mat = Array.isArray(h.obj.material) ? h.obj.material[0] : h.obj.material;
    if (mat && mat.transparent) return false;
    if (h.maxDim > 18 && h.sz.y < 3.0) return false;
    return h.maxDim < 20 && h.center[1] > -3.5;
  });
  const targetList = coreMeshes.length >= 3 ? coreMeshes : heroMeshes;
  let minX = 1e9, minY = 1e9, minZ = 1e9, maxX = -1e9, maxY = -1e9, maxZ = -1e9;
  for (const h of targetList) {
    minX = Math.min(minX, h.wb.min.x); minY = Math.min(minY, h.wb.min.y); minZ = Math.min(minZ, h.wb.min.z);
    maxX = Math.max(maxX, h.wb.max.x); maxY = Math.max(maxY, h.wb.max.y); maxZ = Math.max(maxZ, h.wb.max.z);
  }
  if (!isFinite(minX)) { minX = -5; minY = -2; minZ = -5; maxX = 5; maxY = 5; maxZ = 5; }
  const hCenter = [(minX + maxX) * 0.5, (minY + maxY) * 0.5, (minZ + maxZ) * 0.5];
  const hSpan = [maxX - minX, maxY - minY, maxZ - minZ];
  const hRadius = Math.max(3.5, Math.hypot(hSpan[0], hSpan[1], hSpan[2]) * 0.52);

  // P0-3: Deterministic camera frustum clipping audit (project 8 heroBox corners into NDC)
  try {
    camera.updateMatrixWorld(true);
    if (camera.projectionMatrix) {
      const mvp = camera.projectionMatrix.clone().multiply(camera.matrixWorldInverse);
      let maxAbsX = 0, maxNdcY = -9, minNdcY = 9;
      const xs = [minX, maxX], ys = [minY, maxY], zs = [minZ, maxZ];
      for (const px of xs) for (const py of ys) for (const pz of zs) {
        const vx = px, vy = py, vz = pz;
        const e = mvp.elements;
        const w = e[3]*vx + e[7]*vy + e[11]*vz + e[15];
        if (w > 1e-4) {
          const nx = (e[0]*vx + e[4]*vy + e[8]*vz + e[12]) / w;
          const ny = (e[1]*vx + e[5]*vy + e[9]*vz + e[13]) / w;
          if (Math.abs(nx) > maxAbsX) maxAbsX = Math.abs(nx);
          if (ny > maxNdcY) maxNdcY = ny;
          if (ny < minNdcY) minNdcY = ny;
        }
      }
      if (maxNdcY > 0.92 || minNdcY < -0.95 || maxAbsX > 0.96) {
        const pull = Math.max(1.25, Math.min(1.85, Math.max(maxNdcY / 0.80, maxAbsX / 0.85, 1.25)));
        issues.push(
          "HERO_FRUSTUM_CLIPPED: initial camera clips hero silhouette (maxNdcY=" + maxNdcY.toFixed(2) + ", minNdcY=" + minNdcY.toFixed(2) + ", maxAbsX=" + maxAbsX.toFixed(2) + ") -> pull initial camera distance back ~" + pull.toFixed(2) + "x and aim controls.target at hero center so ~15% sky margin stays visible above the tallest mast/spire!"
        );
      }
    }
  } catch (_e) {}

  window.__APEX_3D_ORIG_CAM__ = {
    pos: camera.position.toArray(),
    quat: camera.quaternion.toArray(),
  };

  return {
    ok: true,
    total_meshes: totalMeshes,
    custom_geometries: totalCustomGeo,
    sheet_meshes: sheets.length,
    hero_center: hCenter,
    hero_span: hSpan,
    hero_radius: hRadius,
    issues: issues.slice(0, 12),
  };
}
"""


def _inject_three_capture_hook(html: str) -> str:
    """Non-invasively expose `(scene, camera, renderer)` on `window.__APEX_3D__` inside the preview copy."""
    if "__APEX_3D__" in html:
        return html
    out = re.sub(
        r"\bnew\s+((?:THREE\.)?EffectComposer)\s*\(\s*([A-Za-z_$][\w$.]*)",
        r"new \1(((__r)=>{if(__r&&__r.isWebGLRenderer)window.__APEX_3D_R__=__r;return __r;})(\2)",
        html,
        count=2,
    )
    out = re.sub(
        r"\bnew\s+((?:THREE\.)?RenderPass)\s*\(\s*([A-Za-z_$][\w$.]*)\s*,\s*([A-Za-z_$][\w$.]*)",
        r"new \1(((__s,__c)=>{if(__s&&__s.isScene&&__c&&__c.isCamera&&!window.__APEX_3D__)"
        r"{window.__APEX_3D__={renderer:window.__APEX_3D_R__||null,scene:__s,camera:__c};}return __s;})(\2,\3),\3",
        out,
        count=2,
    )
    return _THREE_RENDER_HOOK_RE.sub(
        r"((window.__APEX_3D__={renderer:\1,scene:\2,camera:\3}),\1.render(\2,\3))",
        out,
        count=3,
    )


def _mean_image_diff(raw_a: bytes, raw_b: bytes) -> float:
    """Compute mean absolute RGB pixel difference (0..255) between two rendered frames."""
    try:
        from PIL import Image, ImageChops, ImageStat  # noqa: PLC0415

        im_a = Image.open(io.BytesIO(raw_a)).convert("RGB")
        im_b = Image.open(io.BytesIO(raw_b)).convert("RGB")
        if im_a.size != im_b.size:
            im_b = im_b.resize(im_a.size, Image.Resampling.BILINEAR)
        diff = ImageChops.difference(im_a, im_b)
        means = ImageStat.Stat(diff).mean
        return float(sum(means) / max(1, len(means)))
    except Exception:
        return -1.0

def _stitch_2x2_contact_sheet(labeled_jpegs: list[tuple[str, bytes]]) -> bytes:
    """Stitch up to 4 labeled view JPEGs into a crisp 2x2 contact sheet using Pillow."""
    from PIL import Image, ImageDraw  # noqa: PLC0415

    imgs: list[tuple[str, Any]] = []
    for label, raw in labeled_jpegs[:4]:
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        imgs.append((label, im))
    if not imgs:
        return b""
    tw, th = imgs[0][1].size
    bar_h = 28
    cell_h = th + bar_h
    sheet = Image.new("RGB", (tw * 2, cell_h * 2), (14, 18, 26))
    draw = ImageDraw.Draw(sheet)
    positions = [(0, 0), (tw, 0), (0, cell_h), (tw, cell_h)]
    for idx, (label, im) in enumerate(imgs):
        px, py = positions[idx]
        if im.size != (tw, th):
            im = im.resize((tw, th), Image.Resampling.LANCZOS)
        draw.rectangle([px, py, px + tw, py + bar_h], fill=(20, 26, 38))
        draw.text((px + 10, py + 7), label, fill=(242, 232, 200))
        sheet.paste(im, (px, py + bar_h))
    draw.line([(tw, 0), (tw, cell_h * 2)], fill=(70, 82, 104), width=2)
    draw.line([(0, cell_h), (tw * 2, cell_h)], fill=(70, 82, 104), width=2)
    out = io.BytesIO()
    sheet.save(out, format="JPEG", quality=86)
    return out.getvalue()


async def audit_3d_scene_multiview(
    html_code: str,
    *,
    width: int = 640,
    height: int = 400,
    timeout_sec: float = 18.0,
) -> dict[str, Any]:
    """Render a 3D Three.js scene from 4 canonical angles AND run deterministic geometry checks."""
    t0 = time.perf_counter()
    pw_mod = _load_async_playwright()
    if pw_mod is None:
        return {"ok": False, "error": "playwright_unavailable", "geometry_issues": [], "views_b64": {}}

    hooked_html = _inject_three_capture_hook(_prepare_html_document(html_code, "web_app"))
    page_errors: list[str] = []
    console_errors: list[str] = []
    resources: dict[str, Any] = {"pw": None, "browser": None, "context": None, "page": None}

    async def _run() -> dict[str, Any]:
        context, eph_browser, eph_pw, _used_warm = await _open_warm_or_ephemeral_context(
            pw_mod,
            viewport={"width": width, "height": height},
        )
        resources["pw"] = eph_pw
        resources["browser"] = eph_browser
        resources["context"] = context
        page = await context.new_page()
        resources["page"] = page
        page.on(
            "pageerror",
            lambda e: page_errors.append(str(e)[:_MAX_ERROR_CHARS])
            if len(page_errors) < _MAX_CAPTURED_ERRORS and not _BENIGN_CONSOLE_RE.search(str(e))
            else None,
        )
        page.on(
            "console",
            lambda m: console_errors.append(str(m.text)[:_MAX_ERROR_CHARS])
            if getattr(m, "type", "") == "error"
            and len(console_errors) < _MAX_CAPTURED_ERRORS
            and not _BENIGN_CONSOLE_RE.search(str(m.text))
            else None,
        )
        page.on("dialog", lambda d: asyncio.create_task(d.dismiss()))

        await _attach_offline_three_routes(page, hooked_html, allow_external_addons=True)
        try:
            await page.goto(
                "http://apex.local/index.html",
                wait_until="load",
                timeout=int(min(9.0, timeout_sec * 0.5) * 1000),
            )
        except Exception as goto_exc:
            if "Timeout" not in type(goto_exc).__name__ and "timeout" not in str(goto_exc).lower():
                await page.set_content(hooked_html, wait_until="load", timeout=int(min(9.0, timeout_sec * 0.5) * 1000))
        await page.wait_for_timeout(1400)
        try:
            await page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        except Exception:
            pass

        hero_bytes = await page.screenshot(type="jpeg", quality=84)
        views_raw: list[tuple[str, bytes]] = [("1. HERO 3/4 (DEFAULT)", hero_bytes)]
        views_b64: dict[str, str] = {"hero_34": base64.b64encode(hero_bytes).decode("ascii")}

        audit = await page.evaluate(_GEO_AUDIT_JS)
        if not isinstance(audit, dict) or not audit.get("ok"):
            return {
                "ok": True,
                "hook_captured": False,
                "geometry_issues": [],
                "mesh_stats": {},
                "contact_sheet_b64": views_b64["hero_34"],
                "views_b64": views_b64,
                "page_errors": page_errors,
                "console_errors": console_errors,
                "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            }

        cx, cy, cz = audit["hero_center"]
        rad = float(audit["hero_radius"])
        dist = max(9.5, rad * 1.65)
        angles = [
            ("front_bow", "2. FRONT / BOW (+Z CLOSE-UP)", [cx + dist * 0.26, cy + rad * 0.30, cz + dist * 0.96]),
            ("side_profile", "3. SIDE PROFILE (+X ELEVATION)", [cx + dist * 1.15, cy + rad * 0.18, cz]),
            ("rear_top", "4. REAR / UPPER 3/4 (-Z STERN)", [cx - dist * 0.52, cy + rad * 0.72, cz - dist * 0.88]),
        ]

        # Hide HUD overlays during diagnostic close-ups (Panels 2-4) & pause rAF camera overwrite
        await page.evaluate("""() => {
            window.__APEX_ORIG_RAF__ = window.requestAnimationFrame;
            window.requestAnimationFrame = () => 0;
            for (const el of document.querySelectorAll('body > *:not(canvas)')) {
                el.dataset.apexOrigDisplay = el.style.display || '';
                el.style.display = 'none';
            }
        }""")

        for key, label, pos in angles:
            try:
                await page.evaluate(
                    """([p, t]) => {
                        const ctx = window.__APEX_3D__;
                        if (!ctx) return;
                        ctx.camera.position.set(p[0], p[1], p[2]);
                        ctx.camera.lookAt(t[0], t[1], t[2]);
                        ctx.camera.updateMatrixWorld(true);
                        ctx.renderer.render(ctx.scene, ctx.camera);
                    }""",
                    [pos, [cx, cy, cz]],
                )
                await page.wait_for_timeout(80)
                shot = await page.screenshot(type="jpeg", quality=86)
                views_raw.append((label, shot))
                views_b64[key] = base64.b64encode(shot).decode("ascii")
            except Exception:
                pass

        sheet_bytes = await asyncio.to_thread(_stitch_2x2_contact_sheet, views_raw)
        return {
            "ok": True,
            "hook_captured": True,
            "geometry_issues": list(audit.get("issues") or []),
            "mesh_stats": {
                "total_meshes": int(audit.get("total_meshes") or 0),
                "custom_geometries": int(audit.get("custom_geometries") or 0),
                "sheet_meshes": int(audit.get("sheet_meshes") or 0),
                "hero_span": [round(float(v), 2) for v in (audit.get("hero_span") or [])],
            },
            "contact_sheet_b64": base64.b64encode(sheet_bytes).decode("ascii") if sheet_bytes else views_b64["hero_34"],
            "views_b64": views_b64,
            "page_errors": page_errors,
            "console_errors": console_errors,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }

    try:
        return await asyncio.wait_for(_run(), timeout=max(4.0, float(timeout_sec)))
    except Exception as exc:
        return {
            "ok": False,
            "error": f"{type(exc).__name__}: {str(exc)[:180]}",
            "geometry_issues": [],
            "views_b64": {},
            "page_errors": page_errors,
            "console_errors": console_errors,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
        }
    finally:
        for res_key in ("page", "context", "browser", "pw"):
            obj = resources.get(res_key)
            if obj is not None:
                try:
                    if res_key == "pw":
                        await obj.stop()
                    else:
                        await obj.close()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Fast Single-Load Warm-Chromium 4-Panel Multi-View 3D Telemetry Capture (v6)
# ---------------------------------------------------------------------------

_WEBGL_INIT_HOOK_JS = r"""
(() => {
  window.__APEX_GL_STATS__ = {
    frame_draws: 0,
    frame_tris: 0,
    last_frame_draws: 0,
    last_frame_tris: 0,
    max_frame_tris: 0,
    webgl_contexts: 0,
    webgl2: false,
  };
  function triCountFromMode(mode, count) {
    if (!count || count <= 0) return 0;
    if (mode === 4) return Math.floor(count / 3);
    if (mode === 5 || mode === 6) return Math.max(0, count - 2);
    return 0;
  }
  function patchProto(proto, isGL2) {
    if (!proto || proto.__apexPatched) return;
    proto.__apexPatched = true;
    const origDE = proto.drawElements;
    if (origDE) {
      proto.drawElements = function(mode, count, type, offset) {
        const t = triCountFromMode(mode, count);
        const s = window.__APEX_GL_STATS__;
        s.frame_draws++; s.frame_tris += t;
        return origDE.call(this, mode, count, type, offset);
      };
    }
    const origDA = proto.drawArrays;
    if (origDA) {
      proto.drawArrays = function(mode, first, count) {
        const t = triCountFromMode(mode, count);
        const s = window.__APEX_GL_STATS__;
        s.frame_draws++; s.frame_tris += t;
        return origDA.call(this, mode, first, count);
      };
    }
    if (isGL2) {
      const origDEI = proto.drawElementsInstanced;
      if (origDEI) {
        proto.drawElementsInstanced = function(mode, count, type, offset, primcount) {
          const t = triCountFromMode(mode, count) * Math.max(1, primcount || 1);
          const s = window.__APEX_GL_STATS__;
          s.frame_draws++; s.frame_tris += t;
          return origDEI.call(this, mode, count, type, offset, primcount);
        };
      }
      const origDAI = proto.drawArraysInstanced;
      if (origDAI) {
        proto.drawArraysInstanced = function(mode, first, count, primcount) {
          const t = triCountFromMode(mode, count) * Math.max(1, primcount || 1);
          const s = window.__APEX_GL_STATS__;
          s.frame_draws++; s.frame_tris += t;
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
      s.frame_draws = 0;
      s.frame_tris = 0;
    }
    requestAnimationFrame(tick);
  }
  requestAnimationFrame(tick);
})();
"""

_TELEMETRY_3D_DOM_JS = r"""
() => {
  const glStats = window.__APEX_GL_STATS__ || {};
  const ctx = window.__APEX_3D__ || null;
  const vw = Math.max(1, window.innerWidth || 1440);
  const vh = Math.max(1, window.innerHeight || 900);
  const out = {
    hook_captured: false,
    webgl_contexts: Number(glStats.webgl_contexts || 0),
    webgl_mesh_count: 0,
    instanced_mesh_count: 0,
    webgl_triangle_count: Number(glStats.max_frame_tris || glStats.last_frame_tris || 0),
    webgl_texture_count: 0,
    webgl_light_count: 0,
    has_ibl: false,
    has_shadows: false,
    hero_clipped: null,
    hero_fill_ratio: null,
    ndc_bounds: null,
    hero_center: [0, 0, 0],
    hero_radius: 6.0,
    geo_issues: [],
    hud_coverage_ratio: 0.0,
    dom_overlaps: 0,
    contrast_samples: [],
    visible_text_blob: "",
    canvas_rects: [],
  };

  if (ctx && ctx.scene && ctx.camera) {
    out.hook_captured = true;
    const { scene, camera, renderer, heroGroup } = ctx;
    try { scene.updateMatrixWorld(true); } catch (_e) {}
    try { camera.updateMatrixWorld(true); } catch (_e) {}

    let rendererTris = 0;
    let rendererTex = 0;
    if (renderer) {
      try {
        out.has_shadows = !!(renderer.shadowMap && renderer.shadowMap.enabled);
        if (renderer.info) {
          rendererTris = Number(renderer.info.render?.triangles || 0);
          rendererTex = Number(renderer.info.memory?.textures || 0);
        }
      } catch (_e) {}
    }
    out.has_ibl = !!scene.environment;

    const texSet = new Set();
    const heroMeshes = [];
    const allMeshes = [];
    let sceneTris = 0;

    function collectMatTex(mat) {
      if (!mat) return;
      const mats = Array.isArray(mat) ? mat : [mat];
      const keys = [
        "map", "normalMap", "bumpMap", "roughnessMap", "metalnessMap",
        "alphaMap", "aoMap", "emissiveMap", "envMap", "displacementMap",
        "lightMap", "clearcoatMap", "transmissionMap"
      ];
      for (const m of mats) {
        if (!m) continue;
        for (const k of keys) {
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
      if (obj.isLight) {
        out.webgl_light_count++;
        if (obj.castShadow) out.has_shadows = true;
        return;
      }
      if (obj.isPoints) {
        collectMatTex(obj.material);
        return;
      }
      if (!obj.isMesh || !obj.geometry) return;
      out.webgl_mesh_count++;
      const geo = obj.geometry;
      collectMatTex(obj.material);

      let tris = 0;
      try {
        if (geo.index) tris = Math.floor(geo.index.count / 3);
        else if (geo.attributes && geo.attributes.position) tris = Math.floor(geo.attributes.position.count / 3);
        if (obj.isInstancedMesh) {
          out.instanced_mesh_count++;
          tris *= Math.max(1, Number(obj.count || 0));
        }
      } catch (_e) {}
      sceneTris += tris;

      try {
        if (!geo.boundingBox) geo.computeBoundingBox();
        if (geo.boundingBox) {
          const wb = geo.boundingBox.clone().applyMatrix4(obj.matrixWorld);
          const sx = wb.max.x - wb.min.x;
          const sy = wb.max.y - wb.min.y;
          const sz = wb.max.z - wb.min.z;
          const maxDim = Math.max(sx, sy, sz);
          const mat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
          const isBackSide = !!(mat && mat.side === 1);
          const info = { wb, maxDim, sy };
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

    out.webgl_texture_count = Math.max(rendererTex, texSet.size);
    out.webgl_triangle_count = Math.max(sceneTris, rendererTris, out.webgl_triangle_count);

    const targetMeshes = [];
    if (heroGroup && typeof heroGroup.traverse === "function") {
      heroGroup.traverse((o) => {
        if (!o || !o.isMesh || !o.visible || !o.geometry) return;
        try {
          if (!o.geometry.boundingBox) o.geometry.computeBoundingBox();
          if (!o.geometry.boundingBox) return;
          const wb = o.geometry.boundingBox.clone().applyMatrix4(o.matrixWorld);
          const maxDim = Math.max(wb.max.x - wb.min.x, wb.max.y - wb.min.y, wb.max.z - wb.min.z);
          if (maxDim < 85 && maxDim > 0.01) targetMeshes.push({ wb });
        } catch (_e) {}
      });
    }
    const sourceList = targetMeshes.length >= 2 ? targetMeshes : (heroMeshes.length >= 1 ? heroMeshes : allMeshes);
    let minX = 1e9, minY = 1e9, minZ = 1e9, maxX = -1e9, maxY = -1e9, maxZ = -1e9;
    for (const h of sourceList) {
      if (!h.wb || !isFinite(h.wb.min.x) || !isFinite(h.wb.max.x)) continue;
      minX = Math.min(minX, h.wb.min.x);
      minY = Math.min(minY, h.wb.min.y);
      minZ = Math.min(minZ, h.wb.min.z);
      maxX = Math.max(maxX, h.wb.max.x);
      maxY = Math.max(maxY, h.wb.max.y);
      maxZ = Math.max(maxZ, h.wb.max.z);
    }

    if (isFinite(minX) && camera.projectionMatrix) {
      out.hero_center = [
        Number(((minX + maxX) * 0.5).toFixed(3)),
        Number(((minY + maxY) * 0.5).toFixed(3)),
        Number(((minZ + maxZ) * 0.5).toFixed(3)),
      ];
      out.hero_radius = Number(
        Math.max(2.5, Math.hypot(maxX - minX, maxY - minY, maxZ - minZ) * 0.5).toFixed(3)
      );
      try {
        const mvp = camera.projectionMatrix.clone().multiply(camera.matrixWorldInverse);
        const e = mvp.elements;
        let ndcMinX = 9, ndcMaxX = -9, ndcMinY = 9, ndcMaxY = -9;
        let anyInFront = false;
        const xs = [minX, (minX + maxX) * 0.5, maxX];
        const ys = [minY, (minY + maxY) * 0.5, maxY];
        const zs = [minZ, (minZ + maxZ) * 0.5, maxZ];
        for (const vx of xs) {
          for (const vy of ys) {
            for (const vz of zs) {
              const w = e[3] * vx + e[7] * vy + e[11] * vz + e[15];
              if (w > 1e-4) {
                anyInFront = true;
                const nx = (e[0] * vx + e[4] * vy + e[8] * vz + e[12]) / w;
                const ny = (e[1] * vx + e[5] * vy + e[9] * vz + e[13]) / w;
                if (nx < ndcMinX) ndcMinX = nx;
                if (nx > ndcMaxX) ndcMaxX = nx;
                if (ny < ndcMinY) ndcMinY = ny;
                if (ny > ndcMaxY) ndcMaxY = ny;
              }
            }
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
          if (out.hero_clipped) {
            out.geo_issues.push(
              `HERO_CLIPPED (ndcX=[${ndcMinX.toFixed(2)},${ndcMaxX.toFixed(2)}], ndcY=[${ndcMinY.toFixed(2)},${ndcMaxY.toFixed(2)}])`
            );
          }
        }
      } catch (_e) {}
    }
  }

  for (const el of document.querySelectorAll("canvas")) {
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden") continue;
    const r = el.getBoundingClientRect();
    if (r.width >= 80 && r.height >= 60) {
      out.canvas_rects.push({
        id: el.id || "canvas",
        x: Math.max(0, Math.round(r.left)),
        y: Math.max(0, Math.round(r.top)),
        w: Math.max(1, Math.min(vw, Math.round(r.right)) - Math.max(0, Math.round(r.left))),
        h: Math.max(1, Math.min(vh, Math.round(r.bottom)) - Math.max(0, Math.round(r.top))),
        area: Math.round(r.width * r.height),
      });
    }
  }
  out.canvas_rects.sort((a, b) => b.area - a.area);

  function parseRgba(str) {
    if (!str || str === "transparent") return [0, 0, 0, 0];
    const m = str.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i);
    if (!m) return [0, 0, 0, 0];
    return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
  }
  function effectiveBg(el) {
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const c = parseRgba(getComputedStyle(cur).backgroundColor);
      if (c[3] > 0.25) return [c[0], c[1], c[2]];
      cur = cur.parentElement;
    }
    return [18, 22, 30];
  }

  let hudArea = 0;
  const hudEls = [];
  for (const el of document.querySelectorAll("body > *")) {
    if (!el || el.tagName === "CANVAS" || el.tagName === "SCRIPT" || el.tagName === "STYLE") continue;
    if (el.querySelector && el.querySelector("canvas")) {
      for (const ch of el.children) {
        if (ch.tagName === "CANVAS" || ch.tagName === "SCRIPT" || ch.tagName === "STYLE") continue;
        hudEls.push(ch);
      }
      continue;
    }
    hudEls.push(el);
  }
  for (const el of hudEls) {
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity || "1") <= 0.05) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 4 || r.height < 4) continue;
    const bgA = parseRgba(cs.backgroundColor)[3];
    const isFullWrapper = (r.width * r.height) > (vw * vh * 0.45) && bgA < 0.08 && cs.pointerEvents === "none";
    if (isFullWrapper) {
      for (const ch of el.children) {
        const ccs = getComputedStyle(ch);
        if (ccs.display === "none" || ccs.visibility === "hidden" || parseFloat(ccs.opacity || "1") <= 0.05) continue;
        const cr = ch.getBoundingClientRect();
        const iw = Math.max(0, Math.min(vw, cr.right) - Math.max(0, cr.left));
        const ih = Math.max(0, Math.min(vh, cr.bottom) - Math.max(0, cr.top));
        hudArea += iw * ih;
      }
    } else {
      const iw = Math.max(0, Math.min(vw, r.right) - Math.max(0, r.left));
      const ih = Math.max(0, Math.min(vh, r.bottom) - Math.max(0, r.top));
      hudArea += iw * ih;
    }
  }
  out.hud_coverage_ratio = Number(Math.min(1.0, hudArea / (vw * vh)).toFixed(4));

  const textRects = [];
  const visibleTexts = [];
  const walker = document.createTreeWalker(document.body || document.documentElement, NodeFilter.SHOW_TEXT);
  let node;
  while ((node = walker.nextNode())) {
    const txt = (node.nodeValue || "").replace(/\s+/g, " ").trim();
    if (!txt) continue;
    const el = node.parentElement;
    if (!el) continue;
    const tag = el.tagName;
    if (tag === "SCRIPT" || tag === "STYLE" || tag === "NOSCRIPT") continue;
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity || "1") <= 0.08) continue;
    const range = document.createRange();
    range.selectNodeContents(node);
    const r = range.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;
    visibleTexts.push(txt);
    textRects.push({ left: r.left, top: r.top, right: r.right, bottom: r.bottom, el });
    if (out.contrast_samples.length < 30) {
      const fg = parseRgba(cs.color);
      const bg = effectiveBg(el);
      out.contrast_samples.push({
        fg: [fg[0], fg[1], fg[2]],
        bg,
        fs: parseFloat(cs.fontSize || "12") || 12,
        text: txt.slice(0, 24),
      });
    }
  }
  let overlaps = 0;
  for (let i = 0; i < textRects.length; i++) {
    const a = textRects[i];
    for (let j = i + 1; j < textRects.length; j++) {
      const b = textRects[j];
      if (a.el === b.el || a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const ix = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
      const iy = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
      if (ix > 4 && iy > 4) overlaps++;
    }
  }
  out.dom_overlaps = overlaps;
  out.visible_text_blob = visibleTexts.join(" | ").slice(0, 1200);
  return out;
}
"""

_SPANISH_PROMPT_3D_RE = re.compile(
    r"(?:[áéíóúñ¿¡]|\b(?:crea|dise[ñn]a|construye|escena|pagoda|flotante|gale[oó]n|"
    r"estanque|atardecer|noche|tormenta|relojero|observatorio|despiece|c[aá]usticos|"
    r"iluminaci[oó]n|interactiva?|arrecife|santuario)\b)",
    re.IGNORECASE,
)
_EN_3D_HUD_LEAK_RE = re.compile(
    r"\b(?:Day|Sunset|Night|Storm|Lantern\s+Night|Studio|Observatory|Exploded|Explode|"
    r"Time\s+Speed|Reset\s+View|Lighting|Weather|Floating\s+Pagoda|Pirate\s+Galleon|"
    r"Drag\s+to\s+orbit|Controls)\b"
)
_ES_3D_HUD_OK_RE = re.compile(
    r"\b(?:D[ií]a|Atardecer|Noche|Tormenta|Estudio|Observatorio|Despiece|Velocidad|"
    r"Reiniciar|Iluminaci[oó]n|Clima|Pagoda|Santuario|Gale[oó]n|Planetario|Orrery|"
    r"Pausar|Reanudar|Vista|Escena|C[aá]mara|Arrastra|Modos?)\b",
    re.IGNORECASE,
)


def _apca_contrast_lc_safe(fg: tuple[int, int, int], bg: tuple[int, int, int]) -> float:
    """Compute unsigned APCA Lc (0..108) via aesthetic_oracle or clean built-in fallback."""
    try:
        from inkling_lab import aesthetic_oracle as ao  # noqa: PLC0415

        fn = getattr(ao, "apca_contrast_lc", None)
        if callable(fn):
            return abs(float(fn(fg, bg)))
    except Exception:
        pass

    def _srgb_to_y(rgb: tuple[int, int, int]) -> float:
        r, g, b = (max(0.0, min(255.0, float(c))) / 255.0 for c in rgb)
        y = 0.2126729 * (r ** 2.4) + 0.7151522 * (g ** 2.4) + 0.0721750 * (b ** 2.4)
        return y + ((0.022 - y) ** 1.414) if y < 0.022 else y

    yt = _srgb_to_y(fg)
    yb = _srgb_to_y(bg)
    if abs(yb - yt) < 0.0005:
        return 0.0
    if yb > yt:
        sapc = ((yb ** 0.56) - (yt ** 0.57)) * 1.14
        return abs((sapc - 0.027) * 100.0) if sapc >= 0.1 else 0.0
    sapc = ((yb ** 0.65) - (yt ** 0.62)) * 1.14
    return abs((sapc + 0.027) * 100.0) if sapc <= -0.1 else 0.0


def _compute_image_luma_telemetry(
    hero_png_bytes: bytes,
    canvas_rects: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compute canvas_dead, canvas_rgb_std, luma_p10, luma_p50, luma_p90 on hero PNG."""
    out = {
        "canvas_dead": True,
        "canvas_rgb_std": 0.0,
        "luma_p10": 0.0,
        "luma_p50": 0.0,
        "luma_p90": 0.0,
    }
    if not hero_png_bytes:
        return out
    try:
        from PIL import Image  # noqa: PLC0415
        import numpy as np  # noqa: PLC0415

        im = Image.open(io.BytesIO(hero_png_bytes)).convert("RGB")
        arr = np.asarray(im, dtype=np.float32)
        h, w = arr.shape[0], arr.shape[1]
        crop = arr
        if canvas_rects:
            cr = canvas_rects[0]
            x0 = max(0, min(w - 2, int(cr.get("x", 0))))
            y0 = max(0, min(h - 2, int(cr.get("y", 0))))
            x1 = max(x0 + 2, min(w, x0 + int(cr.get("w", w))))
            y1 = max(y0 + 2, min(h, y0 + int(cr.get("h", h))))
            if (x1 - x0) >= 20 and (y1 - y0) >= 20:
                crop = arr[y0:y1, x0:x1]

        rgb_std = float(crop.std())
        luma = 0.2126 * crop[:, :, 0] + 0.7152 * crop[:, :, 1] + 0.0722 * crop[:, :, 2]
        p10, p50, p90 = (float(v) for v in np.percentile(luma, [10, 50, 90]))
        med = np.median(crop.reshape(-1, 3), axis=0)
        content_ratio = float((np.abs(crop - med).max(axis=2) > 12.0).mean())
        gx = np.abs(np.diff(luma, axis=1))
        gy = np.abs(np.diff(luma, axis=0))
        edge_density = float(((gx > 10.0).mean() + (gy > 10.0).mean()) * 0.5)

        canvas_dead = bool(rgb_std < 4.5 or content_ratio < 0.008 or edge_density < 0.0025)
        return {
            "canvas_dead": canvas_dead,
            "canvas_rgb_std": round(rgb_std, 2),
            "luma_p10": round(p10, 1),
            "luma_p50": round(p50, 1),
            "luma_p90": round(p90, 1),
        }
    except Exception:
        is_blank, c_std = _analyze_image_blankness(hero_png_bytes)
        out["canvas_dead"] = bool(is_blank)
        out["canvas_rgb_std"] = float(c_std)
        return out


def _stitch_4panel_1280x720(labeled_panels: list[tuple[str, bytes]]) -> bytes:
    """Stitch 4 labeled view captures into an exact 1280x720 2x2 JPEG contact sheet."""
    from PIL import Image, ImageDraw  # noqa: PLC0415

    if not labeled_panels:
        return b""
    sheet_w, sheet_h = 1280, 720
    cell_w, cell_h = 640, 360
    bar_h = 26
    img_h = cell_h - bar_h

    sheet = Image.new("RGB", (sheet_w, sheet_h), (14, 18, 26))
    draw = ImageDraw.Draw(sheet)

    for idx in range(min(4, len(labeled_panels))):
        label, raw = labeled_panels[idx]
        col = idx % 2
        row = idx // 2
        px, py = col * cell_w, row * cell_h
        draw.rectangle([px, py, px + cell_w, py + bar_h], fill=(20, 26, 38))
        draw.text((px + 10, py + 6), label[:58], fill=(242, 232, 200))
        if raw:
            try:
                im = Image.open(io.BytesIO(raw)).convert("RGB")
                im = im.resize((cell_w, img_h), Image.Resampling.LANCZOS)
                sheet.paste(im, (px, py + bar_h))
            except Exception:
                pass

    draw.line([(cell_w, 0), (cell_w, sheet_h)], fill=(68, 82, 108), width=2)
    draw.line([(0, cell_h), (sheet_w, cell_h)], fill=(68, 82, 108), width=2)
    buf = io.BytesIO()
    sheet.save(buf, format="JPEG", quality=86)
    return buf.getvalue()


def _check_spanish_hud_ok(prompt: str, visible_text_blob: str) -> bool:
    """Return True if HUD language matches a Spanish prompt (or if prompt is not Spanish)."""
    if not _SPANISH_PROMPT_3D_RE.search(prompt or ""):
        return True
    blob = visible_text_blob or ""
    en_hits = len(_EN_3D_HUD_LEAK_RE.findall(blob))
    es_hits = len(_ES_3D_HUD_OK_RE.findall(blob))
    if en_hits >= 2 and en_hits >= es_hits:
        return False
    return True


async def capture_3d_multiview_telemetry(
    html_code: str,
    prompt: str = "",
    timeout_sec: float = 18.0,
) -> dict[str, Any]:
    """Single-load Warm-Chromium 4-panel multi-view capture + full 3D forensic telemetry (~2.5-3.5s).

    Captures in ONE page load at 1440x900:
      - ``hero_png_bytes`` (full-res 1440x900 PNG)
      - ``contact_4panel_jpg_b64`` (exact 1280x720 2x2 labeled contact sheet:
        1. Hero Initial, 2. Orbit-Right / Opposite 3/4, 3. High Oblique / Close-up,
        4. Preset #2 Clicked)
      - Complete deterministic WebGL, framing, pixel luminance, DOM HUD, APCA, and
        Spanish localization telemetry.
    """
    t0 = time.perf_counter()

    def _empty_result(err: str, js_errs: list[str] | None = None, con_errs: list[str] | None = None) -> dict[str, Any]:
        return {
            "ok": False,
            "error": err,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "hero_png_bytes": b"",
            "hero_jpg_b64": "",
            "contact_4panel_jpg_b64": "",
            "js_errors": list(js_errs or []),
            "console_errors": list(con_errs or []),
            "webgl_mesh_count": 0,
            "webgl_triangle_count": 0,
            "webgl_texture_count": 0,
            "webgl_light_count": 0,
            "instanced_mesh_count": 0,
            "has_ibl": False,
            "has_shadows": False,
            "hero_clipped": None,
            "hero_fill_ratio": None,
            "ndc_bounds": None,
            "canvas_dead": True,
            "canvas_rgb_std": 0.0,
            "luma_p10": 0.0,
            "luma_p50": 0.0,
            "luma_p90": 0.0,
            "preset_visual_delta": 0.0,
            "orbit_visual_delta": 0.0,
            "preset_clicked_label": "",
            "hud_coverage_ratio": 0.0,
            "dom_overlaps": 0,
            "min_apca_lc": 0.0,
            "spanish_ok": True,
            "geo_issues": [],
            "hook_captured": False,
            "visible_text_blob": "",
        }

    if not html_code or not html_code.strip():
        return _empty_result("empty_html")

    pw_mod = _load_async_playwright()
    if pw_mod is None:
        return _empty_result("playwright_unavailable")

    doc_html = _inject_three_capture_hook(_prepare_html_document(html_code, "web_app"))
    js_errors: list[str] = []
    console_errors: list[str] = []
    resources: dict[str, Any] = {"pw": None, "browser": None, "context": None, "page": None}
    width, height = 1440, 900

    async def _run() -> dict[str, Any]:
        context, eph_browser, eph_pw, _used_warm = await _open_warm_or_ephemeral_context(
            pw_mod,
            viewport={"width": width, "height": height},
        )
        resources["pw"] = eph_pw
        resources["browser"] = eph_browser
        resources["context"] = context
        page = await context.new_page()
        resources["page"] = page

        await page.add_init_script(_WEBGL_INIT_HOOK_JS)
        page.on(
            "pageerror",
            lambda e: js_errors.append(str(e)[:_MAX_ERROR_CHARS])
            if len(js_errors) < _MAX_CAPTURED_ERRORS and not _BENIGN_CONSOLE_RE.search(str(e))
            else None,
        )
        page.on(
            "console",
            lambda m: console_errors.append(str(m.text)[:_MAX_ERROR_CHARS])
            if getattr(m, "type", "") == "error"
            and len(console_errors) < _MAX_CAPTURED_ERRORS
            and not _BENIGN_CONSOLE_RE.search(str(m.text))
            else None,
        )
        page.on("dialog", lambda d: asyncio.create_task(d.dismiss()))

        await _attach_offline_three_routes(page, doc_html, allow_external_addons=True)
        load_ms = int(min(8.5, max(2.0, timeout_sec * 0.45)) * 1000)
        try:
            await page.goto("http://apex.local/index.html", wait_until="load", timeout=load_ms)
        except Exception as goto_exc:
            if "Timeout" not in type(goto_exc).__name__ and "timeout" not in str(goto_exc).lower():
                await page.set_content(doc_html, wait_until="load", timeout=load_ms)

        await page.wait_for_timeout(1050)
        try:
            await page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
        except Exception:
            pass

        hero_png_bytes = await page.screenshot(type="png", full_page=False, timeout=4500)
        probe = await page.evaluate(_TELEMETRY_3D_DOM_JS)
        if not isinstance(probe, dict):
            probe = {}

        img_stats = await asyncio.to_thread(
            _compute_image_luma_telemetry,
            hero_png_bytes,
            list(probe.get("canvas_rects") or []),
        )
        contrast_samples = list(probe.get("contrast_samples") or [])
        apca_scores: list[float] = []
        for s in contrast_samples:
            try:
                fg = tuple(int(round(v)) for v in s["fg"][:3])
                bg = tuple(int(round(v)) for v in s["bg"][:3])
                apca_scores.append(_apca_contrast_lc_safe(fg, bg))
            except Exception:
                continue
        min_apca_lc = round(min(apca_scores), 1) if apca_scores else 75.0
        vis_blob = str(probe.get("visible_text_blob") or "")
        spanish_ok = _check_spanish_hud_ok(prompt, vis_blob)

        hook_captured = bool(probe.get("hook_captured"))
        hero_center = list(probe.get("hero_center") or [0.0, 0.0, 0.0])
        hero_radius = float(probe.get("hero_radius") or 6.0)
        if hook_captured:
            try:
                await page.evaluate(
                    """() => {
                        const c = window.__APEX_3D__;
                        if (!c || !c.camera) return;
                        window.__APEX_V6_CAM0__ = {
                            pos: c.camera.position.toArray(),
                            quat: c.camera.quaternion.toArray(),
                            target: (c.controls && c.controls.target) ? c.controls.target.toArray() : null,
                            autoRotate: c.controls ? !!c.controls.autoRotate : false,
                            damping: c.controls ? !!c.controls.enableDamping : false,
                        };
                        if (c.controls) {
                            c.controls.autoRotate = false;
                            c.controls.enableDamping = false;
                        }
                    }"""
                )
            except Exception:
                pass

        panel2_bytes = b""
        if hook_captured:
            try:
                await page.evaluate(
                    """([hc, rad]) => {
                        const c = window.__APEX_3D__;
                        const orig = window.__APEX_V6_CAM0__;
                        if (!c || !c.camera || !orig) return;
                        const tx = orig.target ? orig.target[0] : hc[0];
                        const ty = orig.target ? orig.target[1] : hc[1];
                        const tz = orig.target ? orig.target[2] : hc[2];
                        const dx = orig.pos[0] - tx, dy = orig.pos[1] - ty, dz = orig.pos[2] - tz;
                        const rXZ = Math.max(2.0, Math.hypot(dx, dz));
                        const baseAng = Math.atan2(dx, dz);
                        const ang2 = baseAng + (125 * Math.PI / 180);
                        const px = tx + Math.sin(ang2) * rXZ;
                        const pz = tz + Math.cos(ang2) * rXZ;
                        const py = ty + Math.max(rad * 0.28, dy * 0.95);
                        c.camera.position.set(px, py, pz);
                        if (c.controls && c.controls.target) {
                            c.controls.target.set(tx, ty, tz);
                            c.controls.update();
                        } else {
                            c.camera.lookAt(tx, ty, tz);
                        }
                        c.camera.updateMatrixWorld(true);
                        if (c.renderer && c.scene) c.renderer.render(c.scene, c.camera);
                    }""",
                    [hero_center, hero_radius],
                )
                await page.wait_for_timeout(130)
                panel2_bytes = await page.screenshot(type="jpeg", quality=84, timeout=3000)
            except Exception:
                panel2_bytes = b""
        if not panel2_bytes:
            try:
                await page.mouse.move(width * 0.56, height * 0.50)
                await page.mouse.down()
                await page.mouse.move(width * 0.22, height * 0.48, steps=8)
                await page.mouse.up()
                await page.wait_for_timeout(200)
                panel2_bytes = await page.screenshot(type="jpeg", quality=84, timeout=3000)
            except Exception:
                panel2_bytes = hero_png_bytes

        panel3_bytes = b""
        if hook_captured:
            try:
                await page.evaluate(
                    """([hc, rad]) => {
                        const c = window.__APEX_3D__;
                        const orig = window.__APEX_V6_CAM0__;
                        if (!c || !c.camera || !orig) return;
                        const tx = orig.target ? orig.target[0] : hc[0];
                        const ty = orig.target ? orig.target[1] : hc[1];
                        const tz = orig.target ? orig.target[2] : hc[2];
                        const dx = orig.pos[0] - tx, dy = orig.pos[1] - ty, dz = orig.pos[2] - tz;
                        const baseDist = Math.max(3.0, Math.hypot(dx, dy, dz));
                        const baseAng = Math.atan2(dx, dz);
                        const ang3 = baseAng - (42 * Math.PI / 180);
                        const dist3 = baseDist * 0.78;
                        const elev = 38 * Math.PI / 180;
                        const hProj = Math.cos(elev) * dist3;
                        c.camera.position.set(
                            tx + Math.sin(ang3) * hProj,
                            ty + Math.sin(elev) * dist3,
                            tz + Math.cos(ang3) * hProj
                        );
                        if (c.controls && c.controls.target) {
                            c.controls.target.set(tx, ty + rad * 0.05, tz);
                            c.controls.update();
                        } else {
                            c.camera.lookAt(tx, ty + rad * 0.05, tz);
                        }
                        c.camera.updateMatrixWorld(true);
                        if (c.renderer && c.scene) c.renderer.render(c.scene, c.camera);
                    }""",
                    [hero_center, hero_radius],
                )
                await page.wait_for_timeout(130)
                panel3_bytes = await page.screenshot(type="jpeg", quality=84, timeout=3000)
            except Exception:
                panel3_bytes = b""
        if not panel3_bytes:
            try:
                await page.mouse.move(width * 0.50, height * 0.58)
                await page.mouse.down()
                await page.mouse.move(width * 0.65, height * 0.26, steps=8)
                await page.mouse.up()
                await page.mouse.wheel(0, -280)
                await page.wait_for_timeout(200)
                panel3_bytes = await page.screenshot(type="jpeg", quality=84, timeout=3000)
            except Exception:
                panel3_bytes = hero_png_bytes

        if hook_captured:
            try:
                await page.evaluate(
                    """() => {
                        const c = window.__APEX_3D__;
                        const orig = window.__APEX_V6_CAM0__;
                        if (!c || !c.camera || !orig) return;
                        c.camera.position.fromArray(orig.pos);
                        c.camera.quaternion.fromArray(orig.quat);
                        if (c.controls) {
                            if (orig.target && c.controls.target) c.controls.target.fromArray(orig.target);
                            c.controls.enableDamping = orig.damping;
                            c.controls.autoRotate = orig.autoRotate;
                            c.controls.update();
                        }
                        c.camera.updateMatrixWorld(true);
                    }"""
                )
            except Exception:
                pass

        preset_label = "PRESET #2"
        panel4_bytes = b""
        try:
            clicked_info = await page.evaluate(
                """() => {
                    const sel = 'button, [role="button"], .preset-btn, .pill, [data-preset], [data-mode]';
                    const btns = Array.from(document.querySelectorAll(sel)).filter((el) => {
                        const r = el.getBoundingClientRect();
                        const cs = getComputedStyle(el);
                        return r.width > 8 && r.height > 8 && cs.display !== 'none' && cs.visibility !== 'hidden' && parseFloat(cs.opacity || '1') > 0.05;
                    });
                    const skipRe = /reset|reiniciar|centrar|pause|pausa|reanudar|play|audio|mute|help|ayuda|info/i;
                    const usable = btns.filter((el) => !skipRe.test((el.innerText || el.textContent || '').trim()));
                    const target = usable.length >= 2 ? usable[1] : (btns.length >= 2 ? btns[1] : (usable[0] || btns[0] || null));
                    if (target) {
                        const lbl = (target.innerText || target.textContent || target.getAttribute('aria-label') || 'PRESET #2').trim().slice(0, 28);
                        target.click();
                        return { clicked: true, label: lbl };
                    }
                    const c = window.__APEX_3D__;
                    if (c && typeof c.setPreset === 'function') {
                        try { c.setPreset(1); return { clicked: true, label: 'setPreset(1)' }; } catch (_e) {}
                    }
                    return { clicked: false, label: 'NONE' };
                }"""
            )
            if isinstance(clicked_info, dict) and clicked_info.get("label"):
                preset_label = str(clicked_info["label"])
            await page.wait_for_timeout(450)
            try:
                await page.evaluate("() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))")
            except Exception:
                pass
            panel4_bytes = await page.screenshot(type="jpeg", quality=84, timeout=3000)
        except Exception:
            panel4_bytes = hero_png_bytes

        orbit_delta = await asyncio.to_thread(_mean_image_diff, hero_png_bytes, panel2_bytes)
        preset_delta = await asyncio.to_thread(_mean_image_diff, hero_png_bytes, panel4_bytes)

        panels = [
            ("1. HERO INITIAL (1440x900)", hero_png_bytes),
            ("2. ORBIT OPPOSITE 3/4", panel2_bytes),
            ("3. HIGH OBLIQUE / DETAIL", panel3_bytes),
            (f"4. PRESET #2 ({preset_label.upper()})", panel4_bytes),
        ]
        sheet_bytes = await asyncio.to_thread(_stitch_4panel_1280x720, panels)

        def _encode_hero_jpg(raw_png: bytes) -> str:
            try:
                from PIL import Image  # noqa: PLC0415

                im = Image.open(io.BytesIO(raw_png)).convert("RGB")
                im.thumbnail((1280, 800), Image.Resampling.LANCZOS)
                b = io.BytesIO()
                im.save(b, format="JPEG", quality=84)
                return base64.b64encode(b.getvalue()).decode("ascii")
            except Exception:
                return base64.b64encode(raw_png).decode("ascii") if raw_png else ""

        hero_jpg_b64 = await asyncio.to_thread(_encode_hero_jpg, hero_png_bytes)

        return {
            "ok": True,
            "error": "",
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "hero_png_bytes": hero_png_bytes,
            "hero_jpg_b64": hero_jpg_b64,
            "contact_4panel_jpg_b64": base64.b64encode(sheet_bytes).decode("ascii") if sheet_bytes else hero_jpg_b64,
            "js_errors": js_errors,
            "console_errors": console_errors,
            "webgl_mesh_count": int(probe.get("webgl_mesh_count") or 0),
            "webgl_triangle_count": int(probe.get("webgl_triangle_count") or 0),
            "webgl_texture_count": int(probe.get("webgl_texture_count") or 0),
            "webgl_light_count": int(probe.get("webgl_light_count") or 0),
            "instanced_mesh_count": int(probe.get("instanced_mesh_count") or 0),
            "has_ibl": bool(probe.get("has_ibl")),
            "has_shadows": bool(probe.get("has_shadows")),
            "hero_clipped": probe.get("hero_clipped"),
            "hero_fill_ratio": probe.get("hero_fill_ratio"),
            "ndc_bounds": probe.get("ndc_bounds"),
            "canvas_dead": bool(img_stats["canvas_dead"]),
            "canvas_rgb_std": float(img_stats["canvas_rgb_std"]),
            "luma_p10": float(img_stats["luma_p10"]),
            "luma_p50": float(img_stats["luma_p50"]),
            "luma_p90": float(img_stats["luma_p90"]),
            "preset_visual_delta": round(max(0.0, float(preset_delta)), 3),
            "orbit_visual_delta": round(max(0.0, float(orbit_delta)), 3),
            "preset_clicked_label": preset_label,
            "hud_coverage_ratio": float(probe.get("hud_coverage_ratio") or 0.0),
            "dom_overlaps": int(probe.get("dom_overlaps") or 0),
            "min_apca_lc": float(min_apca_lc),
            "spanish_ok": bool(spanish_ok),
            "geo_issues": list(probe.get("geo_issues") or []),
            "hook_captured": hook_captured,
            "visible_text_blob": vis_blob[:500],
        }

    try:
        return await asyncio.wait_for(_run(), timeout=max(4.0, float(timeout_sec)))
    except Exception as exc:
        return _empty_result(f"{type(exc).__name__}: {str(exc)[:180]}", js_errors, console_errors)
    finally:
        for res_key in ("page", "context", "browser", "pw"):
            obj = resources.get(res_key)
            if obj is not None:
                try:
                    if res_key == "pw":
                        await asyncio.wait_for(obj.stop(), timeout=2.0)
                    else:
                        await asyncio.wait_for(obj.close(), timeout=2.0)
                except Exception:
                    pass
