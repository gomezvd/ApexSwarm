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
import re
import time
from typing import Any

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
                    if txt:
                        console_errors.append(txt)
            except Exception:
                pass

        def _on_pageerror(err: Any) -> None:
            try:
                if len(page_errors) < _MAX_CAPTURED_ERRORS:
                    txt = str(err).strip()[:_MAX_ERROR_CHARS]
                    if txt:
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
    return _THREE_RENDER_HOOK_RE.sub(
        r"((window.__APEX_3D__={renderer:\1,scene:\2,camera:\3}),\1.render(\2,\3))",
        html,
        count=3,
    )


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
        pw = await pw_mod().start()
        resources["pw"] = pw
        browser = await pw.chromium.launch(
            headless=True,
            args=(
                ["--use-gl=angle", "--use-angle=metal", "--enable-webgl", "--ignore-gpu-blocklist", "--enable-gpu-rasterization"]
                if sys.platform == "darwin"
                else ["--enable-webgl", "--ignore-gpu-blocklist"]
            ),
        )
        resources["browser"] = browser
        context = await browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=1)
        resources["context"] = context
        page = await context.new_page()
        resources["page"] = page
        page.on("pageerror", lambda e: page_errors.append(str(e)[:_MAX_ERROR_CHARS]) if len(page_errors) < _MAX_CAPTURED_ERRORS else None)
        page.on("console", lambda m: console_errors.append(str(m.text)[:_MAX_ERROR_CHARS]) if getattr(m, "type", "") == "error" and len(console_errors) < _MAX_CAPTURED_ERRORS else None)
        page.on("dialog", lambda d: asyncio.create_task(d.dismiss()))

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
