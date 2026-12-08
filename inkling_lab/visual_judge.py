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
