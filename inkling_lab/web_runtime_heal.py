"""Deterministic Runtime & Visual Self-Healing Guard for `web_app` / C4 (I3b).

Matches exact telemetry schemas produced by `studio_browser_lab.py` (`ReloadReport`,
`ReloadReport.to_compact_dict()`, `run_smoke_matrix()`) and `foveated_qa.py`
(`FoveatedQAResult`, `FovealCrop`, `foveated_crops_b64`).

Three-stage fast-path design:
  1. `diagnose_web_artifact(html, runtime_report=None, foveated_crops=None)`:
     Static HTML/CSS/JS + Playwright runtime + Foveated QA analyzer catching the
     exact failure modes that break `web_app` runs:
       - `uncaught_js_exception`
       - `null_dom_query_before_load`
       - `missing_canvas_resize_or_blank_canvas`
       - `mobile_horizontal_overflow`
       - `unclosed_script_or_duplicate_id`
       - `external_cdn_dead_import`
       - `visual_foveated_defect`

  2. `apply_deterministic_web_heals(html, issues=None)`:
     Zero-LLM, <5ms, 100% idempotent mechanical micro-patches (closing unclosed
     tags, deduplicating IDs, wrapping early DOM-querying `<script>` in
     `DOMContentLoaded`, injecting responsive overflow + viewport guard CSS,
     adding HiDPI non-zero `<canvas>` fallback sizing, and stripping dead/blocked
     non-Three.js external script/style tags).

  3. `build_targeted_web_repair_prompt(html, issues, foveated_crops=None)`:
     Compact surgical repair prompt builder for remaining runtime/logic/visual
     defects so `web_app` converges to 0 uncaught JS errors without 90s Stage-4
     full-rewrite timeouts.
"""

from __future__ import annotations

from dataclasses import dataclass
from html.parser import HTMLParser
import re
import time
from typing import Any, Sequence


_OVERFLOW_GUARD_ID = "apex-heal-overflow-guard"
_CANVAS_GUARD_ID = "apex-heal-canvas-guard"
_DOM_READY_MARKER = "/* apex-heal:dom-ready */"

_SCRIPT_BLOCK_RE = re.compile(r"<script\b([^>]*)>(.*?)</script>", re.I | re.S)
_SCRIPT_OPEN_RE = re.compile(r"<script\b[^>]*>", re.I)
_SCRIPT_CLOSE_RE = re.compile(r"</script\s*>", re.I)
_STYLE_OPEN_RE = re.compile(r"<style\b[^>]*>", re.I)
_STYLE_CLOSE_RE = re.compile(r"</style\s*>", re.I)
_STYLE_BLOCK_RE = re.compile(r"<style\b[^>]*>(.*?)</style>", re.I | re.S)

_DOM_QUERY_ID_RE = re.compile(
    r"""(?:document\.getElementById\s*\(\s*['"]([A-Za-z_][\w:-]*)['"]\s*\)|"""
    r"""document\.querySelector\s*\(\s*['"]#([A-Za-z_][\w:-]*)['"]\s*\))""",
)
_DOM_READY_RE = re.compile(
    r"(?:DOMContentLoaded|window\.onload\s*=|addEventListener\s*\(\s*['\"]load['\"]|apex-heal:dom-ready)",
    re.I,
)
_NULL_DOM_ERR_RE = re.compile(
    r"(?:Cannot\s+(?:read|set)\s+propert(?:y|ies)\s+of\s+null|"
    r"null\s+is\s+not\s+an\s+object|"
    r"TypeError:.*\bnull\b.*(?:addEventListener|getContext|style|innerHTML|textContent|value|appendChild))",
    re.I,
)
_FIXED_WIDE_CSS_RE = re.compile(
    r"(?:(?<!max-)width|min-width)\s*:\s*([5-9]\d{2}|[1-9]\d{3,})\s*px\b",
    re.I,
)
_EXT_SCRIPT_RE = re.compile(
    r"""<script\b[^>]*\bsrc\s*=\s*['"](https?://[^'"]+)['"][^>]*>\s*</script>""",
    re.I | re.S,
)
_EXT_STYLE_RE = re.compile(
    r"""<link\b[^>]*\bhref\s*=\s*['"](https?://[^'"]+)['"][^>]*>""",
    re.I,
)
_ES_EXT_IMPORT_RE = re.compile(
    r"""(?:import\s+[^;'"]*?\s+from\s+|import\s*\(\s*)['"](https?://[^'"]+)['"]""",
    re.I,
)
_LINE_HINT_RE = re.compile(r"(?:line\s+|:)(\d+)(?::\d+)?\b", re.I)


def _is_offline_intercepted_three_url(url: str) -> bool:
    """Return True for Three.js asset URLs that StudioBrowserLab intercepts offline."""
    low = (url or "").lower()
    return (
        low.startswith("https://")
        and (
            "three.min.js" in low
            or "three.js" in low
            or "three.module" in low
            or "three.webgpu" in low
            or "three.tsl" in low
            or "three.core" in low
            or "orbitcontrols.js" in low
            or "roomenvironment.js" in low
            or ("three" in low and ("/addons/" in low or "/examples/jsm/" in low))
            or bool(re.match(r"^https://esm\.sh/three(?:@[^/?#]+)?(?:[/?#]|$)", low))
        )
    )


_THREEJS_HTML_RE = re.compile(
    r"""(?:THREE\.|three\.module|three\.min\.js|three\.webgpu|WebGLRenderer|OrbitControls|RoomEnvironment|['"]three['"]\s*:)""",
    re.I,
)
_THREE_HTTP_TO_HTTPS_RE = re.compile(
    r"""http://((?:unpkg\.com|cdn\.jsdelivr\.net|cdnjs\.cloudflare\.com|esm\.sh)/[^'"\s<>]*three[^'"\s<>]*)""",
    re.I,
)
_THREE_LEGACY_ESM_MOD_RE = re.compile(
    r"""(https://(?:unpkg\.com|cdn\.jsdelivr\.net/npm)/three@)0\.(?:1[2-7]\d)\.\d+/build/three\.module(?:\.min)?\.js""",
    re.I,
)
_THREE_LEGACY_CDNJS_ESM_RE = re.compile(
    r"""https://cdnjs\.cloudflare\.com/ajax/libs/three\.js/(?:r?0?\.)?(?:1[2-7]\d)(?:\.\d+)?/three\.module(?:\.min)?\.js""",
    re.I,
)
_THREE_LEGACY_JSM_RE = re.compile(
    r"""(https://(?:unpkg\.com|cdn\.jsdelivr\.net/npm)/three@)0\.(?:1[2-7]\d)\.\d+(/examples/jsm/)""",
    re.I,
)
_THREE_IMPORTMAP_BLOCK_RE = re.compile(
    r"""(<script\b[^>]*\btype\s*=\s*['"]importmap['"][^>]*>)(.*?)(</script>)""",
    re.I | re.S,
)
_THREE_ES_IMPORT_URL_RE = re.compile(
    r"""((?:import|export)\s+[^;\n]*?\bfrom\s*['"])([^'"]+)(['"])""",
    re.I,
)
_THREE_BROKEN_ESM_EXAMPLES_JS_RE = re.compile(
    r"""(https://(?:unpkg\.com|cdn\.jsdelivr\.net/npm)/three@)0\.(?:1[2-8]\d)\.\d+/examples/js/(controls/OrbitControls\.js|environments/RoomEnvironment\.js|(?=["']|$))""",
    re.I,
)


def _apply_threejs_deterministic_heals(html: str) -> tuple[str, list[str]]:
    """Zero-risk, <2ms, idempotent URL heals for Three.js ESM/WebGL HTML artifacts.

    Preserves working classic r160 ``three.min.js`` and untouched 3D logic; only upgrades
    unambiguous insecure ``http://`` Three.js CDN URLs and legacy/broken Three.js ESM URLs
    (``three@0.12x-0.17x`` ``three.module(.min).js`` / ``examples/jsm/`` and broken ESM
    ``examples/js/`` paths inside ``importmap`` or ES ``import`` statements) to offline-verified r187.
    """
    if not _THREEJS_HTML_RE.search(html):
        return html, []

    cur = html
    patches: list[str] = []

    # 1. Upgrade insecure http:// on known Three.js CDNs to https:// so offline routing matches
    cur_https, n_https = _THREE_HTTP_TO_HTTPS_RE.subn(r"https://\1", cur)
    if n_https > 0:
        cur = cur_https
        patches.append(f"upgrade_threejs_https:{n_https}")

    # 2. Upgrade legacy r12x-r17x Three.js ESM core & examples/jsm URLs to r187 offline-verified paths
    n_esm = 0
    cur, n1 = _THREE_LEGACY_ESM_MOD_RE.subn(r"\g<1>0.187.0/build/three.module.min.js", cur)
    n_esm += n1
    cur, n2 = _THREE_LEGACY_CDNJS_ESM_RE.subn("https://unpkg.com/three@0.187.0/build/three.module.min.js", cur)
    n_esm += n2
    cur, n3 = _THREE_LEGACY_JSM_RE.subn(r"\g<1>0.187.0\2", cur)
    n_esm += n3

    # 3. Fix broken examples/js/ (removed in Three.js r160+) ONLY inside importmap or ES import statements
    n_jsm_fix = 0

    def _fix_importmap(m: re.Match[str]) -> str:
        nonlocal n_jsm_fix
        body = m.group(2)
        fixed, cnt = _THREE_BROKEN_ESM_EXAMPLES_JS_RE.subn(r"\g<1>0.187.0/examples/jsm/\2", body)
        n_jsm_fix += cnt
        return f"{m.group(1)}{fixed}{m.group(3)}"

    def _fix_es_import(m: re.Match[str]) -> str:
        nonlocal n_jsm_fix
        url = m.group(2)
        fixed, cnt = _THREE_BROKEN_ESM_EXAMPLES_JS_RE.subn(r"\g<1>0.187.0/examples/jsm/\2", url)
        n_jsm_fix += cnt
        return f"{m.group(1)}{fixed}{m.group(3)}"

    cur = _THREE_IMPORTMAP_BLOCK_RE.sub(_fix_importmap, cur)
    cur = _THREE_ES_IMPORT_URL_RE.sub(_fix_es_import, cur)

    if n_esm > 0:
        patches.append(f"upgrade_threejs_esm_r187:{n_esm}")
    if n_jsm_fix > 0:
        patches.append(f"fix_threejs_esm_examples_jsm:{n_jsm_fix}")

    return cur, patches


def _is_google_fonts_css(url: str) -> bool:
    low = (url or "").lower()
    return low.startswith("https://fonts.googleapis.com/") or low.startswith("https://fonts.gstatic.com/")


# ---------------------------------------------------------------------------
# Lightweight HTML / JS Static Scanners
# ---------------------------------------------------------------------------


class _HTMLStructureScanner(HTMLParser):
    """Fast stdlib HTML scanner capturing element IDs, offsets, canvases, viewport, and head range."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.id_occurrences: dict[str, list[int]] = {}
        self.canvas_tags: list[dict[str, Any]] = []
        self.has_viewport_meta: bool = False
        self.in_head: bool = False
        self.head_end_line: int | None = None
        self._in_raw_tag: str = ""

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        line, _ = self.getpos()
        if t in ("script", "style"):
            self._in_raw_tag = t
            return
        if self._in_raw_tag:
            return
        if t == "head":
            self.in_head = True
        attr_map = {str(k).lower(): ("" if v is None else str(v)) for k, v in attrs}
        if t == "meta" and attr_map.get("name", "").strip().lower() == "viewport":
            self.has_viewport_meta = True
        el_id = attr_map.get("id", "").strip()
        if el_id:
            self.id_occurrences.setdefault(el_id, []).append(line)
        if t == "canvas":
            self.canvas_tags.append(
                {
                    "id": el_id,
                    "width": attr_map.get("width", "").strip(),
                    "height": attr_map.get("height", "").strip(),
                    "style": attr_map.get("style", "").strip(),
                    "line": line,
                }
            )

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == self._in_raw_tag:
            self._in_raw_tag = ""
        if t == "head":
            self.in_head = False
            self.head_end_line, _ = self.getpos()


def _check_js_delimiter_balance(js_code: str) -> tuple[bool, str]:
    """Check `{}` and `()` balance while cleanly skipping strings, template literals, and comments."""
    stack: list[str] = []
    pairs = {"{": "}", "(": ")"}
    closing = set(pairs.values())
    i = 0
    n = len(js_code)
    in_str: str | None = None
    in_line_comment = False
    in_block_comment = False

    while i < n:
        ch = js_code[i]
        nxt = js_code[i + 1] if i + 1 < n else ""

        if in_line_comment:
            if ch == "\n":
                in_line_comment = False
            i += 1
            continue
        if in_block_comment:
            if ch == "*" and nxt == "/":
                in_block_comment = False
                i += 2
                continue
            i += 1
            continue
        if in_str is not None:
            if ch == "\\":
                i += 2
                continue
            if ch == in_str:
                in_str = None
            i += 1
            continue

        if ch == "/" and nxt == "/":
            in_line_comment = True
            i += 2
            continue
        if ch == "/" and nxt == "*":
            in_block_comment = True
            i += 2
            continue
        if ch in ("'", '"', "`"):
            in_str = ch
            i += 1
            continue
        # Basic regex literal skip when preceded by typical expression-start tokens
        if ch == "/" and nxt not in ("/", "*", " ", "\n", "\r", "\t"):
            prev = js_code[:i].rstrip()
            if not prev or prev[-1] in "=(:,[!&|?{};\n":
                j = i + 1
                in_cls = False
                closed_re = False
                while j < n and js_code[j] != "\n":
                    rc = js_code[j]
                    if rc == "\\":
                        j += 2
                        continue
                    if rc == "[":
                        in_cls = True
                    elif rc == "]":
                        in_cls = False
                    elif rc == "/" and not in_cls:
                        closed_re = True
                        i = j + 1
                        break
                    j += 1
                if closed_re:
                    continue

        if ch in pairs:
            stack.append(pairs[ch])
        elif ch in closing:
            if not stack or stack[-1] != ch:
                return False, f"Unmatched closing `{ch}` in inline script"
            stack.pop()
        i += 1

    if stack:
        return False, f"Unclosed delimiter(s) in inline script (expected {''.join(reversed(stack[:4]))})"
    return True, ""


# ---------------------------------------------------------------------------
# Report Data Structures
# ---------------------------------------------------------------------------


@dataclass
class WebIssue:
    """A single diagnosed static, runtime, or foveated visual defect."""

    issue_id: str
    category: str
    severity: str  # P0_CRASH | P1_RUNTIME | P2_LAYOUT | P3_STATIC
    source: str  # static | runtime | foveated
    message: str
    auto_healable: bool
    evidence: str = ""
    line_hint: int | None = None
    suggested_fix: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "issue_id": self.issue_id,
            "category": self.category,
            "severity": self.severity,
            "source": self.source,
            "message": self.message[:260],
            "auto_healable": self.auto_healable,
            "evidence": self.evidence[:260],
            "line_hint": self.line_hint,
            "suggested_fix": self.suggested_fix[:220],
        }


@dataclass
class WebDiagnosticReport:
    """Aggregated diagnosis of an HTML/JS `web_app` artifact."""

    ok: bool
    issues: list[WebIssue]
    counts_by_category: dict[str, int]
    auto_healable_count: int
    requires_llm_repair: bool
    elapsed_ms: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "issue_count": len(self.issues),
            "counts_by_category": dict(self.counts_by_category),
            "auto_healable_count": self.auto_healable_count,
            "requires_llm_repair": self.requires_llm_repair,
            "elapsed_ms": self.elapsed_ms,
            "issues": [i.to_dict() for i in self.issues],
        }


@dataclass
class WebHealResult:
    """Result of deterministic zero-LLM micro-patching on a web artifact."""

    html: str
    modified: bool
    applied_patches: list[str]
    healed_categories: list[str]
    remaining_issues: list[WebIssue]
    requires_llm_repair: bool
    elapsed_ms: float

    @property
    def changed(self) -> bool:
        """Backward-compatible alias for ``modified`` so callers checking `.changed` never raise AttributeError."""
        return self.modified

    def to_dict(self) -> dict[str, Any]:
        return {
            "modified": self.modified,
            "changed": self.modified,
            "applied_patches": list(self.applied_patches),
            "healed_categories": list(self.healed_categories),
            "remaining_issue_count": len(self.remaining_issues),
            "requires_llm_repair": self.requires_llm_repair,
            "elapsed_ms": self.elapsed_ms,
            "remaining_issues": [i.to_dict() for i in self.remaining_issues],
        }


@dataclass
class WebRepairPrompt:
    """Compact targeted repair prompt payload for fast single-turn LLM recovery."""

    system: str
    user: str
    messages: list[dict[str, Any]]
    issue_count: int
    p0_count: int
    foveated_crop_count: int
    foveated_legend: str
    recommended_max_tokens: int
    estimated_prompt_tokens: int

    def to_chat_payload(
        self,
        model: str,
        *,
        temperature: float = 0.1,
        max_tokens: int | None = None,
        enable_thinking: bool = False,
    ) -> dict[str, Any]:
        pl: dict[str, Any] = {
            "model": model,
            "messages": list(self.messages),
            "max_tokens": int(max_tokens or self.recommended_max_tokens),
            "temperature": float(temperature),
        }
        if not enable_thinking:
            pl["chat_template_kwargs"] = {"enable_thinking": False}
        return pl

    def to_dict(self) -> dict[str, Any]:
        return {
            "system": self.system,
            "user": self.user,
            "messages": self.messages,
            "issue_count": self.issue_count,
            "p0_count": self.p0_count,
            "foveated_crop_count": self.foveated_crop_count,
            "foveated_legend": self.foveated_legend,
            "recommended_max_tokens": self.recommended_max_tokens,
            "estimated_prompt_tokens": self.estimated_prompt_tokens,
        }


# ---------------------------------------------------------------------------
# Runtime & Foveated Report Normalizers
# ---------------------------------------------------------------------------


def _normalize_runtime_report(runtime_report: Any) -> dict[str, Any]:
    """Accept ReloadReport dataclass, ReloadReport.to_compact_dict(), or run_smoke_matrix() dict."""
    if runtime_report is None:
        return {}
    if hasattr(runtime_report, "to_compact_dict") and callable(runtime_report.to_compact_dict):
        return {"reload": runtime_report.to_compact_dict()}
    if not isinstance(runtime_report, dict):
        return {}
    # Distinguish smoke_matrix dict vs compact reload dict
    if "reload" in runtime_report or "defects" in runtime_report or "mobile_layout" in runtime_report:
        return dict(runtime_report)
    return {"reload": dict(runtime_report)}


def _normalize_foveated_crops(foveated_crops: Any, runtime_dict: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract compact crop metadata from FoveatedQAResult, list[FovealCrop], list[dict], or smoke report."""
    raw_items: list[Any] = []
    if foveated_crops is not None:
        if hasattr(foveated_crops, "crops"):
            raw_items.extend(list(getattr(foveated_crops, "crops") or []))
        elif isinstance(foveated_crops, dict):
            if "crops" in foveated_crops:
                raw_items.extend(list(foveated_crops.get("crops") or []))
            elif "defect_type" in foveated_crops:
                raw_items.append(foveated_crops)
        elif isinstance(foveated_crops, (list, tuple)):
            raw_items.extend(list(foveated_crops))
    elif runtime_dict:
        if isinstance(runtime_dict.get("foveated_crops_b64"), list):
            raw_items.extend(runtime_dict["foveated_crops_b64"])
        elif isinstance(runtime_dict.get("foveated_qa"), dict):
            raw_items.extend(list(runtime_dict["foveated_qa"].get("crops") or []))

    out: list[dict[str, Any]] = []
    for idx, item in enumerate(raw_items):
        if hasattr(item, "to_meta_dict") and callable(item.to_meta_dict):
            d = item.to_meta_dict()
        elif isinstance(item, dict):
            d = dict(item)
        else:
            continue
        out.append(
            {
                "crop_id": str(d.get("crop_id") or f"crop_{idx + 1}"),
                "view_label": str(d.get("view_label") or f"View {int(d.get('view_index', 0)) + 1}"),
                "defect_type": str(d.get("defect_type") or "visual_anomaly"),
                "score": float(d.get("score") or 0.0),
                "bbox_norm": list(d.get("bbox_norm") or [0.0, 0.0, 1.0, 1.0]),
                "source": str(d.get("source") or "pixel"),
                "reason": str(d.get("reason") or ""),
            }
        )
    return out


def _extract_line_hint(text: str) -> int | None:
    m = _LINE_HINT_RE.search(text or "")
    if not m:
        return None
    try:
        val = int(m.group(1))
        return val if val > 0 else None
    except ValueError:
        return None


# ---------------------------------------------------------------------------
# 1. Static + Runtime + Foveated Diagnostic Analyzer
# ---------------------------------------------------------------------------


def diagnose_web_artifact(
    html: str,
    runtime_report: Any = None,
    *,
    foveated_crops: Any = None,
) -> WebDiagnosticReport:
    """Analyze HTML/CSS/JS statically and fuse Playwright `ReloadReport`/`smoke_matrix` & Foveated QA findings."""
    t0 = time.perf_counter()
    src = str(html or "")
    issues: list[WebIssue] = []
    seq = 0

    def _add(
        category: str,
        severity: str,
        source: str,
        message: str,
        *,
        auto_healable: bool,
        evidence: str = "",
        line_hint: int | None = None,
        suggested_fix: str = "",
    ) -> None:
        nonlocal seq
        seq += 1
        issues.append(
            WebIssue(
                issue_id=f"web_{seq:03d}_{category}",
                category=category,
                severity=severity,
                source=source,
                message=message,
                auto_healable=auto_healable,
                evidence=evidence,
                line_hint=line_hint,
                suggested_fix=suggested_fix,
            )
        )

    # --- A. Static HTML/CSS/JS Checks ---
    stripped = src.lstrip()
    if stripped.startswith("```") or src.rstrip().endswith("```"):
        _add(
            "uncaught_js_exception",
            "P0_CRASH",
            "static",
            "Markdown code fence leaked into HTML artifact.",
            auto_healable=True,
            evidence=stripped[:80],
            line_hint=1,
            suggested_fix="Strip outer markdown ```html / ``` fences.",
        )

    script_opens = len(_SCRIPT_OPEN_RE.findall(src))
    script_closes = len(_SCRIPT_CLOSE_RE.findall(src))
    if script_opens != script_closes:
        _add(
            "unclosed_script_or_duplicate_id",
            "P0_CRASH",
            "static",
            f"Mismatched <script> tags ({script_opens} open vs {script_closes} close).",
            auto_healable=(script_opens > script_closes),
            evidence=f"open={script_opens}, close={script_closes}",
            suggested_fix="Close unclosed <script> tag cleanly before </body>.",
        )

    style_opens = len(_STYLE_OPEN_RE.findall(src))
    style_closes = len(_STYLE_CLOSE_RE.findall(src))
    if style_opens != style_closes:
        _add(
            "unclosed_script_or_duplicate_id",
            "P1_RUNTIME",
            "static",
            f"Mismatched <style> tags ({style_opens} open vs {style_closes} close).",
            auto_healable=(style_opens > style_closes),
            evidence=f"style_open={style_opens}, style_close={style_closes}",
            suggested_fix="Close unclosed <style> tag cleanly before </head>.",
        )

    scanner = _HTMLStructureScanner()
    try:
        scanner.feed(src)
    except Exception:
        pass

    # Duplicate HTML element IDs
    for el_id, lines in scanner.id_occurrences.items():
        if len(lines) > 1:
            _add(
                "unclosed_script_or_duplicate_id",
                "P1_RUNTIME",
                "static",
                f"Duplicate element id='{el_id}' found {len(lines)} times (lines {lines[:5]}).",
                auto_healable=True,
                evidence=f"id={el_id} lines={lines[:5]}",
                line_hint=lines[1],
                suggested_fix="Rename duplicate element IDs so getElementById binds deterministically.",
            )

    # Inline script analysis: delimiter balance + pre-DOM query hazard
    all_inline_js: list[str] = []
    for m in _SCRIPT_BLOCK_RE.finditer(src):
        attrs = m.group(1) or ""
        body = m.group(2) or ""
        if re.search(r"\bsrc\s*=", attrs, re.I):
            continue
        if re.search(r"""\btype\s*=\s*['"]application/(?:ld\+)?json['"]""", attrs, re.I):
            continue
        all_inline_js.append(body)
        script_start_line = src.count("\n", 0, m.start()) + 1

        balanced, bal_err = _check_js_delimiter_balance(body)
        if not balanced:
            _add(
                "uncaught_js_exception",
                "P0_CRASH",
                "static",
                f"Inline <script> syntax hazard: {bal_err}.",
                auto_healable=False,
                evidence=body[:160],
                line_hint=script_start_line,
                suggested_fix="Fix unbalanced braces/parentheses in the inline script.",
            )

        is_deferred = bool(
            re.search(r"\bdefer\b", attrs, re.I)
            or re.search(r"""\btype\s*=\s*['"]module['"]""", attrs, re.I)
        )
        if not is_deferred and not _DOM_READY_RE.search(body):
            queried_ids = [g1 or g2 for g1, g2 in _DOM_QUERY_ID_RE.findall(body)]
            in_head = scanner.head_end_line is not None and script_start_line < scanner.head_end_line
            late_ids = [
                qid
                for qid in queried_ids
                if qid in scanner.id_occurrences and min(scanner.id_occurrences[qid]) > script_start_line
            ]
            if late_ids or (in_head and queried_ids):
                sample_ids = ", ".join(dict.fromkeys(late_ids or queried_ids))[:120]
                _add(
                    "null_dom_query_before_load",
                    "P0_CRASH",
                    "static",
                    f"Inline <script> at line {script_start_line} queries DOM element(s) [{sample_ids}] before DOM load without DOMContentLoaded/defer.",
                    auto_healable=True,
                    evidence=f"script_line={script_start_line}, ids=[{sample_ids}]",
                    line_hint=script_start_line,
                    suggested_fix="Wrap inline script in a DOMContentLoaded ready guard.",
                )

    joined_js = "\n".join(all_inline_js)

    # Static canvas sizing/blankness audit
    if scanner.canvas_tags and _CANVAS_GUARD_ID not in src:
        has_js_canvas_resize = bool(
            re.search(
                r"(?:\.width\s*=|\.height\s*=|setSize\s*\(|ResizeObserver|addEventListener\s*\(\s*['\"]resize['\"])",
                joined_js,
                re.I,
            )
        )
        has_js_canvas_draw = bool(
            re.search(
                r"(?:getContext\s*\(|WebGLRenderer|new\s+Chart\s*\(|fillRect|stroke\s*\(|drawImage|clearRect|THREE\.)",
                joined_js,
                re.I,
            )
        )
        for cinfo in scanner.canvas_tags:
            w_val = cinfo["width"]
            h_val = cinfo["height"]
            zero_attr = w_val in ("0", "0px") or h_val in ("0", "0px")
            missing_dims = (not w_val or not h_val) and not has_js_canvas_resize
            if zero_attr or missing_dims:
                _add(
                    "missing_canvas_resize_or_blank_canvas",
                    "P1_RUNTIME",
                    "static",
                    f"<canvas id='{cinfo['id'] or 'unnamed'}'> lacks non-zero dimensions or resize handler (line {cinfo['line']}).",
                    auto_healable=True,
                    evidence=f"width={w_val!r} height={h_val!r}",
                    line_hint=cinfo["line"],
                    suggested_fix="Inject HiDPI/non-zero fallback sizing & resize observer for <canvas>.",
                )
            elif not has_js_canvas_draw:
                _add(
                    "missing_canvas_resize_or_blank_canvas",
                    "P1_RUNTIME",
                    "static",
                    f"<canvas id='{cinfo['id'] or 'unnamed'}'> has no detected 2D/WebGL rendering calls in inline JS.",
                    auto_healable=False,
                    evidence=f"canvas_line={cinfo['line']}",
                    line_hint=cinfo["line"],
                    suggested_fix="Initialize canvas context and render frame inside requestAnimationFrame or render().",
                )

    # Static mobile overflow / viewport checks
    is_full_doc = "<html" in src.lower() or "<body" in src.lower() or "<!doctype" in src.lower()
    if is_full_doc and not scanner.has_viewport_meta and _OVERFLOW_GUARD_ID not in src:
        _add(
            "mobile_horizontal_overflow",
            "P2_LAYOUT",
            "static",
            "Missing <meta name='viewport' content='width=device-width, initial-scale=1.0'> for responsive mobile layout.",
            auto_healable=True,
            suggested_fix="Add viewport meta tag and responsive box-sizing/overflow-x guard.",
        )

    if _OVERFLOW_GUARD_ID not in src:
        style_text = "\n".join(_STYLE_BLOCK_RE.findall(src))
        # Strip @media blocks before checking unguarded fixed wide pixel widths
        non_media_css = re.sub(r"@media[^{]+\{(?:[^{}]|\{[^{}]*\})*\}", "", style_text, flags=re.S | re.I)
        wide_hits = _FIXED_WIDE_CSS_RE.findall(non_media_css)
        if wide_hits and "overflow-x" not in style_text.lower() and "max-width: 100%" not in style_text.lower():
            _add(
                "mobile_horizontal_overflow",
                "P2_LAYOUT",
                "static",
                f"Unguarded fixed CSS width ({wide_hits[0]}px) risks horizontal overflow on 390px mobile viewports.",
                auto_healable=True,
                evidence=f"fixed_px_widths={wide_hits[:4]}",
                suggested_fix="Apply box-sizing: border-box, max-width: 100%, and overflow-x: hidden guard.",
            )

    # Static external CDN / dead import checks
    for m in _EXT_SCRIPT_RE.finditer(src):
        url = m.group(1)
        if _is_offline_intercepted_three_url(url):
            continue
        is_insecure = url.lower().startswith("http://")
        _add(
            "external_cdn_dead_import",
            "P1_RUNTIME" if is_insecure else "P2_LAYOUT",
            "static",
            f"External <script src='{url[:120]}'> may fail offline or under strict CSP.",
            auto_healable=is_insecure,
            evidence=url[:180],
            line_hint=src.count("\n", 0, m.start()) + 1,
            suggested_fix="Inline self-contained logic or remove dead external CDN script.",
        )
    for m in _EXT_STYLE_RE.finditer(src):
        url = m.group(1)
        if _is_google_fonts_css(url):
            continue
        is_insecure = url.lower().startswith("http://")
        _add(
            "external_cdn_dead_import",
            "P1_RUNTIME" if is_insecure else "P2_LAYOUT",
            "static",
            f"External stylesheet <link href='{url[:120]}'> may fail offline or under strict CSP.",
            auto_healable=is_insecure,
            evidence=url[:180],
            line_hint=src.count("\n", 0, m.start()) + 1,
            suggested_fix="Inline required CSS rules instead of depending on external CDN stylesheets.",
        )
    for m in _ES_EXT_IMPORT_RE.finditer(joined_js):
        url = m.group(1)
        if _is_offline_intercepted_three_url(url):
            continue
        _add(
            "external_cdn_dead_import",
            "P1_RUNTIME",
            "static",
            f"External ES module import '{url[:120]}' risks network/CORS/CSP failure.",
            auto_healable=False,
            evidence=url[:180],
            suggested_fix="Replace remote ES import with inline self-contained JS implementation.",
        )

    # --- B. Playwright Runtime Report Analysis (ReloadReport / smoke_matrix) ---
    rt = _normalize_runtime_report(runtime_report)
    reload_d = rt.get("reload") if isinstance(rt.get("reload"), dict) else {}
    layout_d = reload_d.get("layout") if isinstance(reload_d.get("layout"), dict) else (
        reload_d.get("layout_summary") if isinstance(reload_d.get("layout_summary"), dict) else {}
    )
    mobile_d = rt.get("mobile_layout") if isinstance(rt.get("mobile_layout"), dict) else {}
    interaction_d = rt.get("interaction") if isinstance(rt.get("interaction"), dict) else {}

    all_js_errs: list[str] = []
    for key in ("page_errors", "console_errors", "slot_errors"):
        for item in (reload_d.get(key) or []):
            s = str(item or "").strip()
            if s:
                all_js_errs.append(s)
    if reload_d.get("error"):
        all_js_errs.append(str(reload_d["error"]))
    for step_val in interaction_d.values():
        if isinstance(step_val, dict):
            for key in ("new_page_errors", "new_console_errors"):
                for item in (step_val.get(key) or []):
                    s = str(item or "").strip()
                    if s:
                        all_js_errs.append(s)

    seen_errs: set[str] = set()
    for err in all_js_errs:
        norm = err[:160]
        if norm in seen_errs:
            continue
        seen_errs.add(norm)
        is_null_dom = bool(_NULL_DOM_ERR_RE.search(err))
        cat = "null_dom_query_before_load" if is_null_dom else "uncaught_js_exception"
        _add(
            cat,
            "P0_CRASH",
            "runtime",
            f"Runtime JS error: {err[:220]}",
            auto_healable=is_null_dom and (_DOM_READY_MARKER not in src),
            evidence=err[:240],
            line_hint=_extract_line_hint(err),
            suggested_fix=(
                "Guard DOM queries with DOMContentLoaded and null checks before calling methods."
                if is_null_dom
                else "Fix the runtime exception cleanly and add defensive guards."
            ),
        )

    for net_err in (reload_d.get("network_failures") or []):
        s = str(net_err or "").strip()
        if s:
            _add(
                "external_cdn_dead_import",
                "P1_RUNTIME",
                "runtime",
                f"Network/asset load failure: {s[:220]}",
                auto_healable=bool(re.search(r"https?://", s)),
                evidence=s[:240],
                suggested_fix="Remove dead external asset reference or replace with inline data/CSS/JS.",
            )

    for csp_err in (reload_d.get("csp_violations") or []):
        s = str(csp_err or "").strip()
        if s:
            _add(
                "external_cdn_dead_import",
                "P1_RUNTIME",
                "runtime",
                f"Strict CSP violation: {s[:220]}",
                auto_healable=bool(re.search(r"https?://", s)),
                evidence=s[:240],
                suggested_fix="Remove CSP-blocked external request and keep all logic/assets self-contained.",
            )

    if reload_d.get("page_blank") or (reload_d.get("canvas_present") and reload_d.get("canvas_blank")) or layout_d.get("canvas_issues"):
        canvas_ev = "; ".join(str(x) for x in (layout_d.get("canvas_issues") or [])[:3])
        if not canvas_ev:
            canvas_ev = f"page_blank={reload_d.get('page_blank')} canvas_blank={reload_d.get('canvas_blank')} canvas_std={reload_d.get('canvas_color_std')}"
        _add(
            "missing_canvas_resize_or_blank_canvas",
            "P0_CRASH",
            "runtime",
            f"Blank render or collapsed <canvas> detected in Playwright ({canvas_ev}).",
            auto_healable=bool(layout_d.get("canvas_issues")) and (_CANVAS_GUARD_ID not in src),
            evidence=canvas_ev,
            suggested_fix="Ensure non-zero canvas sizing on load/resize and render visible initial state immediately.",
        )

    mob_ov = int(mobile_d.get("horizontal_overflow_px") or 0)
    desk_ov = int(layout_d.get("horizontal_overflow_px") or 0)
    if mob_ov > 12 or desk_ov > 12:
        _add(
            "mobile_horizontal_overflow",
            "P2_LAYOUT",
            "runtime",
            f"Horizontal overflow detected (mobile={mob_ov}px, desktop={desk_ov}px).",
            auto_healable=(_OVERFLOW_GUARD_ID not in src),
            evidence=f"mobile_overflow_px={mob_ov}, desktop_overflow_px={desk_ov}",
            suggested_fix="Add box-sizing: border-box, max-width: 100%, and overflow-x: hidden responsive rules.",
        )

    # Also inspect smoke_matrix structured `defects` list for anything not already captured
    for defect in (rt.get("defects") or []):
        if not isinstance(defect, dict):
            continue
        dcat = str(defect.get("category") or "").lower()
        ddesc = str(defect.get("description") or "").strip()
        if dcat == "frozen_canvas":
            _add(
                "missing_canvas_resize_or_blank_canvas",
                "P1_RUNTIME",
                "runtime",
                ddesc or "Canvas stayed static across inputs and animation frames.",
                auto_healable=False,
                evidence=ddesc[:200],
                suggested_fix="Verify requestAnimationFrame loop and input event handlers mutate visible state.",
            )
        elif dcat == "broken_images":
            _add(
                "external_cdn_dead_import",
                "P1_RUNTIME",
                "runtime",
                ddesc or "Broken image elements detected.",
                auto_healable=False,
                evidence=ddesc[:200],
                suggested_fix="Replace broken external image URLs with inline SVG or valid data URIs.",
            )
        elif dcat == "overlapping_controls":
            _add(
                "mobile_horizontal_overflow",
                "P2_LAYOUT",
                "runtime",
                ddesc or "Overlapping interactive controls detected.",
                auto_healable=False,
                evidence=ddesc[:200],
                suggested_fix="Separate overlapping buttons/controls using flex/grid gap spacing.",
            )

    # --- C. Foveated Visual QA Crops ---
    norm_crops = _normalize_foveated_crops(foveated_crops, rt)
    for crop in norm_crops:
        if crop["score"] < 0.48:
            continue
        bbox = crop["bbox_norm"]
        bbox_str = "[" + ",".join(f"{float(v):.2f}" for v in bbox[:4]) + "]"
        _add(
            "visual_foveated_defect",
            "P1_RUNTIME" if crop["score"] >= 0.72 else "P2_LAYOUT",
            "foveated",
            f"[{crop['crop_id']}] {crop['view_label']} {crop['defect_type']} at {bbox_str}: {crop['reason']}",
            auto_healable=False,
            evidence=f"score={crop['score']:.2f} source={crop['source']} bbox={bbox_str}",
            suggested_fix=f"Fix localized visual defect `{crop['defect_type']}` in region {bbox_str}.",
        )

    counts: dict[str, int] = {}
    for iss in issues:
        counts[iss.category] = counts.get(iss.category, 0) + 1

    p0_p1 = [i for i in issues if i.severity in ("P0_CRASH", "P1_RUNTIME")]
    auto_cnt = sum(1 for i in issues if i.auto_healable)
    needs_llm = any((not i.auto_healable) and i.severity in ("P0_CRASH", "P1_RUNTIME") for i in issues)

    return WebDiagnosticReport(
        ok=(len(p0_p1) == 0),
        issues=issues,
        counts_by_category=counts,
        auto_healable_count=auto_cnt,
        requires_llm_repair=needs_llm,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


# ---------------------------------------------------------------------------
# 2. Deterministic Zero-LLM Mechanical Micro-Patches (Idempotent)
# ---------------------------------------------------------------------------


def _inject_in_head(html: str, snippet: str) -> str:
    m = re.search(r"</head\s*>", html, re.I)
    if m:
        return html[: m.start()] + snippet + "\n" + html[m.start() :]
    m2 = re.search(r"<head\b[^>]*>", html, re.I)
    if m2:
        return html[: m2.end()] + "\n" + snippet + html[m2.end() :]
    m3 = re.search(r"<body\b[^>]*>", html, re.I)
    if m3:
        return html[: m3.start()] + snippet + "\n" + html[m3.start() :]
    return snippet + "\n" + html


def _inject_before_body_end(html: str, snippet: str) -> str:
    m = re.search(r"</body\s*>", html, re.I)
    if m:
        return html[: m.start()] + "\n" + snippet + "\n" + html[m.start() :]
    m2 = re.search(r"</html\s*>", html, re.I)
    if m2:
        return html[: m2.start()] + "\n" + snippet + "\n" + html[m2.start() :]
    return html + "\n" + snippet


def _deduplicate_html_ids(html: str) -> tuple[str, list[str]]:
    """Rename duplicate element `id="..."` attributes OUTSIDE <script>, <style>, and comments."""
    # Split preserving script/style/comment verbatim chunks
    splitter = re.compile(
        r"(<script\b[^>]*>.*?</script>|<style\b[^>]*>.*?</style>|<!--.*?-->)",
        re.I | re.S,
    )
    parts = splitter.split(html)
    seen: dict[str, int] = {}
    renamed: list[str] = []
    id_attr_re = re.compile(r"""(\bid\s*=\s*)(['"])([^'"]+)\2""", re.I)

    def _repl(match: re.Match[str]) -> str:
        prefix, quote, val = match.group(1), match.group(2), match.group(3)
        cnt = seen.get(val, 0) + 1
        seen[val] = cnt
        if cnt == 1:
            return match.group(0)
        new_id = f"{val}__dup{cnt}"
        renamed.append(f"{val}->{new_id}")
        return f"{prefix}{quote}{new_id}{quote}"

    out_parts: list[str] = []
    for idx, chunk in enumerate(parts):
        if idx % 2 == 1:
            out_parts.append(chunk)
        else:
            out_parts.append(id_attr_re.sub(_repl, chunk))
    return "".join(out_parts), renamed


def _wrap_early_dom_scripts(html: str) -> tuple[str, int]:
    """Wrap classic inline scripts that query DOM IDs before DOM load in an idempotent DOMContentLoaded guard."""
    scanner = _HTMLStructureScanner()
    try:
        scanner.feed(html)
    except Exception:
        pass

    wrapped_count = 0

    def _repl(m: re.Match[str]) -> str:
        nonlocal wrapped_count
        attrs = m.group(1) or ""
        body = m.group(2) or ""
        if re.search(r"\bsrc\s*=", attrs, re.I):
            return m.group(0)
        if re.search(r"\bdefer\b", attrs, re.I):
            return m.group(0)
        if re.search(r"""\btype\s*=\s*['"](?:module|application/(?:ld\+)?json)['"]""", attrs, re.I):
            return m.group(0)
        if _DOM_READY_RE.search(body):
            return m.group(0)
        queried_ids = [g1 or g2 for g1, g2 in _DOM_QUERY_ID_RE.findall(body)]
        if not queried_ids:
            return m.group(0)
        script_line = html.count("\n", 0, m.start()) + 1
        in_head = scanner.head_end_line is not None and script_line < scanner.head_end_line
        has_late = any(
            qid in scanner.id_occurrences and min(scanner.id_occurrences[qid]) > script_line
            for qid in queried_ids
        )
        if not (in_head or has_late):
            return m.group(0)
        wrapped_count += 1
        wrapped_body = (
            f"\n{_DOM_READY_MARKER}\n"
            "(function(){function __apexDomReady(){\n"
            f"{body.strip()}\n"
            "}\n"
            "if(document.readyState==='loading'){document.addEventListener('DOMContentLoaded',__apexDomReady,{once:true});}"
            "else{__apexDomReady();}})();\n"
        )
        return f"<script{attrs}>{wrapped_body}</script>"

    new_html = _SCRIPT_BLOCK_RE.sub(_repl, html)
    return new_html, wrapped_count


def apply_deterministic_web_heals(
    html: str,
    issues: list[WebIssue] | WebDiagnosticReport | None = None,
) -> WebHealResult:
    """Apply safe, zero-LLM, idempotent deterministic micro-patches for mechanical web_app bugs."""
    t0 = time.perf_counter()
    orig = str(html or "")
    cur = orig

    if issues is None:
        diag = diagnose_web_artifact(cur)
        issue_list = diag.issues
    elif isinstance(issues, WebDiagnosticReport):
        issue_list = list(issues.issues)
    else:
        issue_list = list(issues)

    cats = {i.category for i in issue_list}
    applied: list[str] = []
    healed_cats: set[str] = set()

    # 1. Strip leaked outer markdown fences
    stripped = cur.strip()
    if stripped.startswith("```"):
        m_fence = re.match(r"^```[a-zA-Z0-9_-]*\s*\n(.*?)```\s*$", stripped, flags=re.S)
        if m_fence:
            cur = m_fence.group(1).strip()
            applied.append("strip_leaked_markdown_fence")
            healed_cats.add("uncaught_js_exception")

    # 1b. Safe, zero-risk <2ms Three.js ESM URL micro-heals (only on Three.js HTMLs)
    cur, three_patches = _apply_threejs_deterministic_heals(cur)
    if three_patches:
        applied.extend(three_patches)
        healed_cats.add("external_cdn_dead_import")

    # 2. Close unclosed <script> / <style> tags
    if "unclosed_script_or_duplicate_id" in cats:
        s_open = len(_SCRIPT_OPEN_RE.findall(cur))
        s_close = len(_SCRIPT_CLOSE_RE.findall(cur))
        if s_open > s_close:
            cur = _inject_before_body_end(cur, "</script>" * (s_open - s_close))
            applied.append(f"close_unclosed_script_tags:{s_open - s_close}")
            healed_cats.add("unclosed_script_or_duplicate_id")

        st_open = len(_STYLE_OPEN_RE.findall(cur))
        st_close = len(_STYLE_CLOSE_RE.findall(cur))
        if st_open > st_close:
            cur = _inject_in_head(cur, "</style>" * (st_open - st_close))
            applied.append(f"close_unclosed_style_tags:{st_open - st_close}")
            healed_cats.add("unclosed_script_or_duplicate_id")

        cur, renamed = _deduplicate_html_ids(cur)
        if renamed:
            applied.append(f"deduplicate_ids:{','.join(renamed[:5])}")
            healed_cats.add("unclosed_script_or_duplicate_id")

    # 3. Wrap early pre-DOM <script> blocks in DOMContentLoaded
    if "null_dom_query_before_load" in cats:
        cur, wrap_cnt = _wrap_early_dom_scripts(cur)
        if wrap_cnt > 0:
            applied.append(f"wrap_dom_content_loaded:{wrap_cnt}")
            healed_cats.add("null_dom_query_before_load")

    # 4. Responsive overflow + viewport meta guard
    if "mobile_horizontal_overflow" in cats:
        scanner = _HTMLStructureScanner()
        try:
            scanner.feed(cur)
        except Exception:
            pass
        if not scanner.has_viewport_meta and ("<html" in cur.lower() or "<head" in cur.lower() or "<body" in cur.lower()):
            cur = _inject_in_head(cur, '<meta name="viewport" content="width=device-width, initial-scale=1.0">')
            applied.append("inject_viewport_meta")
            healed_cats.add("mobile_horizontal_overflow")
        if _OVERFLOW_GUARD_ID not in cur:
            css_guard = (
                f'<style id="{_OVERFLOW_GUARD_ID}">\n'
                "*, *::before, *::after { box-sizing: border-box; }\n"
                "html, body { max-width: 100%; overflow-x: hidden; }\n"
                "img, svg, canvas, video { max-width: 100%; }\n"
                "@media (max-width: 640px) { [style*='width'] { max-width: 100% !important; } }\n"
                "</style>"
            )
            cur = _inject_in_head(cur, css_guard)
            applied.append("inject_overflow_x_box_sizing_guard")
            healed_cats.add("mobile_horizontal_overflow")

    # 5. Canvas HiDPI & non-zero fallback sizing guard
    if "missing_canvas_resize_or_blank_canvas" in cats and "<canvas" in cur.lower() and _CANVAS_GUARD_ID not in cur:
        canvas_guard = (
            f'<script id="{_CANVAS_GUARD_ID}">\n'
            "(function(){\n"
            "  function __apexEnsureCanvas(){\n"
            "    var dpr = Math.min(window.devicePixelRatio || 1, 2);\n"
            "    document.querySelectorAll('canvas').forEach(function(c){\n"
            "      var r = c.getBoundingClientRect();\n"
            "      if (r.width < 2 || r.height < 2) {\n"
            "        if (!c.style.display) c.style.display = 'block';\n"
            "        if (r.width < 2 && !c.style.width) c.style.width = '100%';\n"
            "        if (r.height < 2 && !c.style.minHeight) c.style.minHeight = '260px';\n"
            "        r = c.getBoundingClientRect();\n"
            "      }\n"
            "      if (!c.width || !c.height) {\n"
            "        c.width = Math.max(300, Math.round((r.width || 640) * dpr));\n"
            "        c.height = Math.max(200, Math.round((r.height || 360) * dpr));\n"
            "      }\n"
            "    });\n"
            "  }\n"
            "  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', __apexEnsureCanvas, {once:true});\n"
            "  else __apexEnsureCanvas();\n"
            "  window.addEventListener('resize', __apexEnsureCanvas);\n"
            "})();\n"
            "</script>"
        )
        cur = _inject_before_body_end(cur, canvas_guard)
        applied.append("inject_canvas_hidpi_fallback_guard")
        healed_cats.add("missing_canvas_resize_or_blank_canvas")

    # 6. Neutralize insecure http:// or confirmed runtime-failed external CDN tags (preserving offline Three.js)
    if "external_cdn_dead_import" in cats:
        failed_urls: set[str] = set()
        for iss in issue_list:
            if iss.category == "external_cdn_dead_import" and iss.source == "runtime":
                for u in re.findall(r"https?://[^\s'\"<>]+", iss.evidence + " " + iss.message):
                    failed_urls.add(u.rstrip(").,;"))

        removed_tags = 0

        def _strip_script(m: re.Match[str]) -> str:
            nonlocal removed_tags
            url = m.group(1)
            if _is_offline_intercepted_three_url(url):
                return m.group(0)
            if url.lower().startswith("http://") or any(url in fu or fu in url for fu in failed_urls):
                removed_tags += 1
                return f"<!-- apex-heal: removed dead/blocked script {url[:100]} -->"
            return m.group(0)

        def _strip_link(m: re.Match[str]) -> str:
            nonlocal removed_tags
            url = m.group(1)
            if _is_google_fonts_css(url):
                return m.group(0)
            if url.lower().startswith("http://") or any(url in fu or fu in url for fu in failed_urls):
                removed_tags += 1
                return f"<!-- apex-heal: removed dead/blocked stylesheet {url[:100]} -->"
            return m.group(0)

        cur = _EXT_SCRIPT_RE.sub(_strip_script, cur)
        cur = _EXT_STYLE_RE.sub(_strip_link, cur)
        if removed_tags > 0:
            applied.append(f"strip_dead_external_cdn_tags:{removed_tags}")
            healed_cats.add("external_cdn_dead_import")

    # Re-diagnose statically + carry over unresolved runtime/foveated issues
    post_static = diagnose_web_artifact(cur)
    remaining: list[WebIssue] = list(post_static.issues)
    for orig_iss in issue_list:
        if orig_iss.source in ("runtime", "foveated"):
            # Runtime issues healed mechanically (e.g. overflow guard or dom-ready wrap) are dropped if healed
            if orig_iss.auto_healable and orig_iss.category in healed_cats:
                continue
            remaining.append(orig_iss)

    needs_llm = any((not i.auto_healable) and i.severity in ("P0_CRASH", "P1_RUNTIME") for i in remaining)

    return WebHealResult(
        html=cur,
        modified=(cur != orig),
        applied_patches=applied,
        healed_categories=sorted(healed_cats),
        remaining_issues=remaining,
        requires_llm_repair=needs_llm,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
    )


# ---------------------------------------------------------------------------
# 3. Targeted Minimal Repair Prompt Builder
# ---------------------------------------------------------------------------


def _extract_focused_windows(html: str, line_hints: Sequence[int], *, radius: int = 22, max_chars: int = 12000) -> str:
    """When HTML exceeds max_chars, extract numbered context windows around failing lines + head/script anchors."""
    lines = html.splitlines()
    total = len(lines)
    if total == 0:
        return ""
    ranges: list[tuple[int, int]] = []
    for lh in sorted({ln for ln in line_hints if 1 <= ln <= total}):
        lo = max(1, lh - radius)
        hi = min(total, lh + radius)
        if ranges and lo <= ranges[-1][1] + 4:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], hi))
        else:
            ranges.append((lo, hi))
    if not ranges:
        # Include top + bottom script region
        head_end = min(total, 120)
        tail_start = max(head_end + 1, total - 180)
        ranges = [(1, head_end)] + ([(tail_start, total)] if tail_start <= total else [])

    chunks: list[str] = []
    used = 0
    for lo, hi in ranges:
        block_lines = [f"{ln:4d}: {lines[ln - 1]}" for ln in range(lo, hi + 1)]
        chunk = f"--- Lines {lo}..{hi} of {total} ---\n" + "\n".join(block_lines)
        if used + len(chunk) > max_chars and chunks:
            break
        chunks.append(chunk[: max(200, max_chars - used)])
        used += len(chunks[-1]) + 2
    return "\n\n".join(chunks)


def build_targeted_web_repair_prompt(
    html: str,
    issues: list[WebIssue] | WebDiagnosticReport,
    *,
    foveated_crops: Any = None,
    max_html_chars: int = 18000,
    user_request: str = "",
) -> WebRepairPrompt:
    """Build a minimal, high-precision repair prompt for runtime JS & visual defects."""
    issue_list = list(issues.issues) if isinstance(issues, WebDiagnosticReport) else list(issues)
    # Prioritize P0 -> P1 -> P2 -> P3
    sev_rank = {"P0_CRASH": 0, "P1_RUNTIME": 1, "P2_LAYOUT": 2, "P3_STATIC": 3}
    ordered = sorted(issue_list, key=lambda i: (sev_rank.get(i.severity, 9), i.issue_id))

    norm_crops = _normalize_foveated_crops(foveated_crops, {})
    p0_count = sum(1 for i in ordered if i.severity == "P0_CRASH")

    defect_lines: list[str] = []
    line_hints: list[int] = []
    for idx, iss in enumerate(ordered[:10], start=1):
        lh = f" (line ~{iss.line_hint})" if iss.line_hint else ""
        if iss.line_hint:
            line_hints.append(iss.line_hint)
        fix_hint = f" -> Fix: {iss.suggested_fix}" if iss.suggested_fix else ""
        defect_lines.append(f"{idx}. [{iss.severity} | {iss.category}]{lh}: {iss.message}{fix_hint}")

    foveated_lines: list[str] = []
    for idx, crop in enumerate(norm_crops[:4], start=1):
        bbox = crop["bbox_norm"]
        bstr = "[" + ",".join(f"{float(v):.2f}" for v in bbox[:4]) + "]"
        foveated_lines.append(
            f"- Crop {idx} [{crop['crop_id']}] view={crop['view_label']} bbox={bstr} "
            f"type={crop['defect_type']} score={crop['score']:.2f}: {crop['reason']}"
        )
    foveated_legend = "\n".join(foveated_lines)

    src = str(html or "")
    if len(src) <= max_html_chars:
        code_section = f"CURRENT HTML ARTIFACT ({len(src)} chars):\n```html\n{src}\n```"
    else:
        windows = _extract_focused_windows(src, line_hints, max_chars=max(4000, max_html_chars - 2000))
        code_section = (
            f"TARGETED HTML/JS EXCERPTS (full file is {len(src)} chars; failing windows shown):\n"
            f"```html\n{windows}\n```"
        )

    sys_prompt = (
        "You are a surgical frontend runtime repair engineer.\n"
        "Fix ONLY the diagnosed P0/P1 runtime, DOM, canvas, and visual defects listed below.\n"
        "RULES:\n"
        "1. Eliminate 100% of uncaught JS exceptions, null DOM queries, blank canvases, and dead external CDN imports.\n"
        "2. Keep all existing features, design, and interactive controls intact — do NOT rewrite working sections unnecessarily.\n"
        "3. Keep the artifact 100% self-contained (inline CSS/JS; zero unbundled external CDN dependencies).\n"
        "4. Return ONLY the complete corrected single-file HTML inside one ```html``` block (no prose)."
    )

    parts: list[str] = []
    if user_request.strip():
        parts.append(f"ORIGINAL APP GOAL:\n{user_request.strip()[:600]}")
    parts.append(
        "DIAGNOSED DEFECTS TO FIX:\n"
        + ("\n".join(defect_lines) if defect_lines else "- Ensure zero runtime JS errors and valid responsive rendering.")
    )
    if foveated_legend:
        parts.append("FOVEATED VISUAL QA LOCALIZED CROPS:\n" + foveated_legend)
    parts.append(code_section)
    user_prompt = "\n\n".join(parts)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": user_prompt},
    ]
    est_prompt_tokens = max(64, (len(sys_prompt) + len(user_prompt)) // 4)
    # Tight token budget prevents 90s Stage-4 timeouts while leaving room for full HTML output
    rec_max_tokens = min(6144, max(1536, int((len(src) / 3.2) + 512)))

    return WebRepairPrompt(
        system=sys_prompt,
        user=user_prompt,
        messages=messages,
        issue_count=len(ordered),
        p0_count=p0_count,
        foveated_crop_count=len(norm_crops),
        foveated_legend=foveated_legend,
        recommended_max_tokens=rec_max_tokens,
        estimated_prompt_tokens=est_prompt_tokens,
    )


__all__ = [
    "WebDiagnosticReport",
    "WebHealResult",
    "WebIssue",
    "WebRepairPrompt",
    "apply_deterministic_web_heals",
    "build_targeted_web_repair_prompt",
    "diagnose_web_artifact",
]
