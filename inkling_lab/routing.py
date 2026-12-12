"""Turn routing, compute profiles, message helpers, death-spiral detection, and artifact validators.

Extracted from `inkling_lab.apex_server` as part of Phase 3 modularization.
All public and internal symbols are re-exported by `inkling_lab.apex_server` for 100% compatibility.
"""

from __future__ import annotations

import ast
import base64
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any
import xml.etree.ElementTree as ET

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import apex_sandbox  # noqa: E402
from apex_utils import extract_json_object, resolve_node_bin  # noqa: E402
from inkling_lab import tool_opt  # noqa: E402


MODEL_AUTO = "apex-swarm-auto"
MODEL_MAX = "apex-swarm-max"
MODEL_FAST = "apex-swarm-fast"

_READ_ONLY_TOOL_HINTS = (
    "read",
    "view",
    "list",
    "ls",
    "glob",
    "find",
    "grep",
    "search",
    "stat",
    "cat",
    "head",
    "tail",
    "outline",
)
_WRITE_TOOL_HINTS = ("edit", "write", "patch", "replace", "create", "apply", "bash", "exec", "run", "shell", "cmd")
_ERROR_RE = re.compile(
    r"(Traceback \(most recent call last\)|AssertionError|SyntaxError|TypeError|ValueError|"
    r"NameError|ReferenceError|FAILED\b|exit code [1-9]|command failed|error:|exception:)",
    re.I,
)
_HARD_PROMPT_RE = re.compile(
    r"(implement|algorithm|debug|fix\s+the\s+bug|refactor|architect|design|prove|compute|count\s+all|"
    r"combinator|dynamic programming|segment tree|graph|tarjan|regex|parser|rfc|sql|mvcc|deadlock|"
    r"concurrency|search/replace|<<<<<<<\s*search|return\s+only\s+.*json|python\s+3|javascript|typescript|rust|golang|"
    r"implementa(?:r)?|algoritmo|depura(?:r)?|refactoriza(?:r)?|arquitectura|diseñ(?:a|ar)|demuestra|calcula(?:r)?|"
    r"analiza(?:r)?\s+(?:a\s+fondo|en\s+detalle|en\s+profundidad)|optimiza(?:r)?|concurrencia|audita(?:r)?|explica\s+en\s+detalle|"
    r"create\s+(?:a|an)\s+(?:interactive\s+)?(?:web|html|app|application|game|dashboard|tool|simulator|visualizer|editor|animation)|"
    r"build\s+(?:a|an)\s+(?:interactive\s+)?(?:web|html|app|application|game|dashboard|tool|simulator|visualizer|editor|animation))",
    re.I,
)
_WEB_APP_RE = re.compile(
    r"(\bhtml5?\b|\bcanvas\b|\bwebgl\b|\bthree\.?js\b|\bweb\s+app\b|\bsingle[- ]file\s+html\b|"
    r"\binteractive\s+(?:3d\s+)?(?:app|page|ui|dashboard|visualization|simulator|game|tool|editor|scene|diorama|world)\b|"
    r"\b(?:escena|scene|mundo|world|entorno|environment|diorama|visor|viewer)\s+(?:interactiva\s+|interactivo\s+)?(?:en\s+)?3d\b|"
    r"\b3d\s+(?:[\w-]+\s+){0,2}(?:scene|world|diorama|environment|viewer|simulation|game|landscape|bridge|island)\b|"
    r"\b(?:create|build|make|design|generate)\s+(?:a|an|the)\s+(?:[\w-]+\s+){0,5}(?:game|clone|app|application|dashboard|webpage|website|widget|simulator|visualizer|calculator|editor|ui|3d\s+scene|diorama)\b|"
    r"\b(?:clon|clone|juego|game)\b[^\n]{0,40}\b(?:pac-?man|tetris|snake|pong|breakout|arkanoid|space\s+invaders|flappy|asteroids|minesweeper|2048|sudoku|chess|ajedrez)\b|"
    r"\b(?:genera(?:me|nos)?|construy[eé](?:me|nos)?|cr[eé]a(?:me|nos)?|haz(?:me|nos)?|diseñ[aá](?:me)?)\b[^\n]{0,70}\b(?:clon|juego|p[aá]gina|web|html|aplicaci[oó]n|dashboard|panel|simulador|sintetizador|synthesizer|secuenciador|sequencer|editor|herramienta|visualizador|escena\s+3d|diorama|pac-?man|tetris|snake|pong)\b|"
    r"\b(?:en\s+el\s+navegador|in\s+the\s+browser)\b)",
    re.I,
)
_IMAGE_GEN_RE = re.compile(
    r"(?:^\s*/(?:image|imagen|img)\b|"
    r"\b(?:genera(?:me|nos)?|crea(?:me|nos)?|haz(?:me|nos)?|dibuja(?:me|nos)?|renderiza(?:me|nos)?|pinta(?:me|nos)?)"
    r"\s+(?:una?|el|la)?\s*(?:[\w-]+\s+){0,3}"
    r"(?:imagen|foto(?:graf[ií]a)?|ilustraci[oó]n|retrato|cuadro|dibujo|boceto|caricatura|pintura|wallpaper|fondo\s+de\s+pantalla|p[oó]ster|car[aá]tula|render)\b|"
    r"\b(?:generate|create|make|draw|render|paint)\s+(?:a|an|the)?\s*(?:[\w-]+\s+){0,3}"
    r"(?:image|picture|photo(?:graph)?|illustration|portrait|artwork|drawing|sketch|painting|caricature|wallpaper|poster|render)\b|"
    r"\b(?:una?|el|la)\s+(?:[\w-]+\s+){0,2}(?:imagen|foto(?:graf[ií]a)?|ilustraci[oó]n|retrato|cuadro|dibujo|boceto|caricatura|pintura|p[oó]ster)\s+(?:de|del|con|en|estilo)\b|"
    r"\b(?:a|an)\s+(?:[\w-]+\s+){0,2}(?:image|picture|photo(?:graph)?|illustration|portrait|artwork|drawing|sketch|painting|caricature|poster)\s+(?:of|with|in|showing)\b)",
    re.I,
)
_SVG_RE = re.compile(
    r"(\bsvg\b|\bvector\s+(?:illustration|graphic|icon|logo|diagram|drawing|art)\b)",
    re.I,
)
_RESEARCH_RE = re.compile(
    r"(?:^\s*/(?:research|investiga)\b|"
    r"\b(?:deep\s+research|state\s+of\s+the\s+art|literature\s+review|systematic\s+review|"
    r"comprehensive\s+(?:research|report|analysis|comparison|survey)|exhaustive\s+(?:analysis|comparison|report)|"
    r"in-depth\s+(?:research|analysis|comparison|investigation|report)|due\s+diligence|"
    r"comparative\s+(?:analysis|study|report)|research\s+report|"
    r"search\s+the\s+(?:web|internet)\s+(?:for|about)|investigate\s+(?:the\s+)?(?:rumor|news|latest|recent)|"
    r"investigaci[oó]n(?:\s+profunda|\s+sobre|\s+acerca|\s+de)?|investiga(?:me|r)?\s+(?:sobre|acerca|en\s+internet|a\s+fondo|en\s+profundidad)|"
    r"(?:revisa|busca)(?:me|r)?\s+en\s+internet|"
    r"estado\s+del\s+arte|revisi[oó]n\s+bibliogr[aá]fica|informe\s+(?:exhaustivo|profundo|comparativo|detallado)|"
    r"an[aá]lisis\s+(?:exhaustivo|profundo|comparativo|en\s+profundidad)|"
    r"compara(?:r)?\s+(?:en\s+profundidad|a\s+fondo|exhaustivamente))\b)",
    re.I,
)
_RESEARCH_TOOL_HINTS = (
    "web_search",
    "websearch",
    "web_fetch",
    "webfetch",
    "search_web",
    "fetch_url",
    "browse",
    "perplexity",
    "tavily",
    "exa",
    "arxiv",
    "wikipedia",
    "research",
)
_NON_ENGLISH_HINT_RE = re.compile(
    r"([áéíóúüñ¿¡çàèìòùâêîôûäöß]|"
    r"\b(?:crea(?:me|nos|r)?|haz(?:me|nos|cer)?|construy(?:e|eme|enos|a)|diseñ(?:a|ame|ar)|implementa(?:me|r)?|"
    r"arregla(?:me|r)?|corrige(?:me)?|explica(?:me|r)?|escribe(?:me)?|quiero|necesito|puedes|"
    r"juego|clon|cuento|historia|aplicaci[oó]n|p[aá]gina|con\s+un|para\s+que|como\s+un|en\s+el\s+fondo|"
    r"cr[eé]e|construis|erstelle|crie)\b)",
    re.I,
)
_NODE_BIN = resolve_node_bin()
_QLMANAGE_BIN = shutil.which("qlmanage") or ("/usr/bin/qlmanage" if Path("/usr/bin/qlmanage").is_file() else None)
_DEFAULT_NODE_BIN = _NODE_BIN
_DEFAULT_QLMANAGE_BIN = _QLMANAGE_BIN


def _effective_node_bin() -> str | None:
    srv = sys.modules.get("inkling_lab.apex_server")
    if srv is not None and hasattr(srv, "_NODE_BIN"):
        srv_val = getattr(srv, "_NODE_BIN")
        if srv_val != _DEFAULT_NODE_BIN:
            return srv_val
    return _NODE_BIN


def _effective_qlmanage_bin() -> str | None:
    srv = sys.modules.get("inkling_lab.apex_server")
    if srv is not None and hasattr(srv, "_QLMANAGE_BIN"):
        srv_val = getattr(srv, "_QLMANAGE_BIN")
        if srv_val != _DEFAULT_QLMANAGE_BIN:
            return srv_val
    return _QLMANAGE_BIN


def validate_svg_artifact(text: str) -> tuple[bool, list[str], float]:
    """Fast deterministic XML & structural gate for any standalone SVG artifact (<2ms)."""
    if not text or not text.strip():
        return False, ["empty SVG artifact"], 0.0
    m = re.search(r"(<svg\b[\s\S]*?</svg>)", text, flags=re.I)
    if not m:
        return False, ["missing complete <svg>...</svg> block"], 0.0
    svg_raw = m.group(1).strip()
    try:
        root = ET.fromstring(svg_raw)
    except ET.ParseError as exc:
        return False, [f"invalid SVG XML: {exc}"], 0.0
    tag = root.tag.split("}")[-1].lower()
    if tag != "svg":
        return False, [f"unexpected root tag <{tag}>"], 0.0
    n_elems = sum(1 for _ in root.iter()) - 1
    if n_elems < 5:
        return False, [f"SVG too sparse ({n_elems} elements)"], 0.0
    bonus = 0.4
    if root.attrib.get("viewBox") or (root.attrib.get("width") and root.attrib.get("height")):
        bonus += 0.3
    if n_elems >= 20:
        bonus += 0.3
    return True, [], bonus


def rasterize_svg_to_png_data_url(svg_text: str, size: int = 512) -> str | None:
    """Rasterize an SVG to a compact base64 PNG data URL using native macOS qlmanage (~120ms, 0 external deps)."""
    qlmanage_bin = _effective_qlmanage_bin()
    if not qlmanage_bin:
        return None
    m = re.search(r"(<svg\b[\s\S]*?</svg>)", svg_text, flags=re.I)
    if not m:
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="apex_svg_") as td:
            in_svg = Path(td) / "cand.svg"
            in_svg.write_text(m.group(1), encoding="utf-8")
            proc = subprocess.run(
                [qlmanage_bin, "-t", "-s", str(size), "-o", td, str(in_svg)],
                capture_output=True,
                timeout=4,
            )
            out_png = Path(td) / "cand.svg.png"
            if proc.returncode == 0 and out_png.is_file() and out_png.stat().st_size > 200:
                b64 = base64.b64encode(out_png.read_bytes()).decode("ascii")
                return f"data:image/png;base64,{b64}"
    except Exception:
        return None
    return None


def looks_non_english(text: str) -> bool:
    return bool(text and _NON_ENGLISH_HINT_RE.search(text))


_ESM_HINT_RE = re.compile(
    r"(?:^|\n)\s*(?:import\s+(?:[\w*{]|[\x27\x22])|export\s+(?:default|const|let|var|function|class|\{))",
    re.M,
)


def _is_es_module_js(js_code: str, script_attrs: str = "", path_hint: str = "") -> bool:
    if path_hint.lower().endswith(".mjs"):
        return True
    if re.search(r"\btype\s*=\s*[\x27\x22]?module\b", script_attrs, flags=re.I):
        return True
    return bool(_ESM_HINT_RE.search(js_code or ""))


def _node_syntax_check(js_code: str, *, is_module: bool = False) -> str | None:
    """Run `node --check` on a JS/ESM snippet; returns error string or None if valid."""
    node_bin = _effective_node_bin()
    if not node_bin or not js_code.strip():
        return None
    suffix = ".mjs" if (is_module or _is_es_module_js(js_code)) else ".js"
    try:
        with tempfile.NamedTemporaryFile("w", suffix=suffix, encoding="utf-8", delete=True) as tf:
            tf.write(js_code)
            tf.flush()
            proc = subprocess.run(
                [node_bin, "--check", tf.name],
                capture_output=True,
                text=True,
                timeout=4,
            )
            if proc.returncode != 0:
                err = (proc.stderr or proc.stdout or "JavaScript syntax error").strip().splitlines()
                return " | ".join(err[:3])[:260]
    except Exception:
        return None
    return None


def _node_web_runtime_smoke(js_code: str) -> str | None:
    """Run inline HTML/Canvas JS for 35 simulated animation frames inside a minimal Node DOM/Canvas stub.

    Catches real runtime crashes that `node --check` misses (e.g. `TypeError: Assignment to constant variable`
    on first wall collision, `ReferenceError`, `Cannot read properties of null`, or broken physics loops).
    """
    node_bin = _effective_node_bin()
    if not node_bin or not js_code.strip() or not apex_sandbox.supports_os_isolation():
        return None
    harness = r"""
const noop = () => {};
const makeCtx = () => new Proxy({
  canvas: { width: 800, height: 600 },
  createRadialGradient: () => ({ addColorStop: noop }),
  createLinearGradient: () => ({ addColorStop: noop }),
  measureText: () => ({ width: 40 }),
  getImageData: () => ({ data: new Uint8ClampedArray(16) }),
}, {
  get(t, k) { return (k in t) ? t[k] : noop; },
  set(t, k, v) { t[k] = v; return true; }
});
const makeStyle = () => {
  const props = Object.create(null);
  return new Proxy({
    setProperty: (k, v) => { props[String(k)] = String(v ?? ""); },
    getPropertyValue: (k) => props[String(k)] || "",
    removeProperty: (k) => { const old = props[String(k)] || ""; delete props[String(k)]; return old; },
  }, {
    get(t, k) { return (k in t) ? t[k] : (k in props ? props[k] : ""); },
    set(_t, k, v) { props[k] = String(v ?? ""); return true; }
  });
};
const makeEl = (withParent = true) => {
  const cls = new Set();
  const kids = [];
  let _html = "";
  const _par = withParent ? makeEl(false) : null;
  const el = {
    width: 800, height: 600, clientWidth: 800, clientHeight: 600, offsetWidth: 800, offsetHeight: 600,
    value: "600", textContent: "",
    get innerHTML() { return _html; },
    set innerHTML(v) { _html = String(v ?? ""); if (!_html) kids.length = 0; },
    children: kids, childNodes: kids, rows: kids, cells: kids, tBodies: kids, options: kids,
    firstElementChild: null, lastElementChild: null, parentElement: _par, parentNode: _par,
    style: makeStyle(),
    classList: {
      add: (...cs) => cs.forEach((c) => cls.add(c)),
      remove: (...cs) => cs.forEach((c) => cls.delete(c)),
      toggle: (c, force) => (force === undefined ? (cls.has(c) ? (cls.delete(c), false) : (cls.add(c), true)) : (force ? (cls.add(c), true) : (cls.delete(c), false))),
      contains: (c) => cls.has(c),
      [Symbol.iterator]: () => cls.values(),
    },
    dataset: {},
    getContext: () => makeCtx(),
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600, x: 0, y: 0 }),
    getTotalLength: () => 240, getPointAtLength: () => ({ x: 0, y: 0 }),
    getBBox: () => ({ x: 0, y: 0, width: 240, height: 80 }),
    createSVGPoint: () => ({ x: 0, y: 0, matrixTransform: () => ({ x: 0, y: 0 }) }),
    getScreenCTM: () => ({ inverse: () => ({}) }), scrollIntoView: () => {},
    addEventListener: noop, removeEventListener: noop, dispatchEvent: () => true,
    appendChild: (c) => { if (c && typeof c === "object") { kids.push(c); el.firstElementChild = kids[0] || null; el.lastElementChild = kids[kids.length - 1] || null; } return c; },
    removeChild: (c) => { const idx = kids.indexOf(c); if (idx >= 0) kids.splice(idx, 1); return c; },
    insertBefore: (c) => { if (c && typeof c === "object") kids.push(c); return c; },
    replaceChildren: (...cs) => { kids.length = 0; cs.forEach((c) => { if (c && typeof c === "object") kids.push(c); }); },
    remove: noop, closest: () => makeEl(), matches: () => false,
    setAttribute: noop, setAttributeNS: noop, getAttribute: () => "", getAttributeNS: () => "", removeAttribute: noop, hasAttribute: () => false, focus: noop, blur: noop, click: noop,
    setPointerCapture: noop, releasePointerCapture: noop,
    querySelector: () => makeEl(), querySelectorAll: () => [], getElementsByTagName: () => [], getElementsByClassName: () => [],
  };
  return el;
};
const elCache = new Map();
const getEl = (id) => { if (!elCache.has(id)) elCache.set(id, makeEl()); return elCache.get(id); };
const rafQueue = [];
globalThis.innerWidth = 800;
globalThis.innerHeight = 600;
globalThis.devicePixelRatio = 1;
globalThis.window = globalThis;
globalThis.self = globalThis;
globalThis.addEventListener = noop;
globalThis.removeEventListener = noop;
globalThis.performance = { now: () => __now };
globalThis.localStorage = { getItem: () => null, setItem: noop, removeItem: noop };
globalThis.matchMedia = (q) => ({ matches: false, media: String(q || ''), addListener: noop, removeListener: noop, addEventListener: noop, removeEventListener: noop });
globalThis.ResizeObserver = class { observe(){} unobserve(){} disconnect(){} };
globalThis.IntersectionObserver = class { observe(){} unobserve(){} disconnect(){} };
globalThis.MutationObserver = class { observe(){} disconnect(){} takeRecords(){ return []; } };
globalThis.getComputedStyle = () => makeStyle();
globalThis.document = {
  getElementById: getEl,
  querySelector: getEl,
  querySelectorAll: () => [],
  getElementsByTagName: () => [],
  getElementsByClassName: () => [],
  createElement: () => makeEl(),
  createElementNS: () => makeEl(),
  createDocumentFragment: () => makeEl(),
  createTextNode: () => makeEl(),
  body: makeEl(),
  head: makeEl(),
  documentElement: makeEl(),
  readyState: "complete",
  addEventListener: noop,
  removeEventListener: noop,
};
globalThis.AudioContext = class { createOscillator(){ return { connect:noop, start:noop, stop:noop, frequency:{ setValueAtTime:noop, exponentialRampToValueAtTime:noop, value:440 } }; } createGain(){ return { connect:noop, gain:{ setValueAtTime:noop, exponentialRampToValueAtTime:noop, value:0.1 } }; } get currentTime(){ return 0; } get destination(){ return {}; } resume(){ return Promise.resolve(); } };
globalThis.webkitAudioContext = globalThis.AudioContext;
let __now = 0;
globalThis.requestAnimationFrame = (fn) => { rafQueue.push(fn); return rafQueue.length; };
globalThis.cancelAnimationFrame = noop;
globalThis.setInterval = noop;
globalThis.setTimeout = noop;
const vm = require('vm');
vm.runInThisContext(code, { filename: 'inline_script.js', timeout: 1500 });
for (let frame = 0; frame < 40 && rafQueue.length > 0; frame++) {
  __now += 16.67;
  const batch = rafQueue.splice(0, rafQueue.length);
  for (const fn of batch) fn(__now);
}
"""
    try:
        proc = apex_sandbox.execute(
            f"const code = {json.dumps(js_code)};\n" + harness,
            node=node_bin, timeout=3, require_isolation=True,
        )
        if proc.returncode:
            raw = (proc.stderr or proc.stdout or "").strip()
            diagnostic = re.search(
                r"^(?:TypeError|ReferenceError|RangeError|SyntaxError): .+", raw, re.M
            )
            if diagnostic:
                return diagnostic[0][:260]
    except (OSError, RuntimeError):
        return None
    return None


def validate_web_artifact(text: str, path_hint: str = "") -> tuple[bool, list[str], float]:
    """Generic deterministic syntax & completeness gate for ANY HTML/JS/CSS web app artifact."""
    if not text or not text.strip():
        return False, ["empty web artifact"], 0.0
    low_path = path_hint.lower()
    low = text.lower()
    is_html = low_path.endswith((".html", ".htm")) or ("<html" in low) or ("<!doctype html" in low)
    is_js = low_path.endswith((".js", ".mjs", ".cjs")) and not is_html

    errors: list[str] = []
    bonus = 0.0

    if is_js:
        err = _node_syntax_check(text, is_module=_is_es_module_js(text, path_hint=low_path))
        if err:
            errors.append(f"JS syntax error: {err}")
        else:
            bonus += 0.5
        return len(errors) == 0, errors, bonus

    if is_html:
        if ("<html" in low or "<!doctype html" in low) and "</html>" not in low:
            errors.append("HTML truncated: missing closing </html> tag")
        n_sc_open = len(re.findall(r"<script\b", low))
        n_sc_close = len(re.findall(r"</script\s*>", low))
        if n_sc_open != n_sc_close:
            errors.append(f"unbalanced <script> tags ({n_sc_open} open vs {n_sc_close} close)")
        n_st_open = len(re.findall(r"<style\b", low))
        n_st_close = len(re.findall(r"</style\s*>", low))
        if n_st_open != n_st_close:
            errors.append(f"unbalanced <style> tags ({n_st_open} open vs {n_st_close} close)")

        has_external_script = bool(re.search(r"<script\b[^>]*\bsrc\s*=", low))
        scripts = re.findall(r"<script\b([^>]*)>(.*?)</script\s*>", text, flags=re.I | re.S)
        checked_js = 0
        for attrs, body in scripts:
            attrs_l = attrs.lower()
            if "src=" in attrs_l:
                continue
            if "type=" in attrs_l and not any(t in attrs_l for t in ("javascript", "ecmascript", "module")):
                continue
            if body.strip():
                is_mod = _is_es_module_js(body, script_attrs=attrs_l)
                err = _node_syntax_check(body, is_module=is_mod)
                if err:
                    errors.append(f"inline <script> JS syntax error: {err}")
                elif is_mod or has_external_script:
                    # ES modules (`import ... from`) or pages loading external `<script src=...>` globals (e.g. THREE, D3, Chart)
                    # cannot run inside isolated Node `vm.runInThisContext` without those globals; syntax passed `node --check`
                    # and full runtime verification is handled by Playwright Chromium.
                    checked_js += 1
                else:
                    rt_err = _node_web_runtime_smoke(body)
                    if rt_err:
                        errors.append(f"inline <script> JS runtime error: {rt_err}")
                    else:
                        checked_js += 1
        if checked_js > 0 and not errors:
            bonus += 0.75
        if "<style" in low and "</style>" in low:
            bonus += 0.25
            styles_blob = "\n".join(re.findall(r"<style\b[^>]*>(.*?)</style\s*>", text, flags=re.I | re.S))
            has_global_hidden = bool(re.search(r"(?:^|[\s,}])\.hidden\s*\{", styles_blob))
            if not has_global_hidden:
                for m_el in re.finditer(r"<[a-z0-9]+\b([^>]*\bclass\s*=\s*[\"']([^\"']*\bhidden\b[^\"']*)[\"'][^>]*)>", text, flags=re.I):
                    attrs_s, cls_s = m_el.group(1), m_el.group(2)
                    cls_tokens = [c for c in cls_s.split() if c and c != "hidden"]
                    m_id = re.search(r"\bid\s*=\s*[\"']([^\"']+)[\"']", attrs_s, flags=re.I)
                    el_id = m_id.group(1) if m_id else ""
                    matched_rule = False
                    if el_id and re.search(rf"#{re.escape(el_id)}\.hidden\b", styles_blob):
                        matched_rule = True
                    for ct in cls_tokens:
                        if re.search(rf"\.{re.escape(ct)}\.hidden\b", styles_blob):
                            matched_rule = True
                    if not matched_rule:
                        tag_lbl = f"#{el_id}" if el_id else f".{cls_tokens[0]}" if cls_tokens else "element"
                        errors.append(
                            f"CSS bug: {tag_lbl} uses class 'hidden' without a matching .hidden CSS rule (overlay stays stuck visible)"
                        )
                        break
        if re.search(r"//\s*TODO\b|/\*\s*TODO\b", text, flags=re.I):
            bonus -= 0.3

    return len(errors) == 0, errors, bonus
_TITLE_PROMPT_RE = re.compile(
    r"(generate a (short |concise )?title|summarize this conversation|title for this chat|4 words or fewer)",
    re.I,
)


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and isinstance(p.get("text"), str):
                parts.append(p["text"])
        return "\n".join(parts)
    return ""


def _image_parts_of(content: Any) -> list[dict[str, Any]]:
    if not isinstance(content, list):
        return []
    out: list[dict[str, Any]] = []
    for p in content:
        if isinstance(p, dict) and p.get("type") in ("image_url", "input_image", "image"):
            out.append(dict(p))
    return out


def _messages_have_images(messages: list[dict[str, Any]]) -> bool:
    return any(_image_parts_of(m.get("content")) for m in messages)


def _last_user_image_parts(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return _image_parts_of(msg.get("content"))
    return []


def _replace_text_preserving_images(content: Any, new_text: str) -> Any:
    imgs = _image_parts_of(content)
    if not imgs:
        return new_text
    return [{"type": "text", "text": new_text}, *imgs]


def _last_user_text(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            return _text_of(msg.get("content"))
    return ""


def _last_tool_name(messages: list[dict[str, Any]]) -> str:
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if msg.get("role") == "tool":
            if msg.get("name"):
                return str(msg["name"])
            tc_id = msg.get("tool_call_id")
            if tc_id:
                for prev in reversed(messages[:i]):
                    if prev.get("role") == "assistant" and prev.get("tool_calls"):
                        for tc in prev["tool_calls"]:
                            if tc.get("id") == tc_id:
                                return str((tc.get("function") or {}).get("name") or "")
            return ""
        if msg.get("role") == "user":
            break
    return ""


_READ_ONLY_BASH_PREFIX_RE = re.compile(
    r"^\s*(?:cd|ls|cat|head|tail|sed\s+-n|grep|egrep|fgrep|rg|find|wc|pwd|tree|stat|file|which|echo|git\s+(?:status|diff|log|show|branch))\b",
    re.I,
)
_BASH_WRITE_OR_EXEC_RE = re.compile(
    r"(>>?|<<|\b(?:tee|rm|mv|cp|chmod|chown|mkdir|touch|python3?|node|pytest|npm|npx|pnpm|yarn|cargo|swiftc|make|gcc|clang|curl|wget|git\s+(?:add|commit|push|reset|checkout|rebase))\b|sed\s+-i)",
    re.I,
)
_DEVNULL_REDIR_RE = re.compile(r"\b[12]?>\s*/dev/null\b")


def _last_tool_command(messages: list[dict[str, Any]]) -> str:
    """Return the shell command string from the assistant tool_call matching the latest tool result."""
    for i in range(len(messages) - 1, -1, -1):
        msg = messages[i]
        if msg.get("role") == "tool":
            tc_id = msg.get("tool_call_id")
            for prev in reversed(messages[:i]):
                if prev.get("role") == "assistant" and prev.get("tool_calls"):
                    tcs = prev["tool_calls"]
                    target = next((tc for tc in tcs if tc_id and tc.get("id") == tc_id), tcs[-1] if tcs else None)
                    if isinstance(target, dict):
                        raw_args = (target.get("function") or {}).get("arguments") or ""
                        try:
                            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                            if isinstance(parsed, dict):
                                return str(parsed.get("command") or parsed.get("cmd") or "").strip()
                        except Exception:
                            return str(raw_args)
                    break
            return ""
        if msg.get("role") == "user":
            break
    return ""


def _is_read_only_bash(cmd: str) -> bool:
    cleaned = _DEVNULL_REDIR_RE.sub("", cmd or "").strip()
    if not cleaned or _BASH_WRITE_OR_EXEC_RE.search(cleaned):
        return False
    # Check each chained sub-command separated by &&, ;, or |
    parts = [p.strip() for p in re.split(r"&&|;|\|", cleaned) if p.strip()]
    return bool(parts) and all(_READ_ONLY_BASH_PREFIX_RE.search(p) for p in parts)


@dataclass(frozen=True)
class RouteDecision:
    tier: str  # "fast" | "tool_swarm" | "apex_deep"
    lanes: int
    reason: str
    problem_kind: str = "general"  # "python" | "js" | "json" | "patch" | "general"
    route_mode: str = ""  # "" | "fast_direct" | "hybrid_cascade" | "strong_direct"
    use_fast_wave1a: bool | None = None  # None=default hybrid; False=skip fast draft Wave 1A


_QUANT_REASONING_RE = re.compile(
    r"(\\boxed|\\frac|\\sum|\\prod|\b(integer|remainder|modulo|divisible|probability|expected value|"
    r"polynomial|triangle|circle|prime|combinator|permut|sum of all|find the value|compute|calculate|"
    r"how many|equation|derivative|integral|matrix|eigenvalue|determinant|real numbers|positive integers|"
    r"calcula(?:r)?|probabilidad|ecuaci[oó]n|derivada|matriz|combinatoria|porcentaje|inter[eé]s\s+compuesto|"
    r"desviaci[oó]n\s+est[aá]ndar|standard\s+deviation|regresi[oó]n|regression|correlaci[oó]n|correlation|"
    r"varianza|variance|mediana|median|percentil|percentile|cagr|npv|irr|roi|van|tir|tasa\s+de\s+crecimiento)\b)",
    re.I,
)

_CREATIVE_OR_STYLE_PROSE_RE = re.compile(
    r"\b(?:cuento|relato|poema|poes[ií]a|novela|guion|ensayo|carta|correo|email|discurso|copywriting|eslogan|"
    r"redacta(?:me|r)?|reescribe|corrige\s+el\s+estilo|mejora\s+la\s+redacci[oó]n|traduce\s+al|tono\s+(?:formal|cercano|persuasivo|literario)|"
    r"historia\s+corta|di[aá]logo\s+teatral)\b",
    re.I,
)

_ALGO_OR_PROOF_HINT_RE = re.compile(
    r"\b(?:algorithm|complexity|big-?o|proof|prove|theorem|lemma|invariant|induction|recurrence|"
    r"algoritmo|complejidad|demuestra|demostraci[oó]n|teorema|lema|invariante|inducci[oó]n)\b",
    re.I,
)

VISION_ANGLES: tuple[str, ...] = (
    "Visual Axis 1 — Literal Extraction & OCR: transcribe visible labels, text, numbers, axes, and exact elements faithfully before interpreting.",
    "Visual Axis 2 — Spatial Layout & Relationships: verify hierarchy, alignment, connections, proportions, and visual structure.",
    "Visual Axis 3 — Quantitative & Detail Audit: double-check counts, measurements, legends, trends, and small visual details that are easy to misread.",
    "Visual Axis 4 — Contextual Synthesis: integrate the visual evidence into a clear, directly useful answer addressing the user's exact question.",
)

GENERAL_ANALYTICAL_ANGLES: tuple[str, ...] = (
    "Perspective 1 — First-Principles Clarity & Structure: explain core mechanisms directly, organize logically, and satisfy every explicit user constraint.",
    "Perspective 2 — Edge Cases, Counter-Examples & Risks: challenge hidden assumptions, identify caveats, failure modes, and subtle nuances.",
    "Perspective 3 — Concrete Trade-offs & Practicality: compare alternatives with concrete examples, operational implications, and actionable detail.",
    "Perspective 4 — Completeness & Precision Audit: verify terminology, consistency, tone, and ensure no part of the request is overlooked.",
)


def should_skip_english_pivot(text: str) -> bool:
    """Skip ES->EN->ES round-trip for creative/editorial/style-sensitive non-English prose."""
    t = (text or "").strip()
    if not t:
        return True
    if _WEB_APP_RE.search(t) or _SVG_RE.search(t) or _QUANT_REASONING_RE.search(t):
        return False
    return bool(_CREATIVE_OR_STYLE_PROSE_RE.search(t))


def select_general_angles(
    prompt: str,
    *,
    has_images: bool = False,
    algo_angles: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Choose domain-appropriate parallel reasoning angles for `problem_kind == "general"`."""
    if has_images:
        return VISION_ANGLES
    if algo_angles and (_looks_quantitative_reasoning(prompt) or _ALGO_OR_PROOF_HINT_RE.search(prompt or "")):
        return algo_angles
    return GENERAL_ANALYTICAL_ANGLES


_RUN_PYTHON_TOOL: dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "run_python",
        "description": "Execute a self-contained Python 3 standard-library script (math, fractions, itertools, decimal, cmath, etc.) inside an isolated 8-second CPU sandbox and inspect stdout/stderr.",
        "parameters": {
            "type": "object",
            "properties": {
                "code": {
                    "type": "string",
                    "description": "Complete executable Python 3 standard-library code that prints computed values.",
                }
            },
            "required": ["code"],
        },
    },
}


def _looks_quantitative_reasoning(prompt: str) -> bool:
    """Detect quantitative math/logic/exact-calculation prompts where a Python stdlib sandbox check adds ground truth."""
    return bool(_QUANT_REASONING_RE.search(prompt or ""))


def _extract_reasoning_text(choice: dict[str, Any]) -> str:
    msg = (choice or {}).get("message") or {}
    return str(msg.get("reasoning_content") or msg.get("reasoning") or "").strip()


def _add_swarm_usage(aggregate: dict[str, int], sample: dict[str, int]) -> None:
    """Expose one lane's context size and track collective compute separately."""
    prompt = int(sample.get("prompt_tokens") or 0)
    completion = int(sample.get("completion_tokens") or 0)
    aggregate["prompt_tokens"] = max(aggregate["prompt_tokens"], prompt)
    aggregate["completion_tokens"] = max(aggregate["completion_tokens"], completion)
    aggregate["total_tokens"] = aggregate["prompt_tokens"] + aggregate["completion_tokens"]
    aggregate["swarm_total_tokens"] = aggregate.get("swarm_total_tokens", 0) + int(
        sample.get("swarm_total_tokens") or sample.get("total_tokens") or (prompt + completion)
    )


def _extract_canonical_answer(text: str) -> str | None:
    """Extract a canonical short final answer for lossless Stage-A consensus checks (math, MCQ, exact values)."""
    clean = (text or "").strip()
    if not clean:
        return None
    for close in ("</ifm|think>", "</think>"):
        if close in clean:
            clean = clean.rsplit(close, 1)[1].strip()
    # 1. Last \boxed{...}
    idx = clean.rfind(r"\boxed{")
    if idx >= 0:
        i = idx + len(r"\boxed{")
        depth = 1
        buf = []
        while i < len(clean) and depth > 0:
            ch = clean[i]
            if ch == "{":
                depth += 1
                buf.append(ch)
            elif ch == "}":
                depth -= 1
                if depth > 0:
                    buf.append(ch)
            else:
                buf.append(ch)
            i += 1
        val = re.sub(r"\s+", "", "".join(buf)).strip().lower()
        if val:
            return f"boxed:{val}"
    # 2. Explicit `Answer: (X)` / `Final Answer: ...`
    m = re.findall(r"(?:final\s+)?answer\s*(?:is|:)\s*\**\(?([A-Ja-j0-9._/-]{1,24})\)?\**", clean, re.I)
    if m:
        return f"ans:{m[-1].strip().lower()}"
    # 3. Very short direct factual reply (not long prose/code)
    if len(clean) <= 100 and "```" not in clean and "\n\n" not in clean:
        return "short:" + re.sub(r"\s+", " ", clean).strip().lower()
    return None


def resolve_compute_profile(body: dict[str, Any], *, eco_mode: bool = False) -> dict[str, Any]:
    """Universal Test-Time Compute profile driven by `model`, `reasoning_effort`, `apex_compute`, or `eco_mode`.

    Scales PlanSearch depth, parallel lane count, per-lane reasoning effort, token caps, and monotonic polish
    uniformly across SVG, Web-App, General, and Code modes without any task-specific logic.
    """
    req_model = str(body.get("model") or MODEL_AUTO).strip().rsplit("/", 1)[-1]
    effort = str(body.get("reasoning_effort") or "").strip().lower()
    explicit = str(body.get("apex_compute") or "").strip().lower()
    eco = bool(eco_mode or body.get("apex_eco"))

    if explicit in ("balanced", "deep", "ultra"):
        level = explicit
    elif effort in ("xhigh", "max"):
        level = "ultra"
    elif effort == "high" or req_model == MODEL_MAX:
        level = "deep"
    else:
        level = "balanced"

    if level == "ultra":
        prof = {
            "level": "ultra",
            "eco": eco,
            "plan_lanes": 4,
            "plan_effort": "medium",
            "plan_web_app": True,
            "svg_lanes": 4,
            "svg_efforts": ("low", "medium", "medium", "high"),
            "web_lanes": 4,
            "web_efforts": ("low", "medium", "medium", "high"),
            "web_thinking_budgets": (1536, 2048, 3072, 4096),
            "web_grace_sec": 150.0,
            "polish_threshold": 9,
            "monotonic_visual_check": True,
            "general_lanes": 6,
            "general_efforts": ("high", "high", "xhigh", "high", "xhigh", "high"),
            "general_fast_max_tok": 16384,
            "synth_effort": "xhigh",
            "synth_thinking_budget": 6144,
            "swarm_lanes": 20,
            "swarm_max_tok_cap": 32768,
            "max_tok_exec": 32768,
        }
    elif level == "deep":
        prof = {
            "level": "deep",
            "eco": eco,
            "plan_lanes": 3,
            "plan_effort": "low",
            "plan_web_app": True,
            "svg_lanes": 4,
            "svg_efforts": ("minimal", "low", "medium", "medium"),
            "web_lanes": 4,
            "web_efforts": ("low", "medium", "medium", "high"),
            "web_thinking_budgets": (1024, 1536, 2048, 3072),
            "web_grace_sec": 90.0,
            "polish_threshold": 9,
            "monotonic_visual_check": True,
            "general_lanes": 5,
            "general_efforts": ("medium", "high", "high", "medium", "high"),
            "general_fast_max_tok": 12288,
            "synth_effort": "high",
            "synth_thinking_budget": 4096,
            "swarm_lanes": 12,
            "swarm_max_tok_cap": 20480,
            "max_tok_exec": 24576,
        }
    else:
        prof = {
            "level": "balanced",
            "eco": eco,
            "plan_lanes": 3,
            "plan_effort": "minimal",
            "plan_web_app": False,
            "svg_lanes": 3,
            "svg_efforts": ("none", "minimal", "minimal"),
            "web_lanes": 3,
            "web_efforts": ("minimal", "low", "low"),
            "web_thinking_budgets": (256, 384, 512),
            "web_grace_sec": 25.0,
            "polish_threshold": 8,
            "monotonic_visual_check": False,
            "general_lanes": 4,
            "general_efforts": ("medium", "medium", "high", "medium"),
            "general_fast_max_tok": 8192,
            "synth_effort": "high",
            "synth_thinking_budget": 2048,
            "swarm_lanes": 8,
            "swarm_max_tok_cap": 12288,
            "max_tok_exec": 16384,
        }

    if eco:
        prof["plan_lanes"] = min(prof["plan_lanes"], 2)
        prof["general_lanes"] = min(prof["general_lanes"], 3)
        prof["general_fast_max_tok"] = min(prof["general_fast_max_tok"], 8192)
        prof["swarm_lanes"] = min(prof["swarm_lanes"], 6)
        prof["swarm_max_tok_cap"] = min(prof["swarm_max_tok_cap"], 12288)
        prof["max_tok_exec"] = min(prof["max_tok_exec"], 16384)
    return prof


def is_research_prompt(text: str, body: dict[str, Any] | None = None) -> bool:
    """Detect explicit or natural-language Deep Research requests (ES/EN)."""
    if isinstance(body, dict) and str(body.get("apex_mode") or "").strip().lower() == "research":
        return True
    return bool(_RESEARCH_RE.search(text or ""))


def is_research_tool_session(messages: list[dict[str, Any]], tools: list[dict[str, Any]]) -> bool:
    """Return True when a tool-using harness session is performing deep research or read-only investigation."""
    last_user = _last_user_text(messages).strip()
    if is_research_prompt(last_user):
        return True
    if not tools:
        return False
    tool_names: list[str] = []
    for t in tools:
        fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            tool_names.append(fn["name"].lower())
    has_research_tool = any(any(h in nm for h in _RESEARCH_TOOL_HINTS) for nm in tool_names)
    has_write_tool = any(any(w in nm for w in ("write", "edit", "patch", "replace", "create", "apply")) for nm in tool_names)
    return has_research_tool and not has_write_tool


def _maybe_inject_antiloop_nudge(body: dict[str, Any]) -> dict[str, Any]:
    """Detect repetitive read-only inspection loops in coding harnesses (OMP/Pi/OpenCode) and nudge cleanly."""
    tools = body.get("tools") or []
    messages = body.get("messages") or []
    if not tools or not messages or messages[-1].get("role") != "tool":
        return body
    research_mode = is_research_tool_session(messages, tools)
    tool_names = [
        str(((t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t) or {}).get("name") or "").lower()
        for t in tools
        if isinstance(t, dict)
    ]
    has_write_tools = any(any(w in nm for w in ("write", "edit", "patch", "replace", "create", "apply")) for nm in tool_names)
    # Gather recent assistant tool calls since the last user message
    recent_calls: list[tuple[str, str]] = []
    for m in reversed(messages[:-1]):
        role = m.get("role")
        if role == "user":
            break
        if role == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
                nm = str(fn.get("name") or "").lower()
                args = str(fn.get("arguments") or "")
                recent_calls.append((nm, args))
    if len(recent_calls) < 6:
        return body
    window = recent_calls[:8]
    # Abort if any recent call was a write/edit/patch (agent is making forward progress)
    for nm, args in window:
        if any(w in nm for w in ("write", "edit", "patch", "replace", "create")):
            return body
        if nm in ("bash", "shell", "exec") and not _is_read_only_bash(args) and not any(
            k in args.lower() for k in ("sed -n", "grep ", "cat ", "head ", "tail ", "ls ")
        ):
            return body
    sigs = [f"{nm}:{re.sub(r'\\s+', ' ', args).strip()[:160]}" for nm, args in window]
    has_dup = len(set(sigs)) < len(sigs)
    web_thrash = sum(1 for nm, _ in recent_calls if nm in ("webfetch", "websearch", "web_search", "fetch_url")) >= 6
    # In deep research or read-only audit sessions, exploring distinct sources is normal up to a cap,
    # but runaway webfetch/websearch loops (>=6 calls) or repeated identical calls must be nudged to conclude!
    if (research_mode or not has_write_tools) and not has_dup and not web_thrash:
        return body
    if not has_dup and not web_thrash and len(recent_calls) < 10:
        return body
    new_body = dict(body)
    new_msgs = [dict(m) for m in messages]
    last_m = dict(new_msgs[-1])
    if web_thrash:
        nudge = (
            "\n\n[Efficiency note: You have already executed 6+ websearch/webfetch calls in this turn. "
            "STOP calling websearch/webfetch immediately. If `apex_synthesize_artifact` already saved your report, "
            "finish and deliver a concise summary to the user now; otherwise synthesize directly from the grounded evidence you have.]"
        )
    elif research_mode or not has_write_tools:
        nudge = (
            "\n\n[Efficiency note: You have repeated identical read/search calls. "
            "Do NOT repeat the same query again — either explore a new source/angle or synthesize your verified findings now.]"
        )
    else:
        nudge = (
            "\n\n[Efficiency note: You have run multiple consecutive read-only inspections without modifying files. "
            "Do NOT re-read the same lines again — either apply your concrete edit now, or if the work is already complete "
            "and verified, finish and present your concise final summary to the user.]"
        )
    last_c = last_m.get("content")
    if isinstance(last_c, str) and "[Efficiency note:" not in last_c:
        last_m["content"] = last_c + nudge
        new_msgs[-1] = last_m
        new_body["messages"] = new_msgs
        return new_body
    return body


def detect_death_spiral(messages: list[dict[str, Any]]) -> tuple[bool, int, str]:
    """Detect consecutive failing tool results (>=2) within the current user turn (Death-Spiral).

    Returns (is_spiral, consecutive_error_streak, last_error_excerpt).
    """
    if not messages or messages[-1].get("role") != "tool":
        return False, 0, ""
    streak = 0
    last_excerpt = ""
    for m in reversed(messages):
        role = m.get("role")
        if role == "user":
            break
        if role != "tool":
            continue
        txt = _text_of(m.get("content"))
        if _ERROR_RE.search(txt):
            streak += 1
            if not last_excerpt:
                err_lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
                last_excerpt = " | ".join(err_lines[-3:])[:260]
        else:
            break
    return streak >= 2, streak, last_excerpt


def _inject_death_spiral_backtrack(body: dict[str, Any], streak: int, excerpt: str) -> dict[str, Any]:
    """Return a shallow-copied request body with a clean-context backtracking directive appended."""
    msgs = list(body.get("messages") or [])
    if not msgs:
        return body
    directive = (
        f"[ApexSwarm Death-Spiral Rescue · {streak} consecutive tool failures detected]\n"
        "STOP repeating the previous failing edit or command. Step back, re-read the exact error from first principles, "
        "verify your root-cause hypothesis, and choose a fundamentally different fix or targeted inspection."
    )
    if excerpt:
        directive += f"\nLatest failure: {excerpt}"
    msgs.append({"role": "user", "content": directive})
    out = dict(body)
    out["messages"] = msgs
    return out


def classify_turn(
    body: dict[str, Any],
    *,
    default_deep_lanes: int = 20,
    default_tool_lanes: int = 6,
) -> RouteDecision:
    """Compute-optimal turn router (Snell et al.) for coding harnesses (OpenCode, Pi, omp)."""
    req_model = str(body.get("model") or MODEL_AUTO).strip()
    if "/" in req_model:
        req_model = req_model.rsplit("/", 1)[-1]
    messages = body.get("messages") or []
    tools = body.get("tools") or []
    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
    last_user_raw = _last_user_text(messages).strip()
    try:
        from inkling_lab.document_parser import strip_attached_documents as _strip_docs  # noqa: PLC0415
        last_user = _strip_docs(last_user_raw) or last_user_raw
    except Exception:
        last_user = last_user_raw
    sys_text = "\n".join(_text_of(m.get("content")) for m in messages if m.get("role") in ("system", "developer"))
    effort = str(body.get("reasoning_effort") or "").strip().lower()

    # Detect problem kind for Tier 2 ApexSwarm
    combined_contract = sys_text + "\n" + last_user
    has_images = _messages_have_images(messages)
    _patch_sw_on = os.environ.get("APEX_PATCH_SWARM", "1").strip().lower() not in ("0", "false", "no")
    _is_patch_turn = "<<<<<<< SEARCH" in combined_contract or "SEARCH/REPLACE" in combined_contract
    if not _is_patch_turn and _patch_sw_on:
        _is_patch_turn = bool(
            re.search(
                r"(?:output|return|produce|emit|provide|generate)\s+(?:only\s+)?(?:a\s+)?(?:valid\s+|strict\s+|standard\s+)?unified\s+diff\b",
                combined_contract,
                re.I,
            )
        ) or ("--- a/" in combined_contract and "+++ b/" in combined_contract and "@@" in combined_contract)
        if not _is_patch_turn:
            try:
                _sc_dir = str(Path(__file__).resolve().parents[1] / "scripts")
                if _sc_dir not in sys.path:
                    sys.path.insert(0, _sc_dir)
                import apex_patch_swarm as _aps
                _is_patch_turn = bool(_aps.detect_patch_request(last_user, sys_text).is_patch)
            except Exception:
                pass
    if _is_patch_turn:
        p_kind = "patch"
    elif is_research_prompt(last_user, body) and "[Active Studio Artifact" not in last_user:
        p_kind = "research"
    elif _SVG_RE.search(last_user) and not _WEB_APP_RE.search(last_user):
        p_kind = "svg"
    elif (
        _WEB_APP_RE.search(last_user)
        or ("[Active Studio Artifact" in last_user and ("HTML5" in last_user or "SVG" in last_user or "```html" in last_user.lower()))
    ) and not re.search(r"\bpython\b", last_user, re.I):
        p_kind = "web_app"
    elif re.search(
        r"(?:return|output|emit|respond\s+with)\s+only\s+(?:a\s+)?(?:valid\s+|single\s+)?json\b",
        combined_contract,
        re.I,
    ) and not re.search(
        r"(?:(?:return|output|emit)\s+only\s+(?:valid\s+|self-contained\s+)?(?:python|javascript|js)\b|\b(?:jsonl|ndjson|json\s+lines)\b)",
        combined_contract,
        re.I,
    ):
        p_kind = "json"
    elif (
        re.search(r"\b(javascript|node\.js)\b", combined_contract, re.I)
        and not re.search(r"\btypescript\b", last_user, re.I)
        and re.search(r"(return only|implement|function|module|code)", combined_contract, re.I)
    ):
        p_kind = "js"
    elif re.search(r"\bpython\b", combined_contract, re.I) and re.search(
        r"(return only|implement|def |class |algorithm|code)", combined_contract, re.I
    ):
        p_kind = "python"
    elif re.search(
        r"(return only .*json|give\s*\{|return\s*\{|json object|"
        r"(?:return|output|produce|emit|answer\s+with|devuelve|entrega|responde\s+con)\s+"
        r"(?:only\s+|solo\s+|s[oó]lo\s+)?(?:a\s+|an\s+|un\s+|una\s+)?"
        r"(?:compact\s+|valid\s+|sorted\s+)?(?:json\s+(?:array|list|only)|(?:array|lista|arreglo|objeto)\s+json)|"
        r"\barray\s+json\b|\blista\s+json\b|\bjson\s+array\b)",
        combined_contract,
        re.I,
    ) and not re.search(
        r"\b(?:python|javascript|typescript|html|svg|unified\s+diff|git\s+patch|markdown\s+table|tabla\s+markdown|jsonl|ndjson|json\s+lines|csv|sql\s+insert)\b",
        last_user,
        re.I,
    ):
        p_kind = "json"
    elif (
        _IMAGE_GEN_RE.search(last_user)
        and not re.search(r"\b(python|javascript|typescript|c[oó]digo|code|funci[oó]n|html|css|svg|three\.?js|webgl|interactiv[oa]?|escena\s+(?:[\w-]+\s+){0,2}3d|3d\s+(?:[\w-]+\s+){0,2}(?:scene|escena|diorama|world|mundo))\b", last_user, re.I)
        and (not has_images or last_user.lower().startswith(("/image", "/imagen", "/img")))
    ):
        p_kind = "image_gen"
    else:
        p_kind = "general"

    # Explicit model or user slash-tag overrides
    if req_model == MODEL_FAST or last_user.lower().startswith("/fast "):
        return RouteDecision("fast", 1, "explicit_fast_model_or_tag", p_kind)
    if last_user.lower().startswith(("/research ", "/investiga ")) or str(body.get("apex_mode") or "").strip().lower() == "research":
        if tools:
            return RouteDecision("tool_swarm", min(8, max(4, default_tool_lanes)), "explicit_research_with_tools", "research")
        return RouteDecision("apex_deep", min(default_deep_lanes, 8), "explicit_research_tag", "research")
    if last_user.lower().startswith(("/apex ", "/swarm ")) or req_model == MODEL_MAX:
        if tools:
            return RouteDecision("tool_swarm", min(12, max(6, default_tool_lanes + 2)), "explicit_max_with_tools", p_kind)
        return RouteDecision("apex_deep", default_deep_lanes, "explicit_max_deep", p_kind)

    if p_kind == "image_gen" and not tools:
        return RouteDecision("apex_deep", 1, "image_gen_turn", "image_gen")

    # Utility / title / micro turns -> always fast 1-lane!
    if max_tokens <= 256 or _TITLE_PROMPT_RE.search(last_user) or _TITLE_PROMPT_RE.search(sys_text[:600]):
        return RouteDecision("fast", 1, "utility_or_micro_turn", p_kind)
    if effort in ("none", "off", "minimal"):
        return RouteDecision("fast", 1, "low_effort_passthrough", p_kind)

    # Tool-using agentic turns (OpenCode 2, Pi, omp)
    if tools:
        last_role = messages[-1].get("role") if messages else ""
        is_oc_reminder_after_tool = (
            last_role == "user"
            and len(messages) >= 2
            and messages[-2].get("role") == "tool"
            and "<system-reminder>" in _text_of(messages[-1].get("content"))
        )
        if last_role == "tool" or is_oc_reminder_after_tool:
            tool_msg = messages[-2] if is_oc_reminder_after_tool else messages[-1]
            tool_out = _text_of(tool_msg.get("content"))
            tool_name = _last_tool_name(messages).lower()
            # Active Pre-Submit Takeover Continuity (Lab v6.6): if an adversarial verification command
            # triggered by Pre-Submit returns rc=1, stay cleanly on Tier-0 for up to 3 follow-up turns
            # without triggering false death-spiral rescue.
            try:
                from inkling_lab import code_presubmit_gate as _cpg
                if _cpg.is_active_presubmit_takeover(messages, consume_turn=True):
                    return RouteDecision(
                        "fast",
                        1,
                        f"presubmit_takeover_followup:{tool_name or 'tool'}",
                        p_kind,
                    )
            except Exception:
                pass
            is_spiral, err_streak, _ = detect_death_spiral(messages)
            if is_spiral:
                rescue_lanes = max(3, min(default_tool_lanes, 6))
                return RouteDecision(
                    "tool_swarm",
                    rescue_lanes,
                    f"death_spiral_rescue:{tool_name or 'tool'}:x{err_streak}",
                    p_kind,
                )
            _read_only_tools = ("read", "view", "cat", "grep", "rg", "glob", "ls", "list", "find")
            if any(rt == tool_name or tool_name.endswith(f"_{rt}") for rt in _read_only_tools):
                has_err = bool(re.match(r"^\s*(?:error\b|enoent\b|permission denied|no such file)", tool_out, re.I))
            else:
                has_err = bool(_ERROR_RE.search(tool_out))
            _has_shell_tool = any(
                any(
                    h in str(((t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t) or {}).get("name", "")).lower()
                    for h in ("run_command", "bash", "shell", "exec", "terminal", "run_tests")
                )
                for t in tools
                if isinstance(t, dict)
            )
            _shell_fast_err_on = (
                os.environ.get("APEX_SHELL_FAST_FIRST_ERR", "1").strip().lower() not in ("0", "false", "no", "off")
            )
            if has_err:
                # In a live shell harness, a single first test/build failure (err_streak <= 1) is normal bug
                # reproduction (running pytest/make to see the error). Use crisp 1-lane primary Inkling (~2-4s)
                # and reserve multi-lane tool_swarm strictly for repeated failures (err_streak >= 2 death spiral)
                # or edit_file/write_file schema/match failures!
                _is_shell_cmd_tool = any(h in tool_name for h in ("run_command", "bash", "shell", "exec", "terminal", "run_tests"))
                if _shell_fast_err_on and _has_shell_tool and _is_shell_cmd_tool and err_streak <= 1:
                    return RouteDecision("fast", 1, f"shell_first_error_fast:{tool_name}", p_kind)
                return RouteDecision("tool_swarm", default_tool_lanes, f"tool_error_recovery:{tool_name}", p_kind)
            _has_edit_tools = any(
                any(
                    w in str(((t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t) or {}).get("name", "")).lower()
                    for w in ("edit", "patch", "write", "replace")
                )
                for t in tools
                if isinstance(t, dict)
            )
            if (
                _has_edit_tools
                and (not (_shell_fast_err_on and _has_shell_tool))
                and any(rt == tool_name or tool_name.startswith(f"{rt}_") or tool_name.endswith(f"_{rt}") for rt in _read_only_tools)
                and len(tool_out) >= 120
                and re.search(
                    r"\b(pytest|unittest|failing\s+tests?|tests?\s+fail(?:ed|ing)?|traceback|assertionerror|test\s+suite|regression)\b",
                    last_user,
                    re.I,
                )
            ):
                return RouteDecision(
                    "tool_swarm",
                    max(3, min(default_tool_lanes, 4)),
                    f"bugfix_read_continuation:{tool_name or 'tool'}",
                    p_kind,
                )
            # Clean non-error tool continuations fly at Tier 0 fast (1L) so long multi-turn harness sessions stay
            # crisp (~2-5s/turn instead of 30-80s/turn). Reserve Tier 1 Tool-Swarm for initial task planning,
            # error/traceback recovery, and explicit `apex-swarm-max`!
            return RouteDecision("fast", 1, f"clean_tool_continuation:{tool_name or 'tool'}", p_kind)

        # User turn with tools: trivial short greeting/command -> fast; substantive task -> tool_swarm!
        if len(last_user) < 60 and not _HARD_PROMPT_RE.search(last_user):
            return RouteDecision("fast", 1, "short_user_turn_with_tools", p_kind)
        return RouteDecision("tool_swarm", default_tool_lanes, "substantive_tool_turn", p_kind)

    # Non-tool turns: visual Q&A without web_app -> fast by default, or deep parallel synthesis on high/max/ultra;
    # coding/web_app/svg -> full ApexSwarm!
    explicit_compute = str(body.get("apex_compute") or "").strip().lower()
    if has_images and p_kind not in ("web_app", "svg"):
        if req_model == MODEL_MAX or effort in ("high", "xhigh", "max") or explicit_compute in ("deep", "ultra"):
            return RouteDecision("apex_deep", min(default_deep_lanes, 6), "multimodal_deep_synthesis", "general")
        return RouteDecision("fast", 1, "multimodal_vision_turn", p_kind)
    if p_kind == "research":
        return RouteDecision("apex_deep", min(default_deep_lanes, 8), "deep_research_turn", "research")
    if p_kind in ("python", "js", "json", "patch", "web_app", "svg"):
        lanes_pick = min(default_deep_lanes, 6 if p_kind == "svg" else 8) if p_kind in ("web_app", "svg") else default_deep_lanes
        return RouteDecision("apex_deep", lanes_pick, f"executable_or_structured:{p_kind}", p_kind)
    if len(last_user) >= 160 or _HARD_PROMPT_RE.search(last_user):
        return RouteDecision("apex_deep", min(default_deep_lanes, 12), "complex_reasoning_turn", p_kind)
    return RouteDecision("fast", 1, "simple_conversational_turn", p_kind)


def _collect_read_files_from_messages(messages: list[dict[str, Any]] | None) -> dict[str, str]:
    """Extract file path -> content pairs from prior read_file/view tool responses in messages."""
    if not messages:
        return {}
    id_to_path: dict[str, str] = {}
    files: dict[str, str] = {}
    for m in messages:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                fn = tc.get("function") or {}
                fname = str(fn.get("name") or "").lower()
                if not any(rt in fname for rt in ("read", "view", "cat", "open")):
                    continue
                tc_id = str(tc.get("id") or "")
                raw_a = fn.get("arguments", "{}")
                try:
                    aobj = json.loads(raw_a) if isinstance(raw_a, str) else (raw_a if isinstance(raw_a, dict) else {})
                except Exception:
                    aobj = {}
                fpath = str(aobj.get("path") or aobj.get("file_path") or aobj.get("filePath") or aobj.get("target_file") or aobj.get("filename") or "").strip()
                if tc_id and fpath:
                    id_to_path[tc_id] = fpath
        elif role == "tool":
            tc_id = str(m.get("tool_call_id") or "")
            fpath = id_to_path.get(tc_id, "")
            content = _text_of(m.get("content"))
            if fpath and content:
                files[fpath] = content
                bname = Path(fpath).name
                if bname:
                    files.setdefault(bname, content)
    return files


def validate_tool_calls(
    tool_calls: list[dict[str, Any]],
    tools_spec: list[dict[str, Any]],
    *,
    messages: list[dict[str, Any]] | None = None,
) -> tuple[bool, list[str], float]:
    """Deterministic schema + syntax gate for candidate tool_calls from parallel swarm lanes.

    Returns (all_valid, diagnostics, quality_bonus).
    """
    spec_map: dict[str, dict[str, Any]] = {}
    for t in tools_spec:
        fn = t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t
        if isinstance(fn, dict) and isinstance(fn.get("name"), str):
            spec_map[fn["name"]] = fn

    if not tool_calls:
        return True, [], 0.0

    errors: list[str] = []
    bonus = 0.0
    for idx, tc in enumerate(tool_calls):
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict) or not isinstance(fn.get("name"), str):
            errors.append(f"tc[{idx}]: missing function.name")
            continue
        name = fn["name"]
        if spec_map and name not in spec_map:
            errors.append(f"tc[{idx}]: unknown tool '{name}'")
            continue
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                errors.append(f"tc[{idx}] ({name}): invalid JSON arguments ({exc.msg})")
                continue
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            errors.append(f"tc[{idx}] ({name}): arguments not object/string")
            continue
        if not isinstance(args, dict):
            errors.append(f"tc[{idx}] ({name}): parsed arguments is not a JSON object")
            continue

        params = (spec_map.get(name) or {}).get("parameters") or {}
        props = params.get("properties") or {}

        def _schema_allows_null(pdef: Any) -> bool:
            if not isinstance(pdef, dict):
                return False
            if pdef.get("nullable") is True:
                return True
            tval = pdef.get("type")
            if tval == "null" or (isinstance(tval, list) and "null" in tval):
                return True
            for comb in ("anyOf", "oneOf"):
                opts = pdef.get(comb)
                if isinstance(opts, list) and any(isinstance(o, dict) and o.get("type") == "null" for o in opts):
                    return True
            return False

        def _allowed_non_null_types(pdef: dict[str, Any]) -> set[str]:
            tval = pdef.get("type")
            out_t: set[str] = set()
            if isinstance(tval, str) and tval != "null":
                out_t.add(tval)
            elif isinstance(tval, list):
                out_t.update(x for x in tval if isinstance(x, str) and x != "null")
            if not out_t:
                for comb in ("anyOf", "oneOf"):
                    opts = pdef.get(comb)
                    if isinstance(opts, list):
                        for o in opts:
                            if isinstance(o, dict):
                                ot = o.get("type")
                                if isinstance(ot, str) and ot != "null":
                                    out_t.add(ot)
                                elif isinstance(ot, list):
                                    out_t.update(x for x in ot if isinstance(x, str) and x != "null")
            return out_t

        req_fields = params.get("required") or []
        for rf in req_fields:
            pdef_rf = props.get(rf)
            has_default = isinstance(pdef_rf, dict) and ("default" in pdef_rf)
            allows_null = _schema_allows_null(pdef_rf)
            if rf not in args:
                if not has_default:
                    errors.append(f"tc[{idx}] ({name}): missing required field '{rf}'")
            elif args[rf] is None:
                if not (allows_null or has_default):
                    errors.append(f"tc[{idx}] ({name}): missing required field '{rf}'")

        for k, v in args.items():
            pdef = props.get(k)
            if not isinstance(pdef, dict):
                continue
            if v is None:
                if not _schema_allows_null(pdef):
                    # If not required (already reported above if required), check non-null type mismatch
                    if k not in req_fields and _allowed_non_null_types(pdef):
                        errors.append(f"tc[{idx}] ({name}): field '{k}' does not allow null")
                continue
            allowed = _allowed_non_null_types(pdef)
            if not allowed:
                continue
            ok_type = (
                ("string" in allowed and isinstance(v, str))
                or ("integer" in allowed and isinstance(v, int) and not isinstance(v, bool))
                or ("number" in allowed and isinstance(v, (int, float)) and not isinstance(v, bool))
                or ("boolean" in allowed and isinstance(v, bool))
                or ("array" in allowed and isinstance(v, list))
                or ("object" in allowed and isinstance(v, dict))
            )
            if not ok_type:
                exp_lbl = next(iter(allowed)) if len(allowed) == 1 else "/".join(sorted(allowed))
                errors.append(f"tc[{idx}] ({name}): field '{k}' expected {exp_lbl}")

        # Bonus deterministic syntax check when a tool writes FULL Python, JSON, HTML, or JS files!
        # Exempt partial/hunk edit tools (edit_file, str_replace, patch_file, artifact_patch, etc.)
        name_l = name.lower()
        is_partial_edit = (
            any(tok in name_l for tok in ("edit", "patch", "replace", "diff", "hunk"))
            or any(k in args for k in ("old_str", "old_string", "old_text", "search", "edits", "diff", "patch"))
        )
        path_val = str(args.get("path") or args.get("file_path") or args.get("filePath") or args.get("target_file") or args.get("filename") or "")
        if is_partial_edit and messages:
            read_map = _collect_read_files_from_messages(messages)
            orig_src = read_map.get(path_val) or (read_map.get(Path(path_val).name) if path_val else None)
            old_txt = next(
                (args[k] for k in ("old_text", "old_str", "old_string", "search") if isinstance(args.get(k), str) and args.get(k)),
                None,
            )
            new_txt = next(
                (args[k] for k in ("new_text", "new_str", "new_string", "replace") if isinstance(args.get(k), str)),
                None,
            )
            if orig_src is not None and old_txt is not None:
                if old_txt not in orig_src:
                    errors.append(f"tc[{idx}] ({name}): old_text not found verbatim in '{path_val}'")
                elif new_txt is not None and path_val.endswith(".py"):
                    patched_src = orig_src.replace(old_txt, new_txt, 1)
                    try:
                        ast.parse(patched_src)
                        bonus += 0.6
                    except SyntaxError as exc:
                        errors.append(
                            f"tc[{idx}] ({name}): Python syntax error after edit in '{path_val}' line {exc.lineno}: {exc.msg}"
                        )
        content_val = None if is_partial_edit else args.get("content")
        if not is_partial_edit and content_val is None:
            for _ck in ("code", "text", "new_content"):
                if isinstance(args.get(_ck), str):
                    content_val = args.get(_ck)
                    break
        if isinstance(content_val, str) and content_val.strip():
            if path_val.endswith(".py"):
                try:
                    ast.parse(content_val)
                    bonus += 0.5
                except SyntaxError as exc:
                    errors.append(f"tc[{idx}] ({name}): Python syntax error in '{path_val}' line {exc.lineno}: {exc.msg}")
            elif path_val.lower().endswith((".html", ".htm", ".js", ".mjs", ".cjs")):
                web_ok, web_errs, web_bonus = validate_web_artifact(content_val, path_hint=path_val)
                if not web_ok:
                    for we in web_errs:
                        errors.append(f"tc[{idx}] ({name}): {we} in '{path_val}'")
                else:
                    bonus += web_bonus
            else:
                c_ok, c_errs, c_bonus = tool_opt.validate_code_tool_args(name, args)
                if not c_ok:
                    for ce in c_errs:
                        errors.append(f"tc[{idx}] ({name}): {ce}")
                else:
                    bonus += c_bonus

    return len(errors) == 0, errors, bonus


def _candidate_signature(msg: dict[str, Any]) -> str:
    """Canonical behavioral signature for clustering parallel tool/text candidates."""
    tcs = msg.get("tool_calls") or []
    if tcs:
        sig_items = []
        for tc in tcs:
            fn = tc.get("function") or {}
            name = fn.get("name", "")
            raw_args = fn.get("arguments", "{}")
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                canon_args = json.dumps(args, sort_keys=True, ensure_ascii=False)
            except Exception:
                canon_args = str(raw_args)
            sig_items.append(f"{name}({canon_args})")
        return "TOOLS:" + "|".join(sig_items)
    txt = (msg.get("content") or "").strip()
    return "TEXT:" + re.sub(r"\s+", " ", txt)[:240]
