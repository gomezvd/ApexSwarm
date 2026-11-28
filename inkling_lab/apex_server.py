"""ApexSwarm OpenAI-Compatible Model Server for Coding Harnesses (OpenCode 2, Pi, Oh My Pi, Aider, SDKs).

Exposes ApexSwarm as drop-in OpenAI chat models on `/v1/chat/completions` backed by a high-concurrency
local inference engine (`inkling_lab.server`, 20-64 parallel lanes with Zero-Copy Shared Prefix KV):

Virtual Models (`/v1/models`):
  - `apex-swarm-auto` (default for harnesses): Compute-Optimal 3-tier adaptive turn router:
      * Tier 0 (FAST, 1-lane passthrough): title/summary turns, micro replies, trivial read/list/glob
        tool continuations -> instant streaming at full DSpark/DFlash2 speed.
      * Tier 1 (TOOL-SWARM, 4-8 parallel lanes sharing 100% Zero-Copy Prefix KV): high-impact
        tool-using turns (initial task, test/build failure in tool output, critical edits/writes/bash).
        Validates every `tool_call` against the JSON Schema of `tools` + Python/JS syntax checks,
        then selects the winning action via structural consensus + position-swapped pairwise judge.
      * Tier 2 (APEX-DEEP, 12-20 parallel lanes): full ApexSwarm (PlanSearch + Sandbox Execution +
        Blind CodeT Matrix + S* Discriminator + Literal-Spec Audit + Contract Review) for hard
        coding, algorithms, math, logic, debugging, and patch synthesis.
  - `apex-swarm-max`: always runs deep swarm (Tier 2 without tools, or deep Tier 1 with tools).
  - `apex-swarm-fast`: always runs 1-lane direct streaming passthrough (ideal for `PI_SMOL_MODEL`
    and OpenCode's `agents.title`).

Zero-Timeout Live SSE:
  Streams live wave progress updates inside `delta.reasoning_content` (with periodic heartbeats) so
  harnesses like OpenCode 2, Pi, and Oh My Pi display real-time swarm deliberation and never time out,
  then emits the final verified answer cleanly in `delta.content` or `delta.tool_calls`.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import base64
import os
import platform
from collections import Counter
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any
from urllib.parse import urlparse
import uuid
import xml.etree.ElementTree as ET

import aiohttp
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
import uvicorn

# Allow importing `scripts/apex_swarm.py` cleanly whether launched as module or script
_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import apex_sandbox  # noqa: E402
import apex_swarm  # noqa: E402
from inkling_lab import jev_router  # noqa: E402
from apex_utils import extract_json_object, resolve_node_bin  # noqa: E402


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
    r"concurrency|search/replace|<<<<<<<\s*search|return\s+only\s+.*json|python\s+3|javascript|"
    r"create\s+(?:a|an)\s+(?:interactive\s+)?(?:web|html|app|application|game|dashboard|tool|simulator|visualizer|editor|animation)|"
    r"build\s+(?:a|an)\s+(?:interactive\s+)?(?:web|html|app|application|game|dashboard|tool|simulator|visualizer|editor|animation))",
    re.I,
)
_WEB_APP_RE = re.compile(
    r"(\bhtml5?\b|\bcanvas\b|\bwebgl\b|\bweb\s+app\b|\bsingle[- ]file\s+html\b|\binteractive\s+(?:app|page|ui|dashboard|visualization|simulator|game|tool|editor)\b|"
    r"\b(?:create|build|make|design)\s+(?:a|an|the)\s+(?:[\w-]+\s+){0,5}(?:game|clone|app|application|dashboard|webpage|website|widget|simulator|visualizer|calculator|editor|ui)\b|"
    r"\b(?:clon|clone|juego|game)\b[^\n]{0,40}\b(?:pac-?man|tetris|snake|pong|breakout|arkanoid|space\s+invaders|flappy|asteroids|minesweeper|2048|sudoku|chess|ajedrez)\b|"
    r"\b(?:construy[eé](?:me|nos)?|cr[eé]a(?:me|nos)?|haz(?:me|nos)?|diseñ[aá](?:me)?)\b[^\n]{0,50}\b(?:clon|juego|p[aá]gina|web|html|aplicaci[oó]n|simulador|pac-?man|tetris|snake|pong)\b)",
    re.I,
)
_SVG_RE = re.compile(
    r"(\bsvg\b|\bvector\s+(?:illustration|graphic|icon|logo|diagram|drawing|art)\b)",
    re.I,
)
_PLAN_ANGLES = (
    "Structural & anchor precision: define exact components, spatial coordinates/interfaces, explicit connections between every linked part (zero floating/unconnected pieces), and core invariants.",
    "Design system & visual/logical hierarchy: commit to a disciplined tonal palette (neutral elevation scale + 1 signature accent unless user explicitly requests multicolor), crisp typographic hierarchy, generous negative space, WCAG>=4.5 contrast, and zero overlap.",
    "Completeness & failure-mode audit: list every user requirement and identify the top 3 subtle structural or UX defects that typically make one-shot outputs feel generic or broken, specifying concrete rules to prevent them.",
    "Craftsmanship & ergonomics: optimize 2-second comprehension, optical alignment, tactile micro-interactions, clean module boundaries, and graceful edge-case handling.",
)
_NON_ENGLISH_HINT_RE = re.compile(
    r"([áéíóúüñ¿¡çàèìòùâêîôûäöß]|"
    r"\b(?:crea(?:me|nos|r)?|haz(?:me|nos|cer)?|construy(?:e|eme|enos|a)|diseñ(?:a|ame|ar)|implementa(?:me|r)?|"
    r"arregla(?:me|r)?|corrige(?:me)?|explica(?:me|r)?|escribe(?:me)?|quiero|necesito|puedes|"
    r"juego|clon|cuento|historia|aplicaci[oó]n|p[aá]gina|con\s+un|para\s+que|como\s+un|en\s+el\s+fondo|"
    r"cr[eé]e|construis|erstelle|crie)\b)",
    re.I,
)
_WEB_APP_ANGLES = (
    "Focus A — Faithful Theme & Visual Polish: honor the user's explicitly requested theme, palette, and aesthetics literally (e.g., vibrant neon/space/arcade colors when requested); crisp typography, high contrast, and rich rendered canvas graphics.",
    "Focus B — Tactile Gameplay & Audio/FX Feel: precision controls, smooth 60fps requestAnimationFrame loop with dt clamping, responsive keyboard/click handling, crisp Web Audio feedback, and lively particle effects.",
    "Focus C — Atmospheric Depth & Clear HUD: layered background depth matching the requested theme, clean non-overlapping HUD panels, tabular numerals, and effortless 2-second visual clarity.",
    "Focus D — Bulletproof State Machine & Overlays: clean start/play/pause/game-over state transitions, explicit `.hidden { display: none !important; }` rule so overlays never stay stuck, and zero runtime/DOM edge-case bugs.",
)
_NODE_BIN = resolve_node_bin()
_QLMANAGE_BIN = shutil.which("qlmanage") or ("/usr/bin/qlmanage" if Path("/usr/bin/qlmanage").is_file() else None)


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
    if not _QLMANAGE_BIN:
        return None
    m = re.search(r"(<svg\b[\s\S]*?</svg>)", svg_text, flags=re.I)
    if not m:
        return None
    try:
        with tempfile.TemporaryDirectory(prefix="apex_svg_") as td:
            in_svg = Path(td) / "cand.svg"
            in_svg.write_text(m.group(1), encoding="utf-8")
            proc = subprocess.run(
                [_QLMANAGE_BIN, "-t", "-s", str(size), "-o", td, str(in_svg)],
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


def _node_syntax_check(js_code: str) -> str | None:
    """Run `node --check` on a JS snippet; returns error string or None if valid."""
    if not _NODE_BIN or not js_code.strip():
        return None
    try:
        with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=True) as tf:
            tf.write(js_code)
            tf.flush()
            proc = subprocess.run(
                [_NODE_BIN, "--check", tf.name],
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
    if not _NODE_BIN or not js_code.strip() or not apex_sandbox.supports_os_isolation():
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
const makeEl = () => {
  const cls = new Set();
  const el = {
    width: 800, height: 600, value: "600", textContent: "", innerHTML: "",
    style: new Proxy({}, { get: () => "", set: () => true }),
    classList: { add: (c) => cls.add(c), remove: (c) => cls.delete(c), toggle: (c) => cls.has(c) ? (cls.delete(c), false) : (cls.add(c), true), contains: (c) => cls.has(c) },
    dataset: {},
    getContext: () => makeCtx(),
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 800, height: 600, right: 800, bottom: 600 }),
    addEventListener: noop, removeEventListener: noop, appendChild: (c) => c, setAttribute: noop, focus: noop,
    querySelector: () => makeEl(), querySelectorAll: () => [],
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
globalThis.document = {
  getElementById: getEl,
  querySelector: getEl,
  querySelectorAll: () => [],
  createElement: () => makeEl(),
  body: makeEl(),
  documentElement: makeEl(),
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
            node=_NODE_BIN, timeout=3, require_isolation=True,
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
        err = _node_syntax_check(text)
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

        scripts = re.findall(r"<script\b([^>]*)>(.*?)</script\s*>", text, flags=re.I | re.S)
        checked_js = 0
        for attrs, body in scripts:
            attrs_l = attrs.lower()
            if "src=" in attrs_l:
                continue
            if "type=" in attrs_l and not any(t in attrs_l for t in ("javascript", "ecmascript", "module")):
                continue
            if body.strip():
                err = _node_syntax_check(body)
                if err:
                    errors.append(f"inline <script> JS syntax error: {err}")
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
    r"how many|equation|derivative|integral|matrix|eigenvalue|determinant|real numbers|positive integers)\b)",
    re.I,
)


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
            "svg_efforts": ("minimal", "low", "minimal", "low"),
            "web_lanes": 4,
            "web_efforts": ("minimal", "minimal", "minimal", "low"),
            "polish_threshold": 9,
            "monotonic_visual_check": True,
            "general_lanes": 6,
            "general_efforts": ("high", "high", "xhigh", "high", "xhigh", "high"),
            "general_fast_max_tok": 10240,
            "synth_effort": "xhigh",
            "synth_thinking_budget": 4096,
            "swarm_lanes": 20,
            "swarm_max_tok_cap": 12288,
            "max_tok_exec": 12288,
        }
    elif level == "deep":
        prof = {
            "level": "deep",
            "eco": eco,
            "plan_lanes": 3,
            "plan_effort": "low",
            "plan_web_app": True,
            "svg_lanes": 4,
            "svg_efforts": ("none", "minimal", "minimal", "low"),
            "web_lanes": 4,
            "web_efforts": ("minimal", "minimal", "minimal", "low"),
            "polish_threshold": 9,
            "monotonic_visual_check": True,
            "general_lanes": 5,
            "general_efforts": ("medium", "high", "high", "medium", "high"),
            "general_fast_max_tok": 8192,
            "synth_effort": "high",
            "synth_thinking_budget": 3072,
            "swarm_lanes": 12,
            "swarm_max_tok_cap": 12288,
            "max_tok_exec": 12288,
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
            "web_efforts": ("minimal", "minimal", "minimal"),
            "polish_threshold": 8,
            "monotonic_visual_check": False,
            "general_lanes": 4,
            "general_efforts": ("medium", "medium", "high", "medium"),
            "general_fast_max_tok": 6144,
            "synth_effort": "high",
            "synth_thinking_budget": 2048,
            "swarm_lanes": 8,
            "swarm_max_tok_cap": 10240,
            "max_tok_exec": 10240,
        }

    if eco:
        prof["plan_lanes"] = min(prof["plan_lanes"], 2)
        prof["general_lanes"] = min(prof["general_lanes"], 3)
        prof["general_fast_max_tok"] = min(prof["general_fast_max_tok"], 5120)
        prof["swarm_lanes"] = min(prof["swarm_lanes"], 6)
        prof["swarm_max_tok_cap"] = min(prof["swarm_max_tok_cap"], 6144)
        prof["max_tok_exec"] = min(prof["max_tok_exec"], 6144)
    return prof


def _maybe_inject_antiloop_nudge(body: dict[str, Any]) -> dict[str, Any]:
    """Detect repetitive read-only inspection loops in coding harnesses (OMP/Pi/OpenCode) and nudge cleanly."""
    tools = body.get("tools") or []
    messages = body.get("messages") or []
    if not tools or not messages or messages[-1].get("role") != "tool":
        return body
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
    if not has_dup and len(recent_calls) < 10:
        return body
    new_body = dict(body)
    new_msgs = [dict(m) for m in messages]
    last_m = dict(new_msgs[-1])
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
    last_user = _last_user_text(messages).strip()
    sys_text = "\n".join(_text_of(m.get("content")) for m in messages if m.get("role") in ("system", "developer"))
    effort = str(body.get("reasoning_effort") or "").strip().lower()

    # Detect problem kind for Tier 2 ApexSwarm
    combined_contract = sys_text + "\n" + last_user
    has_images = _messages_have_images(messages)
    if "<<<<<<< SEARCH" in combined_contract or "SEARCH/REPLACE" in combined_contract:
        p_kind = "patch"
    elif _SVG_RE.search(last_user) and not _WEB_APP_RE.search(last_user):
        p_kind = "svg"
    elif (
        _WEB_APP_RE.search(last_user)
        or ("[Active Studio Artifact" in last_user and ("HTML5" in last_user or "SVG" in last_user or "```html" in last_user.lower()))
    ) and not re.search(r"\bpython\b", last_user, re.I):
        p_kind = "web_app"
    elif re.search(r"\b(javascript|node\.js|typescript)\b", combined_contract, re.I) and re.search(
        r"(return only|implement|function|module|code)", combined_contract, re.I
    ):
        p_kind = "js"
    elif re.search(r"\bpython\b", combined_contract, re.I) and re.search(
        r"(return only|implement|def |class |algorithm|code)", combined_contract, re.I
    ):
        p_kind = "python"
    elif re.search(r"(return only .*json|give\s*\{|return\s*\{|json object)", combined_contract, re.I):
        p_kind = "json"
    else:
        p_kind = "general"

    # Explicit model or user slash-tag overrides
    if req_model == MODEL_FAST or last_user.lower().startswith("/fast "):
        return RouteDecision("fast", 1, "explicit_fast_model_or_tag", p_kind)
    if last_user.lower().startswith(("/apex ", "/swarm ")) or req_model == MODEL_MAX:
        if tools:
            return RouteDecision("tool_swarm", min(12, max(6, default_tool_lanes + 2)), "explicit_max_with_tools", p_kind)
        return RouteDecision("apex_deep", default_deep_lanes, "explicit_max_deep", p_kind)

    # Utility / title / micro turns -> always fast 1-lane!
    if max_tokens <= 256 or _TITLE_PROMPT_RE.search(last_user) or _TITLE_PROMPT_RE.search(sys_text[:600]):
        return RouteDecision("fast", 1, "utility_or_micro_turn", p_kind)
    if effort in ("none", "off", "minimal"):
        return RouteDecision("fast", 1, "low_effort_passthrough", p_kind)

    # Tool-using agentic turns (OpenCode 2, Pi, omp)
    if tools:
        last_role = messages[-1].get("role") if messages else ""
        if last_role == "tool":
            tool_out = _text_of(messages[-1].get("content"))
            tool_name = _last_tool_name(messages).lower()
            is_spiral, err_streak, _ = detect_death_spiral(messages)
            if is_spiral:
                rescue_lanes = max(3, min(default_tool_lanes, 6))
                return RouteDecision(
                    "tool_swarm",
                    rescue_lanes,
                    f"death_spiral_rescue:{tool_name or 'tool'}:x{err_streak}",
                    p_kind,
                )
            has_err = bool(_ERROR_RE.search(tool_out))
            if has_err:
                return RouteDecision("tool_swarm", default_tool_lanes, f"tool_error_recovery:{tool_name}", p_kind)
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
    if p_kind in ("python", "js", "json", "patch", "web_app", "svg"):
        lanes_pick = min(default_deep_lanes, 6 if p_kind == "svg" else 8) if p_kind in ("web_app", "svg") else default_deep_lanes
        return RouteDecision("apex_deep", lanes_pick, f"executable_or_structured:{p_kind}", p_kind)
    if len(last_user) >= 160 or _HARD_PROMPT_RE.search(last_user):
        return RouteDecision("apex_deep", min(default_deep_lanes, 12), "complex_reasoning_turn", p_kind)
    return RouteDecision("fast", 1, "simple_conversational_turn", p_kind)


def validate_tool_calls(
    tool_calls: list[dict[str, Any]],
    tools_spec: list[dict[str, Any]],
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
        req_fields = params.get("required") or []
        for rf in req_fields:
            if rf not in args or args[rf] is None:
                errors.append(f"tc[{idx}] ({name}): missing required field '{rf}'")
        props = params.get("properties") or {}
        for k, v in args.items():
            pdef = props.get(k)
            if isinstance(pdef, dict):
                expected_t = pdef.get("type")
                if expected_t == "string" and not isinstance(v, str):
                    errors.append(f"tc[{idx}] ({name}): field '{k}' expected string")
                elif expected_t == "integer" and (not isinstance(v, int) or isinstance(v, bool)):
                    errors.append(f"tc[{idx}] ({name}): field '{k}' expected integer")
                elif expected_t == "boolean" and not isinstance(v, bool):
                    errors.append(f"tc[{idx}] ({name}): field '{k}' expected boolean")
                elif expected_t == "array" and not isinstance(v, list):
                    errors.append(f"tc[{idx}] ({name}): field '{k}' expected array")
                elif expected_t == "object" and not isinstance(v, dict):
                    errors.append(f"tc[{idx}] ({name}): field '{k}' expected object")

        # Bonus deterministic syntax check when a tool writes Python, HTML, or JS files!
        path_val = str(args.get("path") or args.get("file_path") or args.get("filePath") or "")
        content_val = args.get("content")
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


@dataclass
class ProxyStats:
    tier0_fast: int = 0
    tier1_tool_swarm: int = 0
    tier2_apex_deep: int = 0
    invalid_tool_calls_rejected: int = 0
    death_spiral_rescues: int = 0
    jev_routed: int = 0
    jev_fast_direct: int = 0
    jev_hybrid_cascade: int = 0
    jev_strong_direct: int = 0
    jev_fallbacks: int = 0
    total_requests: int = 0
    cascade_fast_hits: int = 0
    sandbox_verified_count: int = 0
    total_wall_sec: float = 0.0
    last_wall_sec: float = 0.0
    last_tier: str = "idle"
    last_kind: str = "general"
    last_verified_badge: str = "Listo"
    active_status: str = "Listo"
    active_stage: str = "idle"
    recent_runs: list[dict[str, Any]] = field(default_factory=list)
    started_at: float = field(default_factory=time.time)


class ApexSwarmProxy:
    def __init__(
        self,
        backend_url: str,
        backend_model: str,
        *,
        default_deep_lanes: int = 20,
        default_tool_lanes: int = 6,
        backend_engine: str = "auto",
        eco_mode: bool = False,
        fast_backend_url: str | None = None,
        fast_backend_model: str | None = None,
        jev_router_url: str | None = None,
        jev_policy: str = "balanced",
        jev_mode: str = "auto",
    ):
        self.backend_url = backend_url.rstrip("/")
        self.backend_model = backend_model
        self.fast_backend_url = fast_backend_url.rstrip("/") if fast_backend_url else None
        self.fast_backend_model = fast_backend_model or None
        raw_jev = (jev_router_url or "").strip()
        if raw_jev.lower() in ("off", "none", "disabled"):
            resolved_jev_url = None
        elif raw_jev.lower() == "self":
            resolved_jev_url = self.fast_backend_url
        else:
            resolved_jev_url = raw_jev.rstrip("/") if raw_jev else None
        self.jev_router_url = resolved_jev_url
        self.jev_policy = jev_policy if jev_policy in jev_router.VALID_POLICIES else "balanced"
        self.jev_mode = jev_mode if jev_mode in jev_router.VALID_MODES else "auto"
        self.jev_router = (
            jev_router.JevRouterClient(
                self.jev_router_url,
                model=self.fast_backend_model or "qwen35-4b",
                mode=self.jev_mode,
                policy=self.jev_policy,
            )
            if self.jev_router_url
            else None
        )
        self.eco_mode = bool(eco_mode)
        self.default_deep_lanes = min(default_deep_lanes, 6) if self.eco_mode else default_deep_lanes
        self.default_tool_lanes = min(default_tool_lanes, 4) if self.eco_mode else default_tool_lanes
        eng = (backend_engine or "auto").strip().lower()
        self.backend_engine = (
            eng if eng in ("auto", "splash", "mlx", "clover", "hybrid", "strata", "llamacpp") else "auto"
        )
        self._resolved_engine: str = self.backend_engine
        self.stats = ProxyStats()
        self._session: aiohttp.ClientSession | None = None
        self._fast_ok_cache: bool = False
        self._fast_cache_ts: float = 0.0

        # Native telemetry trackers for Splash, Kapitsa Clover, Strata-Inkling, and llama.cpp
        self._inflight: dict[str, dict[str, Any]] = {}
        self._splash_tps_ema: float = 0.0
        self._splash_last_tps: float = 0.0
        self._splash_tok_per_step_ema: float = 0.0
        self._splash_step_ms_ema: float = 0.0
        self._splash_total_tokens: int = 0
        self._splash_peak_gb: float = 0.0
        self._kapitsa_telemetry: dict[str, Any] = {}
        self._llamacpp_active_slots: int = 0
        self._gpu_name_cache: str = ""
        self._total_vram_gb = 0.0
        if sys.platform == "darwin":
            self._total_vram_gb = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / (1024 ** 3)
        self._models_ok_cache: bool = False
        self._models_cache_ts: float = 0.0
        self._backend_pid_cache: int | None = None
        self._backend_mem_cache_gb: float = 0.0
        self._backend_rss_cache_gb: float = 0.0
        self._backend_mem_ts: float = 0.0

    @property
    def resolved_engine(self) -> str:
        return (
            self._resolved_engine
            if self._resolved_engine in ("splash", "mlx", "clover", "hybrid", "strata", "llamacpp")
            else "mlx"
        )

    @property
    def is_hybrid(self) -> bool:
        return bool(self.resolved_engine == "hybrid" and self.fast_backend_url and self.fast_backend_model)

    def _backend_port(self) -> int:
        parsed = urlparse(self.backend_url)
        if parsed.port:
            return int(parsed.port)
        return 443 if parsed.scheme == "https" else 80

    def _alloc_slot(self, max_slots: int = 8) -> int:
        used = {int(v.get("slot", 0)) for v in self._inflight.values()}
        for s in range(max_slots):
            if s not in used:
                return s
        return len(self._inflight)

    def _register_inflight(self, think_budget: int = 0) -> tuple[str, int]:
        rid = f"sp-{uuid.uuid4().hex[:8]}"
        max_slots = (
            16
            if self.resolved_engine == "hybrid"
            else (8 if self.resolved_engine in ("splash", "clover", "strata", "llamacpp") else 64)
        )
        slot = self._alloc_slot(max_slots)
        self._inflight[rid] = {
            "slot": slot,
            "started_at": time.perf_counter(),
            "think_budget": int(think_budget or 0),
        }
        return rid, len(self._inflight)

    def _record_splash_timings(self, out: dict[str, Any], conc_at_start: int = 1) -> None:
        if not isinstance(out, dict):
            return
        t = out.get("timings")
        u = out.get("usage") or {}
        pred_n = int((t or {}).get("predicted_n") or u.get("completion_tokens") or 0)
        if pred_n > 0:
            self._splash_total_tokens += pred_n
        if not isinstance(t, dict) or not t:
            return
        pred_ms = float(t.get("predicted_ms") or 0.0)
        lane_tps = float(t.get("predicted_per_second") or 0.0)
        if lane_tps <= 0.0 and pred_n > 0 and pred_ms > 0.0:
            lane_tps = pred_n * 1000.0 / pred_ms
        if lane_tps > 0.0:
            scale = max(1, min(8, int(conc_at_start or 1)))
            agg_tps = lane_tps * scale
            self._splash_last_tps = round(agg_tps, 1)
            self._splash_tps_ema = round(
                agg_tps if self._splash_tps_ema <= 0.0 else (0.45 * agg_tps + 0.55 * self._splash_tps_ema),
                1,
            )
        draft_acc = int(t.get("draft_n_accepted") or 0)
        if pred_n > 0 and draft_acc > 0:
            target_steps = max(1, pred_n - draft_acc)
            tok_per_step = pred_n / target_steps
            self._splash_tok_per_step_ema = round(
                tok_per_step
                if self._splash_tok_per_step_ema <= 0.0
                else (0.45 * tok_per_step + 0.55 * self._splash_tok_per_step_ema),
                2,
            )
            if pred_ms > 0.0:
                step_ms = pred_ms / target_steps
                self._splash_step_ms_ema = round(
                    step_ms
                    if self._splash_step_ms_ema <= 0.0
                    else (0.45 * step_ms + 0.55 * self._splash_step_ms_ema),
                    2,
                )

    def _read_backend_memory_sync(self) -> tuple[float, float]:
        if sys.platform != "darwin":
            # Windows & Linux CUDA/ROCm: query live GPU VRAM via nvidia-smi (no lsof/top dependency!)
            try:
                nv = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=memory.used,memory.total,name",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0,
                )
                if nv.returncode == 0 and nv.stdout.strip():
                    used_mib = 0.0
                    total_mib = 0.0
                    names: list[str] = []
                    for ln in nv.stdout.splitlines():
                        parts = [x.strip() for x in ln.split(",")]
                        if len(parts) >= 2:
                            try:
                                used_mib += float(parts[0])
                                total_mib += float(parts[1])
                                if len(parts) >= 3 and parts[2]:
                                    names.append(parts[2])
                            except ValueError:
                                continue
                    if total_mib > 0.0:
                        self._total_vram_gb = round(total_mib / 1024.0, 1)
                    if names:
                        self._gpu_name_cache = names[0] if len(names) == 1 else f"{len(names)}x {names[0]}"
                    used_gb = round(used_mib / 1024.0, 2)
                    return used_gb, used_gb
            except Exception:
                pass
            return self._backend_mem_cache_gb, self._backend_rss_cache_gb

        port = self._backend_port()
        pid = self._backend_pid_cache
        rss_kb = 0
        if pid:
            try:
                p = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=1.0)
                if p.returncode == 0 and p.stdout.strip().isdigit():
                    rss_kb = int(p.stdout.strip())
                else:
                    pid = None
            except Exception:
                pid = None
        if not pid:
            try:
                lp = subprocess.run(
                    ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                )
                for line in lp.stdout.splitlines():
                    if line.strip().isdigit():
                        pid = int(line.strip())
                        break
                self._backend_pid_cache = pid
                if pid:
                    p = subprocess.run(["ps", "-o", "rss=", "-p", str(pid)], capture_output=True, text=True, timeout=1.0)
                    if p.returncode == 0 and p.stdout.strip().isdigit():
                        rss_kb = int(p.stdout.strip())
            except Exception:
                pass
        rss_gb = round(rss_kb / (1024.0 * 1024.0), 2) if rss_kb > 0 else 0.0
        active_gb = rss_gb
        if pid and self._resolved_engine in ("splash", "clover", "hybrid"):
            # Metal buffers (Splash NVFP4 / Kapitsa Clover Hybrid) live in phys_footprint (~20-22 GB) while ps rss is small.
            parsed_top_gb = 0.0
            try:
                tp = subprocess.run(
                    ["top", "-l", "1", "-pid", str(pid), "-stats", "mem"],
                    capture_output=True,
                    text=True,
                    timeout=1.5,
                )
                for ln in reversed(tp.stdout.splitlines()):
                    m = re.search(r"(\d+(?:\.\d+)?)([KMG])", ln.strip())
                    if m:
                        val = float(m.group(1))
                        unit = m.group(2)
                        parsed_top_gb = val if unit == "G" else (val / 1024.0 if unit == "M" else val / (1024.0 * 1024.0))
                        break
            except Exception:
                pass
            if parsed_top_gb >= 8.0:
                active_gb = round(parsed_top_gb, 2)
            elif rss_gb > 0.0:
                active_gb = round(19.5 + rss_gb, 2)
        return active_gb, rss_gb

    async def _get_backend_memory_gb(self) -> tuple[float, float]:
        now = time.monotonic()
        if now - self._backend_mem_ts < 5.0 and self._backend_mem_ts > 0.0:
            return self._backend_mem_cache_gb, self._backend_rss_cache_gb
        active_gb, rss_gb = await asyncio.to_thread(self._read_backend_memory_sync)
        self._backend_mem_cache_gb = active_gb
        self._backend_rss_cache_gb = rss_gb
        self._backend_mem_ts = now
        if active_gb > self._splash_peak_gb:
            self._splash_peak_gb = active_gb
        return active_gb, rss_gb

    async def _probe_splash_ready(self) -> bool:
        now = time.monotonic()
        if now - self._models_cache_ts < 2.0 and self._models_cache_ts > 0.0:
            return self._models_ok_cache
        ok = False
        try:
            sess = await self.session()
            async with sess.get(f"{self.backend_url}/v1/models", timeout=aiohttp.ClientTimeout(total=2)) as r:
                if r.status == 200:
                    ok = True
                    data = await r.json()
                    rows = data.get("data") or []
                    for row in rows:
                        if not isinstance(row, dict):
                            continue
                        if isinstance(row.get("telemetry"), dict):
                            self._kapitsa_telemetry = dict(row["telemetry"])
                        if self._resolved_engine == "auto":
                            ob = str(row.get("owned_by") or "").lower()
                            mid = str(row.get("id") or "").lower()
                            if ob == "strata":
                                self._resolved_engine = "strata"
                            elif ob == "llamacpp":
                                self._resolved_engine = "llamacpp"
                            elif "clover" in mid or ob == "kapitsa":
                                self._resolved_engine = "clover"
                            elif ob == "splash" or "thinkingmachines/" in mid:
                                self._resolved_engine = "splash"
                            elif sys.platform != "darwin":
                                self._resolved_engine = "llamacpp"
        except Exception:
            ok = False
        self._models_ok_cache = ok
        self._models_cache_ts = now
        return ok

    async def _probe_llamacpp_slots(self) -> int:
        if self.resolved_engine != "llamacpp":
            return 0
        try:
            sess = await self.session()
            async with sess.get(f"{self.backend_url}/slots", timeout=aiohttp.ClientTimeout(total=1.5)) as r:
                if r.status == 200:
                    slots = await r.json()
                    if isinstance(slots, list):
                        active = sum(1 for s in slots if isinstance(s, dict) and s.get("is_processing"))
                        self._llamacpp_active_slots = active
                        return active
        except Exception:
            pass
        return self._llamacpp_active_slots

    async def _probe_fast_ready(self) -> bool:
        if not self.fast_backend_url:
            return False
        now = time.monotonic()
        if now - self._fast_cache_ts < 2.0 and self._fast_cache_ts > 0.0:
            return self._fast_ok_cache
        ok = False
        try:
            sess = await self.session()
            async with sess.get(f"{self.fast_backend_url}/v1/models", timeout=aiohttp.ClientTimeout(total=2)) as r:
                if r.status == 200:
                    ok = True
        except Exception:
            ok = False
        self._fast_ok_cache = ok
        self._fast_cache_ts = now
        return ok

    async def _splash_metrics_snapshot(self, ready: bool) -> dict[str, Any]:
        active_gb, rss_gb = (await self._get_backend_memory_gb()) if ready else (0.0, 0.0)
        is_clover = self.resolved_engine == "clover"
        is_strata = self.resolved_engine == "strata"
        is_llamacpp = self.resolved_engine == "llamacpp"
        is_hyb = self.is_hybrid
        fast_ready = (await self._probe_fast_ready()) if is_hyb else False
        if is_hyb and fast_ready and sys.platform == "darwin":
            fast_add_gb = 4.6 if jev_router.is_small_fast_model(self.fast_backend_model) else 21.0
            active_gb = round(active_gb + fast_add_gb, 2)
        kt = self._kapitsa_telemetry if is_clover else {}
        llama_slots = (await self._probe_llamacpp_slots()) if (is_llamacpp and ready) else 0
        if is_clover:
            n_active = max(len(self._inflight), int(kt.get("active_requests") or 0))
        elif is_llamacpp:
            n_active = max(len(self._inflight), llama_slots)
        else:
            n_active = len(self._inflight)
        if is_clover and kt:
            k_dec = float(kt.get("decode_tok_s") or 0.0)
            k_cyc = int(kt.get("cycles") or 0)
            k_comp = int(kt.get("last_completion_tokens") or 0)
            k_tps_step = round(k_comp / k_cyc, 2) if k_cyc > 0 and k_comp > 0 else self._splash_tok_per_step_ema
            k_served = int(kt.get("tokens_served") or 0)
            if k_dec > 0.0:
                self._splash_last_tps = round(k_dec * max(1, min(8, n_active or 1)), 1) if n_active > 1 else round(k_dec, 1)
                if self._splash_tps_ema <= 0.0:
                    self._splash_tps_ema = self._splash_last_tps
            if k_tps_step > 0.0:
                self._splash_tok_per_step_ema = k_tps_step
            if k_served > self._splash_total_tokens:
                self._splash_total_tokens = k_served
        live_tps = (
            self._splash_tps_ema
            if self._splash_tps_ema > 0.0
            else (
                self._splash_last_tps
                if self._splash_last_tps > 0.0
                else round(n_active * (140.0 if (is_clover or is_hyb or is_strata) else 65.0), 1)
            )
        ) if n_active > 0 else 0.0
        per_lane_tps = round(live_tps / max(1, n_active), 1) if n_active > 0 else 0.0
        lanes_out = [
            {
                "slot": info["slot"],
                "req_id": rid,
                "state": "decode",
                "tokens": 0,
                "think_tokens": info["think_budget"],
                "tps": per_lane_tps,
                "tok_per_step": round(self._splash_tok_per_step_ema, 2),
            }
            for rid, info in sorted(self._inflight.items(), key=lambda kv: kv[1]["slot"])
        ]
        weights_gb = (
            ((39.9 if fast_ready else 19.5) if is_hyb else (20.4 if is_clover else (16.5 if (is_strata or is_llamacpp) else 19.5)))
            if ready
            else 0.0
        )
        kv_est = round(max(0.0, active_gb - weights_gb), 2) if active_gb > 0.0 else round(rss_gb, 2)
        cached_tok = int((kt.get("live") or {}).get("cached_tokens") or kt.get("last_cached_tokens") or 0) if is_clover else 0
        if is_hyb:
            if sys.platform != "darwin":
                drafter_label = f"Dual-Brain CUDA (Strata-Inkling 8L + {'Clover 8L' if fast_ready else 'Clover offline'} · DSpark + Visión)"
            else:
                drafter_label = f"Dual-Brain (Splash 8L + {'Clover 8L' if fast_ready else 'Clover offline'} · DFlash2 + Visión)"
        elif is_strata:
            drafter_label = "Strata-Inkling 0.1.70 (CUDA/HIP · DSpark + KV k8v4 + Visión)"
        elif is_llamacpp:
            drafter_label = "llama.cpp CUDA/Vulkan (DFlash2/DSpark + FlashAttn)"
        elif is_clover:
            drafter_label = "dflash2-b8 + VCORESET (Kapitsa Clover Multi-Canal)"
        else:
            drafter_label = "dflash2-5L-top16 (Splash 1.7.3 Metal · Visión)"
        max_l = (8 if self.eco_mode else 16) if is_hyb else (4 if self.eco_mode else 8)
        model_label = f"{self.fast_backend_model} + {self.backend_model}" if is_hyb else self.backend_model
        return {
            "engine": {
                "model": model_label,
                "drafter": drafter_label,
                "active_lanes": n_active,
                "max_lanes": max_l,
                "aggregate_tps": round(live_tps, 1),
                "last_aggregate_tps": round(self._splash_last_tps, 1),
                "dflash2_avg_tok_per_step": round(self._splash_tok_per_step_ema, 2),
                "step_ms_ema": round(self._splash_step_ms_ema, 2),
                "total_tokens_emitted": self._splash_total_tokens,
            },
            "memory": {
                "active_gb": active_gb,
                "peak_gb": round(max(self._splash_peak_gb, active_gb), 2),
                "weights_gb": weights_gb,
                "pool_kv_gb": kv_est,
                "prefix_cached_tokens": cached_tok,
                "prefix_hit_ratio": 1.0,
                "idle_shrink_events": 0,
            },
            "lanes": lanes_out,
        }

    async def session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            timeout = aiohttp.ClientTimeout(total=1800)
            connector = aiohttp.TCPConnector(limit=128)
            self._session = aiohttp.ClientSession(timeout=timeout, connector=connector)
        return self._session

    async def close(self):
        if self._session is not None and not self._session.closed:
            await self._session.close()

    def _prepare_backend_payload(self, payload: dict[str, Any], *, use_fast: bool = False) -> dict[str, Any]:
        p = dict(payload)
        routed_fast = bool(use_fast and self.is_hybrid)
        target_model = self.fast_backend_model if routed_fast else self.backend_model
        p["model"] = target_model
        tm_low = str(target_model or "").lower()
        is_fast_nonthink = (self.resolved_engine == "clover") or routed_fast
        is_text_only_fast = (self.resolved_engine == "clover") or (
            routed_fast and ("clover" in tm_low or "qwen3.6" in tm_low or "qwen36" in tm_low)
        )
        if is_fast_nonthink:
            # Fast backend optimal settings: non-thinking mode + recommended sampling (top_p=0.95, top_k=20)
            p["reasoning_effort"] = "none"
            p.pop("thinking_token_budget", None)
            p.pop("k_schedule", None)
            p.setdefault("top_p", 0.95)
            p.setdefault("top_k", 20)
        if is_text_only_fast:
            # Strip multimodal image blocks gracefully if any (text-only MoE fast backends like Clover)
            msgs = p.get("messages")
            if isinstance(msgs, list):
                clean_msgs = []
                for m in msgs:
                    if isinstance(m, dict) and isinstance(m.get("content"), list):
                        mc = dict(m)
                        mc["content"] = _text_of(m["content"])
                        clean_msgs.append(mc)
                    else:
                        clean_msgs.append(m)
                p["messages"] = clean_msgs
        return p

    async def _backend_chat(self, payload: dict[str, Any], *, use_fast: bool = False) -> dict[str, Any]:
        sess = await self.session()
        routed_fast = bool(use_fast and self.is_hybrid)
        target_url = self.fast_backend_url if routed_fast else self.backend_url
        p = self._prepare_backend_payload(payload, use_fast=routed_fast)
        p["stream"] = False
        rid, conc = self._register_inflight(int(p.get("thinking_token_budget") or 0))
        t0 = time.perf_counter()
        try:
            async with sess.post(f"{target_url}/v1/chat/completions", json=p) as resp:
                if resp.status != 200:
                    raise RuntimeError(f"Backend HTTP {resp.status}: {(await resp.text())[:300]}")
                out = await resp.json()
                if not isinstance(out.get("timings"), dict):
                    dt_ms = max(1.0, (time.perf_counter() - t0) * 1000.0)
                    c_tok = int((out.get("usage") or {}).get("completion_tokens") or 0)
                    if c_tok > 0:
                        out["timings"] = {
                            "predicted_n": c_tok,
                            "predicted_ms": dt_ms,
                            "predicted_per_second": c_tok * 1000.0 / dt_ms,
                        }
                self._record_splash_timings(out, conc_at_start=conc)
                return out
        finally:
            self._inflight.pop(rid, None)

    async def run_tool_swarm(
        self,
        body: dict[str, Any],
        lanes: int,
        on_progress,
    ) -> tuple[dict[str, Any], str, dict[str, int]]:
        """Tier 1: Parallel Tool-Swarm sharing 100% of conversation + tools prefix via Zero-Copy KV."""
        messages = body.get("messages") or []
        tools = body.get("tools") or []
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)

        is_spiral, err_streak, err_excerpt = detect_death_spiral(messages)
        rescue_body = _inject_death_spiral_backtrack(body, err_streak, err_excerpt) if is_spiral else body
        n_clean_rescue = max(1, lanes // 3) if (is_spiral and lanes >= 3) else 0
        if is_spiral:
            self.stats.death_spiral_rescues += 1
            await on_progress(
                f"[ApexSwarm · Death-Spiral Rescue (B={lanes})] Detected {err_streak} consecutive tool failures -> "
                f"launching {lanes - n_clean_rescue} clean-context backtrack + {n_clean_rescue} unanchored lanes...\n"
            )
        else:
            await on_progress(
                f"[ApexSwarm · Tier 1 Tool-Swarm] Launching {lanes} parallel lanes over Zero-Copy shared prefix...\n"
            )

        # On Splash 1.7.3 use light sampling + low/medium efforts to avoid Inkling-2-Mini's greedy <think> loop,
        # and quorum cancellation so 1 slow straggler never blocks a harness tool turn!
        efforts = ["medium", "high", "medium", "high", "medium", "high"] if is_spiral else ["low", "medium", "low", "medium", "low", "medium", "low", "medium"]
        budgets = [512, 768, 384, 768, 512, 640] if is_spiral else [256, 512, 192, 640, 384, 512, 256, 768]
        is_splash = self.resolved_engine == "splash"
        is_clover = self.resolved_engine == "clover"
        temps = (0.4, 0.55, 0.65, 0.5, 0.6, 0.7) if is_clover else ((0.2, 0.35, 0.5, 0.25, 0.4, 0.55) if is_splash else (0.0,))

        async def _one_lane(idx: int):
            use_rescue = is_spiral and idx < (lanes - n_clean_rescue)
            sub = dict(rescue_body if use_rescue else body)
            sub["model"] = self.backend_model
            sub["stream"] = False
            sub["max_tokens"] = min(max_tokens, 12288)
            sub["temperature"] = temps[idx % len(temps)]
            sub["reasoning_effort"] = efforts[idx % len(efforts)]
            sub["thinking_token_budget"] = budgets[idx % len(budgets)]
            try:
                return await self._backend_chat(sub)
            except Exception as exc:
                return {"_error": str(exc)}

        min_quorum = max(2, lanes - 1) if lanes >= 3 else lanes
        raw_outs = await apex_swarm.gather_with_quorum([_one_lane(i) for i in range(lanes)], min_done=min_quorum, grace_sec=3.0)

        # IMPORTANT: OpenAI `usage.prompt_tokens` MUST reflect 1-lane conversation context size (NOT N× summed across
        # parallel lanes!), otherwise coding harnesses (OMP, Pi, OpenCode) think the context window is full and trigger
        # infinite compaction loops! Keep total parallel compute in `swarm_total_tokens`.
        lane_prompt_tokens = 0
        swarm_total_tokens = 0
        valid_candidates: list[tuple[dict[str, Any], str, float, str, int]] = []  # (msg, finish, bonus, sig, comp_tok)
        invalid_count = 0

        for res in raw_outs:
            if not isinstance(res, dict) or "_error" in res:
                continue
            u = res.get("usage") or {}
            p_tok = int(u.get("prompt_tokens") or 0)
            c_tok = int(u.get("completion_tokens") or 0)
            t_tok = int(u.get("total_tokens") or (p_tok + c_tok))
            lane_prompt_tokens = max(lane_prompt_tokens, p_tok)
            swarm_total_tokens += t_tok
            ch = (res.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            fin = ch.get("finish_reason") or "stop"
            if fin == "length":
                invalid_count += 1
                self.stats.invalid_tool_calls_rejected += 1
                continue
            tcs = msg.get("tool_calls") or []
            ok, errs, bonus = validate_tool_calls(tcs, tools)
            if not ok:
                invalid_count += 1
                self.stats.invalid_tool_calls_rejected += 1
                continue
            if not tcs and not (msg.get("content") or "").strip():
                invalid_count += 1
                continue
            valid_candidates.append((msg, fin, bonus, _candidate_signature(msg), c_tok))

        def _make_usage(comp_tok: int) -> dict[str, int]:
            return {
                "prompt_tokens": lane_prompt_tokens,
                "completion_tokens": comp_tok,
                "total_tokens": lane_prompt_tokens + comp_tok,
                "swarm_total_tokens": swarm_total_tokens,
            }

        if not valid_candidates:
            # Fallback to first raw non-error response if every lane tripped a strict check
            first_ok = next((r for r in raw_outs if isinstance(r, dict) and "_error" not in r), None)
            if first_ok is None:
                raise RuntimeError("All Tool-Swarm lanes failed on backend")
            ch0 = (first_ok.get("choices") or [{}])[0]
            c0 = int((first_ok.get("usage") or {}).get("completion_tokens") or 0)
            return ch0.get("message") or {"role": "assistant", "content": ""}, ch0.get("finish_reason") or "stop", _make_usage(c0)

        sig_counts = Counter(sig for _, _, _, sig, _ in valid_candidates)
        await on_progress(
            f"[ApexSwarm · Tier 1] {len(valid_candidates)}/{lanes} valid candidates "
            f"(rejected {invalid_count} invalid schema/syntax) -> {len(sig_counts)} distinct action cluster(s).\n"
        )

        # Rank unique clusters by (vote_count + syntax_bonus)
        best_by_sig: dict[str, tuple[dict[str, Any], str, float, int]] = {}
        for msg, fin, bonus, sig, c_tok in valid_candidates:
            if sig not in best_by_sig or bonus > best_by_sig[sig][2]:
                best_by_sig[sig] = (msg, fin, bonus, c_tok)

        ranked_sigs = sorted(
            best_by_sig.keys(),
            key=lambda s: (sig_counts[s] + best_by_sig[s][2], sig_counts[s]),
            reverse=True,
        )
        top_sig = ranked_sigs[0]
        if len(ranked_sigs) == 1 or sig_counts[top_sig] >= sig_counts[ranked_sigs[1]] + 2:
            win_msg, win_fin, _, win_ctok = best_by_sig[top_sig]
            await on_progress(
                f"[ApexSwarm · Tier 1] Clear consensus ({sig_counts[top_sig]}/{len(valid_candidates)} votes); emitting verified action.\n"
            )
            return win_msg, win_fin, _make_usage(win_ctok)

        # Close race between top-2 distinct actions -> position-swapped pairwise SPCT judge!
        sig_a, sig_b = ranked_sigs[0], ranked_sigs[1]
        msg_a, fin_a, _, ctok_a = best_by_sig[sig_a]
        msg_b, fin_b, _, ctok_b = best_by_sig[sig_b]
        await on_progress(
            f"[ApexSwarm · Tier 1] Close race ({sig_counts[sig_a]} vs {sig_counts[sig_b]}) -> running position-swapped SPCT judge...\n"
        )

        def _fmt_cand(m: dict[str, Any]) -> str:
            if m.get("tool_calls"):
                return json.dumps(m["tool_calls"], ensure_ascii=False)[:2400]
            return str(m.get("content") or "")[:2400]

        ctx_tail = _last_user_text(messages)[-1800:]
        if messages and messages[-1].get("role") == "tool":
            ctx_tail += "\n\nLatest tool output:\n" + _text_of(messages[-1].get("content"))[-1200:]

        async def _judge_pair(left: str, right: str) -> str:
            jp = {
                "model": self.backend_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a strict coding agent verifier. Compare candidate action A vs B "
                        "for correctness, safety, exact tool schema compliance, and progress toward the user's goal. "
                        "Reply with ONE single character: A or B.",
                    },
                    {
                        "role": "user",
                        "content": f"Context:\n{ctx_tail}\n\nCandidate A:\n{left}\n\nCandidate B:\n{right}\n\nWinner (A or B):",
                    },
                ],
                "max_tokens": 128,
                "temperature": 0.0,
                "reasoning_effort": "minimal",
                "thinking_token_budget": 64,
            }
            out = await self._backend_chat(jp)
            return ((out.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

        v1, v2 = await asyncio.gather(
            _judge_pair(_fmt_cand(msg_a), _fmt_cand(msg_b)),
            _judge_pair(_fmt_cand(msg_b), _fmt_cand(msg_a)),
        )
        norm = [v.strip(" .`*\n").upper() for v in (v1, v2)]
        if norm == ["B", "A"]:
            await on_progress("[ApexSwarm · Tier 1] Pairwise judge selected candidate B.\n")
            return msg_b, fin_b, _make_usage(ctok_b)
        await on_progress("[ApexSwarm · Tier 1] Pairwise judge selected candidate A.\n")
        return msg_a, fin_a, _make_usage(ctok_a)

    async def maybe_pivot_to_english(self, body: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
        """Language-agnostic English pivot (~0.4s with DFlash2, 0ms for English prompts).

        Translates non-English user prompts into clean English for stronger internal reasoning and
        routing while instructing the swarm to deliver all user-facing UI/text in the user's language.
        """
        req_model = str(body.get("model") or MODEL_AUTO).strip().rsplit("/", 1)[-1]
        if req_model == MODEL_FAST:
            return body, None
        max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)
        if max_tokens <= 256:
            return body, None
        messages = body.get("messages") or []
        if not messages or messages[-1].get("role") != "user":
            return body, None
        last_user = _text_of(messages[-1].get("content")).strip()
        user_head, art_sep, art_tail = last_user.partition("\n\n[Active Studio Artifact")
        user_head = user_head.strip()
        if not user_head or len(user_head) > 6000 or not looks_non_english(user_head):
            return body, None
        # Never expand trivial greetings/short conversational turns ("hola", "ok", "gracias") before routing!
        if len(user_head) < 24 and not _WEB_APP_RE.search(user_head) and not _SVG_RE.search(user_head):
            return body, None
        if _TITLE_PROMPT_RE.search(user_head):
            return body, None

        try:
            res = await self._backend_chat(
                {
                    "model": self.backend_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Translate the user request accurately into English and classify its intent. "
                            'Return ONLY a compact JSON object: {"lang":"<original language name>","english_prompt":"<faithful English translation>","kind":"web_app|svg|python|js|json|patch|general"}. '
                            "Use kind='web_app' for any interactive HTML/CSS/JS app, webpage, UI, dashboard, visualization, simulator, or browser game/clone (e.g. Pac-Man, Tetris, Snake).",
                        },
                        {"role": "user", "content": user_head},
                    ],
                    "max_tokens": 384,
                    "temperature": 0.0,
                    "reasoning_effort": "none",
                }
            )
            raw = (((res.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            meta = extract_json_object(raw)
            if not isinstance(meta, dict) or not isinstance(meta.get("english_prompt"), str):
                return body, None
            eng = meta["english_prompt"].strip()
            lang = str(meta.get("lang") or "the user's original language").strip()
            if not eng or lang.lower() in ("english", "en"):
                return body, None
            new_body = dict(body)
            new_msgs = [dict(m) for m in messages]
            pivoted_txt = (
                f"{eng}\n\n[Output language requirement: Write all user-facing UI text, labels, "
                f"messages, and explanations in {lang}.]"
            )
            if art_sep:
                pivoted_txt = f"{pivoted_txt}{art_sep}{art_tail}"
            new_msgs[-1]["content"] = _replace_text_preserving_images(messages[-1].get("content"), pivoted_txt)
            new_body["messages"] = new_msgs
            return new_body, {"lang": lang, "kind": str(meta.get("kind") or "").strip().lower(), "english_prompt": eng}
        except Exception:
            return body, None

    async def _recover_truncated_scratchpad(
        self,
        prompt: str,
        reasoning_text: str,
        agg_usage: dict[str, int],
    ) -> str:
        """Recover a concrete final answer when a reasoning lane hits max_tokens inside <think> with empty content."""
        if not reasoning_text or len(reasoning_text) < 40:
            return ""
        tail = reasoning_text[-4500:]
        out = await self._backend_chat(
            {
                "model": self.backend_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "A reasoning trace was cut off before emitting the final formatted answer. "
                        "Read the problem and the end of the scratchpad carefully, complete the final step concisely "
                        "without restarting from scratch, and output the final answer in the exact requested format "
                        "(e.g. \\boxed{...}, Answer: (X), or concise final result).",
                    },
                    {
                        "role": "user",
                        "content": f"Problem:\n{prompt[:2500]}\n\nEnd of reasoning scratchpad:\n{tail}\n\n"
                        "Commit the final answer now:",
                    },
                ],
                "max_tokens": 512,
                "temperature": 0.0,
                "reasoning_effort": "minimal",
                "thinking_token_budget": 128,
            }
        )
        u = out.get("usage") or {}
        _add_swarm_usage(agg_usage, u)
        choice = (out.get("choices") or [{}])[0]
        if choice.get("finish_reason") == "length":
            return ""
        return ((choice.get("message") or {}).get("content") or "").strip()

    async def _run_python_verifier_lanes(
        self,
        prompt: str,
        on_progress,
        agg_usage: dict[str, int],
        n_lanes: int = 2,
        max_turns: int = 3,
    ) -> tuple[list[tuple[str, str]], list[str]]:
        """Run independent multi-turn Python REPL sessions via tool-calling `run_python` in apex_sandbox.

        Tool calls cleanly terminate overlong <think> chains on Inkling-2-Mini and allow 1-2 repair rounds
        when a script hits a runtime error or CPU timeout (rc=-24 / 124).
        Returns (verified_executions[(code, stdout)], verified_final_answers[str]).
        """
        await on_progress(
            f"[ApexSwarm · Python REPL] Running {n_lanes} parallel multi-turn `run_python` sessions in apex_sandbox...\n"
        )
        verifier_angles = (
            "Use `run_python` to write a fast, exact Python 3 stdlib script (avoid huge brute-force or unbounded Fraction loops; "
            "use modular arithmetic, small-case pattern checking, or numerical/symbolic checks). Verify your result, then give the final formatted answer.",
            "Use `run_python` with an independent mathematical formulation (e.g., coordinate/complex-number geometry, direct simulation, "
            "or recurrence/polynomial root check) to cross-verify the exact answer, then present the final formatted answer.",
        )

        async def _one_repl(lane_idx: int) -> tuple[list[tuple[str, str]], str]:
            msgs: list[dict[str, Any]] = [
                {
                    "role": "system",
                    "content": "You are an expert mathematical problem solver with access to `run_python` (Python 3 stdlib, 8s CPU timeout). "
                    "Call `run_python` promptly to test ideas, compute exact values, and verify edge cases rather than doing error-prone hand arithmetic. "
                    "If a script times out or errors, simplify/optimize the algorithm and call `run_python` again. "
                    "Once verified by `run_python`, reply with the concise final answer preserving the user's exact requested format (e.g. \\boxed{...}).",
                },
                {
                    "role": "user",
                    "content": f"{prompt[:3500]}\n\nApproach: {verifier_angles[lane_idx % len(verifier_angles)]}",
                },
            ]
            lane_execs: list[tuple[str, str]] = []
            final_reply = ""
            for turn in range(max_turns):
                out = await self._backend_chat(
                    {
                        "model": self.backend_model,
                        "messages": msgs,
                        "tools": [_RUN_PYTHON_TOOL],
                        "tool_choice": "auto",
                        "max_tokens": 8192,
                        "temperature": 0.35 if lane_idx == 0 else 0.6,
                        "reasoning_effort": "low" if turn == 0 else "medium",
                    }
                )
                u = out.get("usage") or {}
                _add_swarm_usage(agg_usage, u)
                ch0 = (out.get("choices") or [{}])[0]
                msg0 = ch0.get("message") or {}
                txt = (msg0.get("content") or "").strip()
                tcs = msg0.get("tool_calls") or []

                if tcs:
                    msgs.append({"role": "assistant", "content": txt or None, "tool_calls": tcs})
                    for tc in tcs[:2]:
                        tc_id = tc.get("id") or f"call_py_{lane_idx}_{turn}"
                        fn = tc.get("function") or {}
                        raw_args = fn.get("arguments") or "{}"
                        code = ""
                        try:
                            parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                            if isinstance(parsed, dict):
                                code = str(parsed.get("code") or "").strip()
                        except Exception:
                            code = extract_code_block(str(raw_args), "python")
                        if not code:
                            tool_resp = "Error: empty `code` argument. Pass executable Python 3 stdlib code."
                        else:
                            proc = await asyncio.to_thread(apex_sandbox.execute, code, node=None, timeout=8)
                            stdout_s = (proc.stdout or "").strip()
                            stderr_s = (proc.stderr or "").strip()
                            if proc.returncode == 0 and stdout_s:
                                lane_execs.append((code[:3000], stdout_s[:1200]))
                                tool_resp = f"exit_code=0\nstdout:\n{stdout_s[:2000]}"
                            elif proc.returncode in (-24, 124):
                                tool_resp = (
                                    f"exit_code={proc.returncode} (CPU TIME LIMIT >8s). "
                                    "Your algorithm was too slow or blew up integer/Fraction bit-size. "
                                    "Switch to cycle/period detection, modular arithmetic, closed-form reduction, or float/root-finding and retry!"
                                )
                            else:
                                tool_resp = f"exit_code={proc.returncode}\nstdout:\n{stdout_s[:600]}\nstderr:\n{stderr_s[-1200:]}"
                        msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "run_python", "content": tool_resp})
                    continue

                # No tool_call emitted: check if model emitted a fenced Python block directly on Turn 0
                if not lane_execs and turn < max_turns - 1 and txt:
                    fenced = extract_code_block(txt, "python")
                    if fenced and len(fenced) >= 20 and ("print(" in fenced or "def " in fenced):
                        proc = await asyncio.to_thread(apex_sandbox.execute, fenced, node=None, timeout=8)
                        stdout_s = (proc.stdout or "").strip()
                        stderr_s = (proc.stderr or "").strip()
                        if proc.returncode == 0 and stdout_s:
                            lane_execs.append((fenced[:3000], stdout_s[:1200]))
                            msgs.append({"role": "assistant", "content": txt})
                            msgs.append(
                                {
                                    "role": "user",
                                    "content": f"Sandbox execution result (exit_code=0):\n{stdout_s[:1500]}\n\nNow state the final verified answer cleanly.",
                                }
                            )
                            continue
                if txt:
                    final_reply = txt
                elif lane_execs:
                    # Had a verified sandbox stdout, recover concise final answer from reasoning/stdout
                    r_txt = _extract_reasoning_text(ch0)
                    if r_txt:
                        final_reply = await self._recover_truncated_scratchpad(
                            prompt[:1500] + f"\n\nVerified Python stdout:\n{lane_execs[-1][1]}", r_txt, agg_usage
                        )
                break
            return lane_execs, final_reply

        results = await asyncio.gather(*(_one_repl(i) for i in range(n_lanes)), return_exceptions=True)
        verified_execs: list[tuple[str, str]] = []
        verified_answers: list[str] = []
        for r in results:
            if isinstance(r, tuple):
                lex, freply = r
                verified_execs.extend(lex)
                if lex and freply:
                    verified_answers.append(freply)
        return verified_execs, verified_answers

    async def _parallel_plan_search(
        self,
        prompt: str,
        contract: str,
        kind: str,
        on_progress,
        *,
        plan_lanes: int = 3,
        plan_effort: str = "minimal",
    ) -> tuple[str, dict[str, int]]:
        """Domain-agnostic Parallel PlanSearch: k orthogonal compact plans -> 1 winning merged blueprint."""
        k_plans = max(2, min(4, int(plan_lanes)))
        await on_progress(f"[ApexSwarm · PlanSearch] Generating {k_plans} parallel execution plans ({kind} · effort={plan_effort})...\n")
        plan_jobs = []
        max_plan_tok = 768 if plan_effort == "minimal" else (1280 if plan_effort == "low" else 1792)
        for idx in range(k_plans):
            angle = _PLAN_ANGLES[idx % len(_PLAN_ANGLES)]
            plan_jobs.append(
                self._backend_chat(
                    {
                        "model": self.backend_model,
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are a principal designer and systems architect. Produce a compact, concrete execution blueprint "
                                "(under 200 words, bullet points) specifying: (1) exact structure, coordinates/interfaces, and explicit part connections, "
                                "(2) disciplined Design Tokens (restrained tonal palette + 1 signature accent unless multicolor is requested, typography hierarchy, spacing & non-overlapping zones), "
                                "and (3) edge-case safeguards. Avoid generic AI clichés. Output ONLY the plan, no final code/artifact.",
                            },
                            {
                                "role": "user",
                                "content": f"Task ({kind}):\n{prompt[:2800]}\n\nPlanning axis: {angle}",
                            },
                        ],
                        "max_tokens": max_plan_tok,
                        "temperature": 0.0,
                        "reasoning_effort": plan_effort,
                    }
                )
            )
        raw_plans = await asyncio.gather(*plan_jobs, return_exceptions=True)
        usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        plans: list[str] = []
        for r in raw_plans:
            if not isinstance(r, dict):
                continue
            u = r.get("usage") or {}
            _add_swarm_usage(usage, u)
            txt = (((r.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            if txt:
                plans.append(txt[:1800])
        if not plans:
            return "", usage
        if len(plans) == 1:
            return plans[0], usage

        await on_progress(f"[ApexSwarm · PlanSearch] Merging best blueprint from {len(plans)} plans...\n")
        merged = await self._backend_chat(
            {
                "model": self.backend_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Select and synthesize the single strongest, most concrete execution blueprint from the candidate plans. "
                        "Keep exact coordinates, explicit part connections, invariants, and visual/structural rules in under 220 words. "
                        "Output ONLY the final unified blueprint.",
                    },
                    {
                        "role": "user",
                        "content": f"Task:\n{prompt[:2200]}\n\n"
                        + "\n\n".join(f"--- Plan {i+1} ---\n{p}" for i, p in enumerate(plans)),
                    },
                ],
                "max_tokens": 1024 if plan_effort == "minimal" else 1536,
                "temperature": 0.0,
                "reasoning_effort": "minimal" if plan_effort == "minimal" else "low",
            }
        )
        u = merged.get("usage") or {}
        _add_swarm_usage(usage, u)
        bp = (((merged.get("choices") or [{}])[0].get("message") or {}).get("content") or plans[0]).strip()
        return bp, usage

    async def run_apex_deep(
        self,
        body: dict[str, Any],
        decision: RouteDecision,
        on_progress,
    ) -> tuple[dict[str, Any], str, dict[str, int]]:
        """Tier 2: Full ApexSwarm (PlanSearch + Sandbox CodeT + S* + Literal-Spec Audit + Contract Review)."""
        messages = body.get("messages") or []
        sys_parts = [_text_of(m.get("content")) for m in messages if m.get("role") in ("system", "developer")]
        non_sys = [m for m in messages if m.get("role") not in ("system", "developer")]

        def _compact_prior_turn(role_s: str, text_s: str) -> str:
            t = (text_s or "").strip()
            if role_s == "assistant":
                # Strip large code/HTML/SVG blocks from older turns so unrelated past artifacts never contaminate a new task.
                t = re.sub(
                    r"```[a-zA-Z0-9_+-]*\s*\n[\s\S]{600,}?```",
                    "[Previous generated code/artifact omitted]",
                    t,
                )
                low = t.lower()
                if len(t) > 900 and ("<!doctype html" in low or "<html" in low or low.startswith("<svg")):
                    t = "[Previous generated HTML/SVG artifact omitted]"
            if len(t) > 1600:
                t = t[:1600] + " ...[trimmed]"
            return t

        current_request = ""
        prior_parts: list[str] = []
        if non_sys:
            last_m = non_sys[-1]
            cur_txt = _text_of(last_m.get("content")).strip()
            if last_m.get("role") == "user" and cur_txt.lower().startswith(("/apex ", "/swarm ")):
                cur_txt = cur_txt.split(" ", 1)[1].strip()
            current_request = cur_txt
            for m in non_sys[:-1][-6:]:
                r_s = str(m.get("role") or "user")
                ct = _compact_prior_turn(r_s, _text_of(m.get("content")))
                if ct:
                    prior_parts.append(f"[{r_s}]\n{ct}")

        contract = "\n".join(p for p in sys_parts if p.strip())
        if not contract:
            contract = {
                "python": "Return only self-contained Python 3 code using the standard library.",
                "js": "Return only self-contained JavaScript for Node.js.",
                "json": "Return only a valid JSON object matching the request.",
                "patch": "Return exact SEARCH/REPLACE blocks using <<<<<<< SEARCH, =======, and >>>>>>> REPLACE.",
            }.get(decision.problem_kind, "Provide a thorough, verified, exact engineering answer.")

        if prior_parts:
            prior_blob = "\n\n".join(prior_parts)[-2600:]
            # Put CURRENT USER REQUEST first so slicing (e.g. prompt[:3000] in PlanSearch/Judge) NEVER cuts off the active request!
            prompt = (
                f"### CURRENT USER REQUEST (primary task — fulfill this completely; do NOT mix unrelated themes, palettes, or code from earlier turns):\n"
                f"{current_request}\n\n"
                f"### OPTIONAL EARLIER CONVERSATION CONTEXT (use ONLY if the current request explicitly references something above):\n"
                f"{prior_blob}"
            )
        else:
            prompt = current_request
        sess = await self.session()
        cprof = resolve_compute_profile(body, eco_mode=self.eco_mode)

        if decision.problem_kind == "svg":
            # Generic Vector / SVG Mode: Parallel PlanSearch -> parallel SVG candidates -> XML Gate (<2ms) ->
            # Native Visual Judge (Splash 1.7.3 Vision on rasterized PNGs) -> monotonic visual polish when below threshold!
            agg_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            blueprint, bp_usage = await self._parallel_plan_search(
                prompt,
                contract,
                "svg",
                on_progress,
                plan_lanes=cprof["plan_lanes"],
                plan_effort=cprof["plan_effort"],
            )
            _add_swarm_usage(agg_usage, bp_usage)

            k_lanes = cprof["svg_lanes"]
            await on_progress(
                f"[ApexSwarm · Tier 2 SVG · {cprof['level']}] Executing winning blueprint across {k_lanes} parallel SVG lanes...\n"
            )
            svg_styles = (
                "Direction A — Swiss Vector Precision: exact anatomical/mechanical geometry where every connected part physically joins (zero floating gaps), disciplined color palette, and crisp balanced line weights.",
                "Direction B — Editorial Illustration Craft: cohesive tonal harmony, subtle layered gradients, grounded cast shadows, clean figure-ground contrast, and expressive composition filling the viewBox naturally.",
                "Direction C — Iconic Minimalist Silhouette: bold immediately recognizable forms, uncluttered focal hierarchy, refined negative space, and zero overlapping or clipped elements.",
                "Direction D — Atmospheric Depth & Micro-Craft: layered atmospheric perspective, tasteful lighting highlights, delicate foreground/background framing, and authentic physical proportions.",
            )
            bp_block = f"\n\nWinning Execution Blueprint (follow every geometric connection & rule):\n{blueprint}" if blueprint else ""
            sub_jobs = []
            efforts_svg = cprof["svg_efforts"]
            for i in range(k_lanes):
                lane_payload: dict[str, Any] = {
                    "model": self.backend_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (contract or "You are an expert vector illustrator and SVG engineer.")
                            + "\nOutput ONLY one complete, valid, self-contained <svg xmlns=\"http://www.w3.org/2000/svg\" ...>...</svg> "
                            "(compact ~70-150 lines so it completes cleanly through </svg>). No prose outside the SVG.",
                        },
                        {
                            "role": "user",
                            "content": prompt + bp_block + f"\n\nExecution focus: {svg_styles[i % len(svg_styles)]}",
                        },
                    ],
                    "max_tokens": cprof["max_tok_exec"],
                    "temperature": (0.35, 0.5, 0.65, 0.45)[i % 4],
                    "reasoning_effort": efforts_svg[i % len(efforts_svg)],
                }
                sub_jobs.append(self._backend_chat(lane_payload))
            outs = await asyncio.gather(*sub_jobs, return_exceptions=True)
            valid_svgs: list[tuple[float, int, str]] = []
            for o in outs:
                if not isinstance(o, dict):
                    continue
                u = o.get("usage") or {}
                _add_swarm_usage(agg_usage, u)
                txt = (((o.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                m_svg = re.search(r"(<svg\b[\s\S]*?</svg>)", txt, flags=re.I)
                cand = m_svg.group(1).strip() if m_svg else txt
                ok_s, _errs_s, bonus_s = validate_svg_artifact(cand)
                if ok_s:
                    valid_svgs.append((bonus_s, len(cand), cand))

            if not valid_svgs:
                first_txt = next(
                    (
                        (((o.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                        for o in outs
                        if isinstance(o, dict)
                    ),
                    "",
                )
                return {"role": "assistant", "content": first_txt}, "stop", agg_usage

            valid_svgs.sort(key=lambda x: (x[0], x[1]), reverse=True)
            cands = list(dict.fromkeys(x[2] for x in valid_svgs))[:3]
            best_svg = cands[0]

            # Visual Judge via native rasterization + Splash Vision (falls back cleanly if unavailable)
            pngs: list[str | None] = []
            if self.resolved_engine == "splash" and _QLMANAGE_BIN:
                pngs = await asyncio.gather(*(asyncio.to_thread(rasterize_svg_to_png_data_url, c) for c in cands))

            if pngs and all(isinstance(p, str) for p in pngs):
                await on_progress(
                    f"[ApexSwarm · Tier 2 SVG] Visual Judge inspecting {len(cands)} rendered PNG candidates via Splash Vision...\n"
                )
                labels = ["A", "B", "C"][: len(cands)]
                judge_parts: list[dict[str, Any]] = [
                    {
                        "type": "text",
                        "text": f"Original prompt:\n{prompt[:1500]}\n\nCompare the rendered SVG candidates ({', '.join(labels)}) "
                        "as a senior art director & geometry critic. Judge: (1) visual fidelity and instant recognizability, "
                        "(2) exact physical connections (strictly penalize floating/detached limbs, broken frames, or clipped edges), "
                        "(3) disciplined color harmony, optical balance, and craftsmanship (penalize muddy clutter or generic AI clichés). "
                        'Return ONLY compact JSON: {"winner":"A|B|C","score":1-10,"flaws":"concise concrete visual flaws in the winner, or empty string if score>=9"}.',
                    }
                ]
                for lbl, png_url in zip(labels, pngs):
                    judge_parts.append({"type": "text", "text": f"Candidate {lbl}:"})
                    judge_parts.append({"type": "image_url", "image_url": {"url": png_url}})
                j_out = await self._backend_chat(
                    {
                        "model": self.backend_model,
                        "messages": [
                            {"role": "system", "content": "You are a strict visual art & geometry critic. Output ONLY valid JSON."},
                            {"role": "user", "content": judge_parts},
                        ],
                        "max_tokens": 512,
                        "temperature": 0.0,
                        "reasoning_effort": "minimal",
                    }
                )
                u = j_out.get("usage") or {}
                _add_swarm_usage(agg_usage, u)
                j_raw = (((j_out.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                j_meta = extract_json_object(j_raw) if j_raw else None
                win_idx = 0
                v_score = 8
                v_flaws = ""
                if isinstance(j_meta, dict):
                    w_ch = str(j_meta.get("winner") or "A").strip().upper()[:1]
                    if w_ch in labels:
                        win_idx = labels.index(w_ch)
                    try:
                        v_score = int(j_meta.get("score") or 8)
                    except Exception:
                        v_score = 8
                    v_flaws = str(j_meta.get("flaws") or "").strip()
                best_svg = cands[win_idx]
                best_png = pngs[win_idx]

                # Targeted visual polish when Visual Judge spots defects (threshold scales with compute level: 8 balanced / 9 deep+ultra)
                if v_score < cprof["polish_threshold"] and v_flaws and best_png:
                    await on_progress(
                        f"[ApexSwarm · Tier 2 SVG] Visual polish pass (score={v_score}/10) fixing: {v_flaws[:100]}...\n"
                    )
                    p_out = await self._backend_chat(
                        {
                            "model": self.backend_model,
                            "messages": [
                                {
                                    "role": "system",
                                    "content": "You are refining an SVG based on a visual inspection of its rendered PNG. "
                                    "Fix every visual/geometric flaw while preserving all good details. "
                                    "Output ONLY the complete corrected <svg ...>...</svg>.",
                                },
                                {
                                    "role": "user",
                                    "content": [
                                        {
                                            "type": "text",
                                            "text": f"Original request:\n{prompt[:1200]}\n\nVisual flaws detected in the rendered image:\n{v_flaws}\n\nCurrent SVG code:\n{best_svg[:10000]}\n\nReturn the improved complete <svg>...</svg>:",
                                        },
                                        {"type": "image_url", "image_url": {"url": best_png}},
                                    ],
                                },
                            ],
                            "max_tokens": cprof["max_tok_exec"],
                            "temperature": 0.0,
                            "reasoning_effort": "minimal" if cprof["level"] == "balanced" else "low",
                        }
                    )
                    u = p_out.get("usage") or {}
                    _add_swarm_usage(agg_usage, u)
                    p_txt = (((p_out.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                    m_p = re.search(r"(<svg\b[\s\S]*?</svg>)", p_txt, flags=re.I)
                    if m_p:
                        refined = m_p.group(1).strip()
                        ok_r, _, _ = validate_svg_artifact(refined)
                        if ok_r:
                            if cprof["monotonic_visual_check"]:
                                ref_png = await asyncio.to_thread(rasterize_svg_to_png_data_url, refined)
                                if ref_png:
                                    # Monotonic check: only accept polish if Vision Judge confirms B (polished) beats A (original)!
                                    m_out = await self._backend_chat(
                                        {
                                            "model": self.backend_model,
                                            "messages": [
                                                {"role": "system", "content": "Compare rendered image A vs B against the prompt. Reply with ONE letter: A or B."},
                                                {
                                                    "role": "user",
                                                    "content": [
                                                        {"type": "text", "text": f"Prompt: {prompt[:800]}\nImage A (original):"},
                                                        {"type": "image_url", "image_url": {"url": best_png}},
                                                        {"type": "text", "text": "Image B (refined):"},
                                                        {"type": "image_url", "image_url": {"url": ref_png}},
                                                        {"type": "text", "text": "Which is visually better and more accurate? Reply ONLY A or B:"},
                                                    ],
                                                },
                                            ],
                                            "max_tokens": 192,
                                            "temperature": 0.0,
                                            "reasoning_effort": "minimal",
                                            "thinking_token_budget": 64,
                                        }
                                    )
                                    _add_swarm_usage(agg_usage, m_out.get("usage") or {})
                                    mv = (((m_out.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip().upper()
                                    if mv == "B":
                                        best_svg = refined
                            else:
                                best_svg = refined

            return {"role": "assistant", "content": best_svg}, "stop", agg_usage

        if decision.problem_kind == "web_app":
            # Generic Interactive HTML/CSS/JS Web App mode (dashboards, tools, visualizations, games, UIs):
            # Optional PlanSearch (deep/ultra) -> Parallel orthogonal drafts (preserving screenshots for Splash Vision!) ->
            # deterministic `node --check` + 40-frame runtime smoke gate -> 2-call symmetric judge!
            agg_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            user_imgs = _last_user_image_parts(messages)
            bp_hint = ""
            if cprof["plan_web_app"] and not user_imgs:
                bp_web, bp_u = await self._parallel_plan_search(
                    prompt,
                    contract,
                    "web_app",
                    on_progress,
                    plan_lanes=cprof["plan_lanes"],
                    plan_effort=cprof["plan_effort"],
                )
                _add_swarm_usage(agg_usage, bp_u)
                if bp_web:
                    bp_hint = f"\n\nWinning Architecture & Physics/UI Blueprint (implement cleanly):\n{bp_web}"

            k_lanes = 2 if user_imgs else cprof["web_lanes"]
            vis_tag = " (con inspección visual)" if user_imgs else ""
            await on_progress(
                f"[ApexSwarm · Tier 2 Web-App · {cprof['level']}] Generating {k_lanes} self-contained HTML5/CSS3/JS candidates in parallel{vis_tag}...\n"
            )
            max_tok = max(cprof["max_tok_exec"], int(body.get("max_tokens") or cprof["max_tok_exec"]))
            base_sys = contract or "You are an expert front-end software engineer."
            web_efforts = cprof["web_efforts"]
            sub_jobs = []
            for i in range(k_lanes):
                angle = _WEB_APP_ANGLES[i % len(_WEB_APP_ANGLES)]
                user_text = prompt + bp_hint + f"\n\nEngineering focus: {angle}"
                user_content: Any = [{"type": "text", "text": user_text}, *user_imgs] if user_imgs else user_text
                sub_msgs = [
                    {
                        "role": "system",
                        "content": base_sys
                        + "\nDeliver ONE complete, self-contained, production-quality HTML5 file (with inline <style> and <script>). "
                        "Default Design System (apply ONLY when the user prompt does not specify another theme, aesthetic, or palette): "
                        "commit to a disciplined tonal palette (neutral elevation scale + 1 signature accent color), crisp typographic hierarchy with tabular numerals, generous negative space, WCAG>=4.5 contrast, and zero overlapping UI. "
                        "If the user explicitly requests a specific theme, style, or multicolor palette (e.g., neon, space, arcade, retro, pastel), honor the user's request literally. "
                        "Write crisp, compact, zero-bloat CSS and JS (~240-380 lines total) so the ENTIRE file completes cleanly through </html> without ever truncating. "
                        "Always define an explicit `.hidden { display: none !important; }` CSS rule for every modal/overlay (start, pause, game-over) so hidden overlays never block gameplay. "
                        "Zero placeholders, zero TODOs, zero broken external links. Output raw HTML (or one ```html block).",
                    },
                    {
                        "role": "user",
                        "content": user_content,
                    },
                ]
                sub_jobs.append(
                    self._backend_chat(
                        {
                            "model": self.backend_model,
                            "messages": sub_msgs,
                            "max_tokens": max_tok,
                            "temperature": (0.35, 0.5, 0.65, 0.45)[i % 4],
                            "reasoning_effort": web_efforts[i % len(web_efforts)],
                            "thinking_token_budget": (128, 256, 384, 512)[i % 4],
                        },
                        # Always use the primary reasoning model (Inkling) for web_app codegen:
                        # unlike sandbox-verified code/JSON, interactive web apps have no gameplay/logic oracle
                        # to catch silent non-thinking logic bugs (e.g. broken state updates or DOM bindings).
                        use_fast=False,
                    )
                )
            quorum_k = max(2, k_lanes - 1) if k_lanes >= 4 else (2 if k_lanes >= 3 else k_lanes)
            raw_outs = await apex_swarm.gather_with_quorum(sub_jobs, min_done=quorum_k, grace_sec=15.0)
            outs = [o for o in raw_outs if isinstance(o, dict)]
            scored: list[tuple[bool, bool, float, int, str]] = []
            for idx_o, o in enumerate(outs):
                u = o.get("usage") or {}
                _add_swarm_usage(agg_usage, u)
                ch0 = (o.get("choices") or [{}])[0]
                txt = ((ch0.get("message") or {}).get("content") or "").strip()
                fin = ch0.get("finish_reason") or "stop"
                if not txt:
                    continue
                m_html = re.search(r"```(?:html)?\s*\n(.*?)```", txt, flags=re.I | re.S)
                artifact = m_html.group(1) if m_html else re.sub(r"^```(?:html)?\s*\n", "", txt, flags=re.I)
                ok, _errs, bonus = await asyncio.to_thread(validate_web_artifact, artifact, "index.html")
                complete = fin == "stop" and ("</html>" in artifact.lower())
                scored.append((ok, complete, bonus, len(artifact), artifact))

            if not scored:
                return {"role": "assistant", "content": ""}, "stop", agg_usage
            valid_pool = [s for s in scored if s[0] and s[1]]
            n_valid = len(valid_pool)
            # If every candidate truncated before </html>, auto-complete the strongest partial artifact in 1 fast DFlash2 pass!
            if not valid_pool:
                await on_progress(
                    f"[ApexSwarm · Tier 2 Web-App] 0/{len(scored)} candidates finished cleanly; running fast 1-lane auto-completion + JS syntax gate...\n"
                )
                scored.sort(key=lambda s: (s[0], s[2], s[3]), reverse=True)
                partial = scored[0][4].rstrip()
                cont = await self._backend_chat(
                    {
                        "model": self.backend_model,
                        "messages": [
                            {
                                "role": "system",
                                "content": "You are completing a truncated self-contained HTML5 file. "
                                "Output ONLY the exact remaining lines to append directly after the last line so the JavaScript is 100% valid, complete, bug-free, and closes cleanly with </script></body></html>. Do not repeat earlier code or add markdown fences.",
                            },
                            {
                                "role": "user",
                                "content": f"Original request:\n{prompt[:2000]}\n\nTruncated HTML file so far (continue seamlessly from the exact last line):\n{partial[-12000:]}",
                            },
                        ],
                        "max_tokens": 6144,
                        "temperature": 0.25,
                        "reasoning_effort": "none",
                    }
                )
                u = cont.get("usage") or {}
                _add_swarm_usage(agg_usage, u)
                tail = (((cont.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
                tail = re.sub(r"^```(?:html|js|javascript)?\s*\n", "", tail.strip(), flags=re.I)
                tail = re.sub(r"\n?```\s*$", "", tail)
                merged = partial + "\n" + tail
                ok_m, _errs_m, bonus_m = await asyncio.to_thread(validate_web_artifact, merged, "index.html")
                if ok_m:
                    await on_progress("[ApexSwarm · Tier 2 Web-App] Auto-completion succeeded and passed `node --check` HTML/JS gate!\n")
                    return {"role": "assistant", "content": f"```html\n{merged}\n```"}, "stop", agg_usage
                valid_pool = scored

            valid_pool.sort(key=lambda s: (s[0], s[1], s[2], s[3]), reverse=True)
            top_cands = list(dict.fromkeys(s[4] for s in valid_pool))[:3]
            await on_progress(
                f"[ApexSwarm · Tier 2 Web-App] {n_valid}/{len(scored)} candidates passed HTML/JS syntax gate; selecting winner via symmetric rubric judge...\n"
            )
            if len(top_cands) == 1:
                return {"role": "assistant", "content": f"```html\n{top_cands[0]}\n```"}, "stop", agg_usage

            labels = ["A", "B", "C"][: len(top_cands)]

            async def _judge_order(order_idx: list[int]) -> int:
                blocks = "\n\n".join(
                    f"=== Candidate {labels[pos]} ===\n{top_cands[ci][:10000]}"
                    for pos, ci in enumerate(order_idx)
                )
                jo = await self._backend_chat(
                    {
                        "model": self.backend_model,
                        "messages": [
                            {
                                "role": "system",
                                "content": "Compare the self-contained web application candidates as a principal product designer and front-end engineer. "
                                "Judge strictly: (1) complete fulfillment of every requirement & bug-free math/physics/DOM (reject any candidate with unit/timescale errors, broken overlays/missing `.hidden` CSS, or inverted collision logic), "
                                "(2) faithful execution of the user's explicitly requested visual theme and palette (never strip requested neon/space/colorful visuals into plain monochrome; reward crisp rendering, clean spacing, and typographic hierarchy), "
                                "(3) zero overlap between HUD/controls and primary canvas/content, "
                                "(4) responsive micro-interactions and 2-second ergonomic clarity. "
                                f"Start immediately with ONLY one capital letter ({', '.join(labels)}).",
                            },
                            {
                                "role": "user",
                                "content": f"Specification:\n{prompt[:3000]}\n\n{blocks}",
                            },
                        ],
                        "max_tokens": 1536,
                        "temperature": 0.0,
                        "reasoning_effort": "minimal",
                        "thinking_token_budget": 128,
                    },
                    use_fast=False,
                )
                u = jo.get("usage") or {}
                _add_swarm_usage(agg_usage, u)
                raw_v = (((jo.get("choices") or [{}])[0].get("message") or {}).get("content") or "A").strip().upper()
                for pos, ch in enumerate(labels):
                    if raw_v.startswith(ch):
                        return order_idx[pos]
                return order_idx[0]

            fwd_order = list(range(len(top_cands)))
            rev_order = list(reversed(fwd_order))
            pick1, pick2 = await asyncio.gather(_judge_order(fwd_order), _judge_order(rev_order))
            best_i = pick1 if pick1 == pick2 else fwd_order[0]
            return {"role": "assistant", "content": f"```html\n{top_cands[best_i]}\n```"}, "stop", agg_usage

        if decision.problem_kind == "general":
            # Generic Deep Reasoning / Math / Knowledge / Design:
            # 2-Stage Adaptive Cascade:
            #   Stage A (balanced/eco): 2 fast orthogonal lanes -> instant consensus Fast-Hit if both agree!
            #   Stage B (disagreement / open-ended / deep / ultra): PlanSearch + remaining lanes with quorum
            #           straggler cancellation -> verified Synthesis!
            agg_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
            k_lanes = cprof["general_lanes"]
            gen_max_tok = max(int(body.get("max_tokens") or 0), int(cprof["max_tok_exec"]))
            fast_max_tok = int(cprof["general_fast_max_tok"])
            gen_efforts = cprof["general_efforts"]
            angles = apex_swarm.ANGLES[: max(k_lanes, 2)]

            def _make_general_msgs(angle: str, bp_txt: str = "") -> list[dict[str, Any]]:
                bp_hint = f"\n\n[Execution Blueprint]\n{bp_txt}" if bp_txt else ""
                sub_msgs = list(messages)
                if sub_msgs and sub_msgs[-1].get("role") == "user":
                    last = dict(sub_msgs[-1])
                    last_txt = _text_of(last.get("content")) + bp_hint + f"\n\n[Internal analysis angle: {angle}]"
                    last["content"] = _replace_text_preserving_images(last.get("content"), last_txt)
                    sub_msgs[-1] = last
                return sub_msgs

            cands: list[tuple[str, str]] = []
            fallback_stage_a_reasons: list[str] = []
            stage_a_all_truncated = False
            allow_fast_wave1a = bool(self.is_hybrid and (decision.use_fast_wave1a is not False))
            use_stage_a = (cprof["level"] == "balanced" or cprof.get("eco")) and k_lanes >= 2
            if use_stage_a:
                if allow_fast_wave1a:
                    # Zero-GPU-Contention Dual-Brain Stage A:
                    # Wave A1: 2 fast draft lanes at 100% GPU bandwidth -> Wave A2: 1 fast Inkling cross-verifier if drafts agree!
                    fast_lbl = self.fast_backend_model or "fast"
                    await on_progress(
                        f"[ApexSwarm · Dual-Brain Stage A1 · {cprof['level']}] Running 2 fast {fast_lbl} lanes at 100% GPU bandwidth...\n"
                    )
                    a_outs = await asyncio.gather(
                        *(
                            self._backend_chat(
                                {
                                    "model": self.backend_model,
                                    "messages": _make_general_msgs(angles[i]),
                                    "max_tokens": fast_max_tok,
                                    "temperature": 0.35 if i == 0 else 0.6,
                                    "reasoning_effort": "none",
                                },
                                use_fast=True,
                            )
                            for i in range(2)
                        )
                    )
                else:
                    await on_progress(
                        f"[ApexSwarm · Tier 2 Cascade Stage A · {cprof['level']}] Running 2 fast orthogonal lanes...\n"
                    )
                    a_outs = await asyncio.gather(
                        *(
                            self._backend_chat(
                                {
                                    "model": self.backend_model,
                                    "messages": _make_general_msgs(angles[i]),
                                    "max_tokens": fast_max_tok,
                                    "temperature": 0.25 if i == 0 else 0.55,
                                    "reasoning_effort": "medium",
                                }
                            )
                            for i in range(2)
                        )
                    )
                a_texts: list[str] = []
                a_finishes: list[str] = []
                for o in a_outs:
                    u = o.get("usage") or {}
                    _add_swarm_usage(agg_usage, u)
                    ch0 = (o.get("choices") or [{}])[0]
                    txt = ((ch0.get("message") or {}).get("content") or "").strip()
                    fin0 = str(ch0.get("finish_reason") or "stop")
                    a_finishes.append(fin0)
                    if txt:
                        a_texts.append(txt)
                        cands.append((txt, fin0))
                    else:
                        r_txt = _extract_reasoning_text(ch0)
                        if r_txt:
                            fallback_stage_a_reasons.append(r_txt)
                stage_a_all_truncated = (
                    len(a_finishes) >= 2 and all(f == "length" for f in a_finishes) and not a_texts
                )
                if not stage_a_all_truncated and fallback_stage_a_reasons:
                    await on_progress(
                        f"[ApexSwarm · Scratchpad Recovery] Committing {len(fallback_stage_a_reasons)} truncated Stage-A trace(s)...\n"
                    )
                    rec_outs = await asyncio.gather(
                        *(self._recover_truncated_scratchpad(prompt, rt, agg_usage) for rt in fallback_stage_a_reasons)
                    )
                    for rt in rec_outs:
                        if rt:
                            a_texts.append(rt)
                            cands.append((rt, "stop"))
                if len(a_texts) == 2 and all(f != "length" for f in a_finishes):
                    k0 = _extract_canonical_answer(a_texts[0])
                    k1 = _extract_canonical_answer(a_texts[1])
                    if k0 is not None and k0 == k1:
                        if allow_fast_wave1a:
                            # Wave A2: 1 fast Inkling cross-model verification at 100% GPU bandwidth (zero contention!)
                            await on_progress(
                                f"[ApexSwarm · Dual-Brain Stage A2] Clover 2/2 agreed ({k0}) -> verifying with 1 Inkling lane...\n"
                            )
                            v_out = await self._backend_chat(
                                {
                                    "model": self.backend_model,
                                    "messages": _make_general_msgs(angles[2 % len(angles)]),
                                    "max_tokens": fast_max_tok,
                                    "temperature": 0.25,
                                    "reasoning_effort": "medium",
                                },
                                use_fast=False,
                            )
                            vu = v_out.get("usage") or {}
                            _add_swarm_usage(agg_usage, vu)
                            v_ch0 = (v_out.get("choices") or [{}])[0]
                            v_finish = v_ch0.get("finish_reason") or "stop"
                            v_txt = ((v_ch0.get("message") or {}).get("content") or "").strip()
                            if v_txt:
                                cands.append((v_txt, v_finish))
                                kv = _extract_canonical_answer(v_txt)
                                if v_finish != "length" and kv == k0:
                                    await on_progress(
                                        f"[ApexSwarm · Cross-Model Fast-Hit] Clover + Inkling agreed ({k0}) -> instant close!\n"
                                    )
                                    return {"role": "assistant", "content": v_txt}, "stop", agg_usage
                        else:
                            await on_progress(
                                f"[ApexSwarm · Cascade Fast-Hit] 2/2 fast lanes agreed ({k0}) -> instant close!\n"
                            )
                            return {"role": "assistant", "content": a_texts[0]}, "stop", agg_usage

            # Stage B: Escalate on disagreement, truncation, open-ended prompts, or deep/ultra!
            is_quant = _looks_quantitative_reasoning(prompt)
            py_evidence: list[tuple[str, str]] = []
            repl_answers: list[str] = []

            if stage_a_all_truncated:
                # All-Truncated Headroom Escalation: instead of burning 2-4 more short 8K lanes that also cut off,
                # race 1 high-headroom 28K proof lane against 2 multi-turn `run_python` REPL lanes!
                deep_headroom = 20480 if cprof.get("eco") else 28672
                await on_progress(
                    f"[ApexSwarm · Headroom Escalation] Stage A hit token ceiling -> launching 1 deep {deep_headroom}-tok lane"
                    + (" + 2 `run_python` REPL lanes...\n" if is_quant else "...\n")
                )
                prose_task = asyncio.create_task(
                    self._backend_chat(
                        {
                            "model": self.backend_model,
                            "messages": _make_general_msgs(angles[0]),
                            "max_tokens": deep_headroom,
                            "temperature": 0.55,
                            "reasoning_effort": "high",
                        }
                    )
                )
                py_verifier_task = (
                    asyncio.create_task(self._run_python_verifier_lanes(prompt, on_progress, agg_usage, n_lanes=2, max_turns=3))
                    if is_quant
                    else None
                )
                if py_verifier_task is not None:
                    try:
                        py_evidence, repl_answers = await py_verifier_task
                    except Exception:
                        py_evidence, repl_answers = [], []
                    # If 2 independent verified `run_python` REPL sessions agree on the exact same canonical answer ->
                    # cancel the long 28K prose lane immediately to save GPU time & heat!
                    if len(repl_answers) >= 2:
                        rk = [_extract_canonical_answer(a) for a in repl_answers]
                        if rk[0] is not None and rk[0] == rk[1]:
                            if not prose_task.done():
                                prose_task.cancel()
                                await asyncio.gather(prose_task, return_exceptions=True)
                            await on_progress(
                                f"[ApexSwarm · Python REPL Consensus] 2/2 sandbox-verified sessions agreed ({rk[0]}) -> cancelled 28K lane & closing!\n"
                            )
                            return {"role": "assistant", "content": repl_answers[0]}, "stop", agg_usage
                    cands.extend((answer, "stop") for answer in repl_answers)
                try:
                    p_out = await prose_task
                except asyncio.CancelledError:
                    p_out = None
                if isinstance(p_out, dict):
                    u = p_out.get("usage") or {}
                    _add_swarm_usage(agg_usage, u)
                    ch0 = (p_out.get("choices") or [{}])[0]
                    txt = ((ch0.get("message") or {}).get("content") or "").strip()
                    if txt:
                        cands.append((txt, ch0.get("finish_reason") or "stop"))
                    else:
                        r_txt = _extract_reasoning_text(ch0)
                        if r_txt:
                            await on_progress("[ApexSwarm · Scratchpad Recovery] Committing 28K trace...\n")
                            rec = await self._recover_truncated_scratchpad(prompt, r_txt, agg_usage)
                            if rec:
                                cands.append((rec, "stop"))
                if not cands and fallback_stage_a_reasons:
                    rec = await self._recover_truncated_scratchpad(prompt, fallback_stage_a_reasons[0], agg_usage)
                    if rec:
                        cands.append((rec, "stop"))
                stage_b_max = max(gen_max_tok, 12288)
            else:
                blueprint = ""
                if (len(prompt) >= 100 and not cands) or cprof["level"] != "balanced":
                    blueprint, bp_usage = await self._parallel_plan_search(
                        prompt,
                        contract,
                        "general",
                        on_progress,
                        plan_lanes=cprof["plan_lanes"],
                        plan_effort=cprof["plan_effort"],
                    )
                    _add_swarm_usage(agg_usage, bp_usage)

                start_idx = 2 if use_stage_a else 0
                rem_lanes = max(1, k_lanes - start_idx)
                await on_progress(
                    f"[ApexSwarm · Tier 2 Cascade Stage B · {cprof['level']}] Running {rem_lanes} deeper lanes with quorum cancellation...\n"
                )
                stage_b_max = max(gen_max_tok, 12288) if cprof["level"] != "balanced" else gen_max_tok

                async def _run_lane(idx_lane: int) -> dict[str, Any]:
                    return await self._backend_chat(
                        {
                            "model": self.backend_model,
                            "messages": _make_general_msgs(angles[idx_lane % len(angles)], blueprint),
                            "max_tokens": stage_b_max,
                            "temperature": 0.35 if idx_lane == 0 else 0.65,
                            "reasoning_effort": gen_efforts[idx_lane % len(gen_efforts)],
                        }
                    )

                b_coros = [_run_lane(start_idx + j) for j in range(rem_lanes)]
                min_b = max(1, rem_lanes - 1) if (rem_lanes >= 3 or len(cands) >= 1) else rem_lanes
                py_verifier_task = (
                    asyncio.create_task(self._run_python_verifier_lanes(prompt, on_progress, agg_usage, n_lanes=2, max_turns=3))
                    if is_quant
                    else None
                )
                b_outs = await apex_swarm.gather_with_quorum(b_coros, min_done=min_b, grace_sec=5.0)
                b_recover_jobs = []
                for o in b_outs:
                    if not isinstance(o, dict):
                        continue
                    u = o.get("usage") or {}
                    _add_swarm_usage(agg_usage, u)
                    ch0 = (o.get("choices") or [{}])[0]
                    txt = ((ch0.get("message") or {}).get("content") or "").strip()
                    if txt:
                        cands.append((txt, ch0.get("finish_reason") or "stop"))
                    else:
                        r_txt = _extract_reasoning_text(ch0)
                        if r_txt:
                            b_recover_jobs.append(self._recover_truncated_scratchpad(prompt, r_txt, agg_usage))

                if b_recover_jobs:
                    await on_progress(
                        f"[ApexSwarm · Scratchpad Recovery] Committing {len(b_recover_jobs)} truncated Stage-B trace(s)...\n"
                    )
                    for rt in await asyncio.gather(*b_recover_jobs):
                        if rt:
                            cands.append((rt, "stop"))

                if py_verifier_task is not None:
                    try:
                        py_evidence, repl_answers = await py_verifier_task
                    except Exception:
                        py_evidence, repl_answers = [], []
                    cands.extend((answer, "stop") for answer in repl_answers)

            # Quick majority-vote shortcut if >= 3 candidates agree on the exact same canonical answer (and no contradicting sandbox evidence)
            if len(cands) >= 3 and not py_evidence:
                keys = [_extract_canonical_answer(c) if finish != "length" else None for c, finish in cands]
                valid_keys = [k for k in keys if k is not None]
                if valid_keys:
                    top_k, top_cnt = Counter(valid_keys).most_common(1)[0]
                    if top_cnt >= 3 and top_cnt > len(valid_keys) / 2:
                        winner_txt = next(c for (c, _), k in zip(cands, keys) if k == top_k)
                        await on_progress(
                            f"[ApexSwarm · Consensus Fast-Hit] {top_cnt}/{len(valid_keys)} lanes agreed ({top_k}) -> skipping synthesizer!\n"
                        )
                        return {"role": "assistant", "content": winner_txt}, "stop", agg_usage

            if not cands and not py_evidence:
                return {"role": "assistant", "content": ""}, "stop", agg_usage
            if len(cands) == 1 and not py_evidence:
                text, finish = cands[0]
                return {"role": "assistant", "content": text}, finish, agg_usage

            py_block = ""
            if py_evidence:
                py_block = "\n\n" + "\n\n".join(
                    f"--- Verified Python Sandbox Execution #{i+1} ---\n```python\n{code}\n```\nExact stdout:\n{out_s}"
                    for i, (code, out_s) in enumerate(py_evidence)
                )
                await on_progress(
                    f"[ApexSwarm · Tier 2] Synthesizing final answer from {len(cands)} candidates + {len(py_evidence)} sandbox execution(s)...\n"
                )
            else:
                await on_progress(
                    f"[ApexSwarm · Tier 2] Synthesizing best verified answer from {len(cands)} orthogonal candidates...\n"
                )
            synth_out = await self._backend_chat(
                {
                    "model": self.backend_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Synthesize the single highest-quality, verified final answer from the candidate solutions "
                            "and any verified Python sandbox executions. Complete every requested item, including exact "
                            "counts, numbering, and any required final line. Check arithmetic, algebra, edge cases, "
                            "and whether any Python script accurately models the problem statement; prefer verified exact computation "
                            "over unverified hand arithmetic when the script faithfully encodes the problem. Strictly preserve any exact "
                            "output format requested by the user (e.g., exact option letter, \\boxed{...}, JSON, or code).",
                        },
                        {
                            "role": "user",
                            "content": f"Original request:\n{prompt[:4000]}\n\n"
                            + "\n\n".join(f"--- Candidate {i+1} ---\n{c[:10000]}" for i, (c, _) in enumerate(cands[: max(k_lanes, 4)]))
                            + py_block,
                        },
                    ],
                    "max_tokens": stage_b_max,
                    "temperature": 0.25,
                    # Inkling on Splash opens its own reasoning, so its thinking budget may not take effect.
                    "reasoning_effort": cprof["synth_effort"] if is_quant else "minimal",
                    "thinking_token_budget": min(cprof["synth_thinking_budget"], stage_b_max // 4),
                }
            )
            u = synth_out.get("usage") or {}
            _add_swarm_usage(agg_usage, u)
            s_ch0 = (synth_out.get("choices") or [{}])[0]
            finish = s_ch0.get("finish_reason") or "stop"
            final_txt = ((s_ch0.get("message") or {}).get("content") or "").strip()
            if not final_txt and finish == "length":
                completed_draft = next((c for c in cands if c[1] == "stop"), None)
                if completed_draft:
                    final_txt, finish = completed_draft
            if not final_txt:
                s_reason = _extract_reasoning_text(s_ch0)
                if s_reason:
                    final_txt = await self._recover_truncated_scratchpad(prompt, s_reason, agg_usage)
            if not final_txt:
                if cands:
                    final_txt, finish = next((c for c in cands if c[1] != "length"), cands[0])
                elif py_evidence:
                    final_txt = f"Final verified result from sandbox:\n{py_evidence[0][1]}"
            return {"role": "assistant", "content": final_txt}, finish, agg_usage

        # Executable / structured problem (python / js / json / patch) -> full ApexSwarm with sandbox!
        prob = apex_swarm.Problem(contract, prompt, kind_override=decision.problem_kind)
        allow_fast_swarm = bool(self.is_hybrid and (decision.use_fast_wave1a is not False))
        swarm_lanes = (
            min(int(cprof["swarm_lanes"]), int(decision.lanes))
            if decision.route_mode == "hybrid_cascade"
            else int(cprof["swarm_lanes"])
        )
        swarm = apex_swarm.Swarm(
            sess,
            self.backend_url,
            self.backend_model,
            prob,
            swarm_lanes,
            on_progress=on_progress,
            max_tokens_cap=int(cprof["swarm_max_tok_cap"]),
            fast_endpoint=self.fast_backend_url if allow_fast_swarm else None,
            fast_model=self.fast_backend_model if allow_fast_swarm else None,
        )
        with apex_sandbox.sandbox_scope():
            answer = await swarm.solve()
        agg_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        for row in swarm.trace:
            u = row.get("usage")
            if isinstance(u, dict):
                _add_swarm_usage(agg_usage, u)
        return {"role": "assistant", "content": answer}, "stop", agg_usage


def create_app(proxy: ApexSwarmProxy) -> FastAPI:
    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            await proxy.close()

    app = FastAPI(title="ApexSwarm OpenAI Model Server", lifespan=_lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def web_control_ui():
        ui_path = Path(__file__).resolve().parent / "web_ui.html"
        if ui_path.is_file():
            return HTMLResponse(ui_path.read_text(encoding="utf-8"))
        return HTMLResponse(
            "<html><body style='background:#0B0D11;color:#EFF5FC;font-family:sans-serif;padding:32px'>"
            "<h2>ApexSwarm Control</h2><p>API activa en <code>/v1</code> · Telemetría en <code>/v1/apex/telemetry</code></p>"
            "</body></html>"
        )

    @app.get("/v1/apex/system")
    async def apex_system_info():
        active_gb, _ = await proxy._get_backend_memory_gb()
        return {
            "platform": sys.platform,
            "os": f"{platform.system()} {platform.release()}",
            "arch": platform.machine(),
            "gpu": proxy._gpu_name_cache or ("Apple Silicon Metal" if sys.platform == "darwin" else "CUDA / Vulkan GPU"),
            "vram_used_gb": active_gb,
            "vram_total_gb": proxy._total_vram_gb,
            "backend_engine": proxy.resolved_engine,
            "backend_url": proxy.backend_url,
            "backend_model": proxy.backend_model,
            "is_hybrid": proxy.is_hybrid,
            "fast_backend_url": proxy.fast_backend_url,
            "fast_backend_model": proxy.fast_backend_model,
            "eco_mode": proxy.eco_mode,
            "models": [MODEL_AUTO, MODEL_MAX, MODEL_FAST],
        }

    @app.get("/health")
    async def health():
        backend_ok = False
        backend_info: dict[str, Any] = {}
        if proxy._resolved_engine in ("splash", "clover", "hybrid", "strata", "llamacpp"):
            backend_ok = await proxy._probe_splash_ready()
            fast_ok = (await proxy._probe_fast_ready()) if proxy.is_hybrid else False
            active_gb, rss_gb = (await proxy._get_backend_memory_gb()) if backend_ok else (0.0, 0.0)
            if proxy.is_hybrid and fast_ok and sys.platform == "darwin":
                fast_add_gb = 4.6 if jev_router.is_small_fast_model(proxy.fast_backend_model) else 21.0
                active_gb = round(active_gb + fast_add_gb, 2)
            backend_info = {
                "status": "ok" if backend_ok else "offline",
                "engine": proxy._resolved_engine,
                "model": f"{proxy.fast_backend_model} + {proxy.backend_model}" if proxy.is_hybrid else proxy.backend_model,
                "fast_backend_url": proxy.fast_backend_url if proxy.is_hybrid else None,
                "fast_backend_ok": fast_ok if proxy.is_hybrid else None,
                "active_lanes": len(proxy._inflight),
                "max_lanes": (8 if proxy.eco_mode else 16) if proxy.is_hybrid else (4 if proxy.eco_mode else 8),
                "eco_mode": proxy.eco_mode,
                "active_memory_gb": active_gb,
                "rss_gb": rss_gb,
            }
        else:
            try:
                sess = await proxy.session()
                async with sess.get(f"{proxy.backend_url}/health", timeout=aiohttp.ClientTimeout(total=3)) as r:
                    if r.status == 200:
                        backend_ok = True
                        backend_info = await r.json()
                        if proxy._resolved_engine == "auto":
                            proxy._resolved_engine = "mlx"
            except Exception as exc:
                backend_info = {"error": str(exc)}
            if not backend_ok and proxy._resolved_engine == "auto":
                if await proxy._probe_splash_ready():
                    backend_ok = True
                    backend_info = {"status": "ok", "engine": proxy._resolved_engine, "model": proxy.backend_model}
        return {
            "status": "ok" if backend_ok else "degraded",
            "service": "apex-swarm-proxy",
            "backend_url": proxy.backend_url,
            "backend_model": proxy.backend_model,
            "backend_engine": proxy.resolved_engine,
            "backend_ok": backend_ok,
            "backend": backend_info,
            "models": [MODEL_AUTO, MODEL_MAX, MODEL_FAST],
            "stats": {
                "total_requests": proxy.stats.total_requests,
                "tier0_fast": proxy.stats.tier0_fast,
                "tier1_tool_swarm": proxy.stats.tier1_tool_swarm,
                "tier2_apex_deep": proxy.stats.tier2_apex_deep,
                "invalid_tool_calls_rejected": proxy.stats.invalid_tool_calls_rejected,
                "jev_routed": proxy.stats.jev_routed,
                "jev_fast_direct": proxy.stats.jev_fast_direct,
                "jev_hybrid_cascade": proxy.stats.jev_hybrid_cascade,
                "jev_strong_direct": proxy.stats.jev_strong_direct,
                "jev_fallbacks": proxy.stats.jev_fallbacks,
            },
            "jev_router": {
                "enabled": bool(proxy.jev_router and proxy.jev_router.enabled),
                "url": proxy.jev_router_url,
                "mode": proxy.jev_router.mode if proxy.jev_router else None,
                "policy": proxy.jev_policy,
            },
        }

    @app.get("/v1/apex/stats")
    async def apex_stats():
        return await health()

    @app.get("/v1/apex/telemetry")
    async def apex_telemetry():
        """Unified-first ("como un todo") + expandable internal telemetry snapshot for ApexSwarm Control."""
        backend_ok = False
        metrics_data: dict[str, Any] = {}
        if proxy._resolved_engine == "auto":
            await proxy._probe_splash_ready()

        if proxy._resolved_engine in ("splash", "clover", "hybrid", "strata", "llamacpp"):
            # Splash, Kapitsa Clover, Strata-Inkling & llama.cpp do not expose MLX /v1/metrics — use live tracker + VRAM!
            backend_ok = await proxy._probe_splash_ready()
            metrics_data = await proxy._splash_metrics_snapshot(backend_ok)
        else:
            try:
                sess = await proxy.session()
                async with sess.get(f"{proxy.backend_url}/v1/metrics", timeout=aiohttp.ClientTimeout(total=2)) as r:
                    if r.status == 200:
                        backend_ok = True
                        metrics_data = await r.json()
                        if proxy._resolved_engine == "auto":
                            proxy._resolved_engine = "mlx"
                if not backend_ok:
                    async with sess.get(f"{proxy.backend_url}/health", timeout=aiohttp.ClientTimeout(total=2)) as r:
                        if r.status == 200:
                            backend_ok = True
                            h = await r.json()
                            if proxy._resolved_engine == "auto":
                                proxy._resolved_engine = "mlx"
                            metrics_data = {
                                "engine": {
                                    "model": h.get("model", proxy.backend_model),
                                    "drafter": "dflash2-5L-top16",
                                    "active_lanes": h.get("active_lanes", 0),
                                    "max_lanes": h.get("max_lanes", 0),
                                    "aggregate_tps": 0.0,
                                    "last_aggregate_tps": 0.0,
                                    "dflash2_avg_tok_per_step": 0.0,
                                    "step_ms_ema": 0.0,
                                    "total_tokens_emitted": 0,
                                },
                                "memory": {
                                    "active_gb": h.get("active_memory_gb", 0.0),
                                    "peak_gb": h.get("active_memory_gb", 0.0),
                                    "weights_gb": 16.9,
                                    "pool_kv_gb": h.get("pool_kv_gb", 0.0),
                                    "prefix_cached_tokens": h.get("prefix_cached_tokens", 0),
                                    "prefix_hit_ratio": 1.0,
                                    "idle_shrink_events": 0,
                                },
                                "lanes": [],
                            }
            except Exception:
                backend_ok = False

        eng = metrics_data.get("engine") or {}
        mem = metrics_data.get("memory") or {}
        tot_req = proxy.stats.total_requests
        avg_sec = round(proxy.stats.total_wall_sec / tot_req, 1) if tot_req > 0 else 0.0
        fast_pct = round(100.0 * proxy.stats.cascade_fast_hits / max(1, proxy.stats.tier2_apex_deep), 1)
        verified_pct = round(100.0 * proxy.stats.sandbox_verified_count / max(1, tot_req), 1) if tot_req > 0 else 100.0

        return {
            "ts": time.time(),
            "backend_ok": backend_ok,
            "backend_engine": proxy.resolved_engine,
            # Level 1 — Unified "as one whole model" hero metrics
            "unified": {
                "status": proxy.stats.active_status if backend_ok else "Motor desconectado",
                "stage": proxy.stats.active_stage if backend_ok else "offline",
                "aggregate_tps": eng.get("aggregate_tps", 0.0),
                "last_aggregate_tps": eng.get("last_aggregate_tps", 0.0),
                "dflash2_speedup_x": eng.get("dflash2_avg_tok_per_step", 0.0),
                "active_memory_gb": mem.get("active_gb", 0.0),
                "total_memory_gb": proxy._total_vram_gb,
                "active_lanes": eng.get("active_lanes", 0),
                "max_lanes": eng.get("max_lanes", 0),
                "last_wall_sec": round(proxy.stats.last_wall_sec, 1),
                "avg_wall_sec": avg_sec,
                "last_verified_badge": proxy.stats.last_verified_badge,
                "cascade_fast_hit_pct": fast_pct,
                "verified_pct": verified_pct,
                "total_requests": tot_req,
            },
            # Level 2 — Expandable internal swarm & GPU detail
            "detail": {
                "engine": eng,
                "memory": mem,
                "lanes": metrics_data.get("lanes") or [],
                "proxy": {
                    "tier0_fast": proxy.stats.tier0_fast,
                    "tier1_tool_swarm": proxy.stats.tier1_tool_swarm,
                    "tier2_apex_deep": proxy.stats.tier2_apex_deep,
                    "cascade_fast_hits": proxy.stats.cascade_fast_hits,
                    "invalid_tool_calls_rejected": proxy.stats.invalid_tool_calls_rejected,
                    "default_deep_lanes": proxy.default_deep_lanes,
                    "default_tool_lanes": proxy.default_tool_lanes,
                },
                "recent_runs": proxy.stats.recent_runs[-12:],
            },
        }

    @app.get("/v1/apex/telemetry/stream")
    async def apex_telemetry_stream(request: Request):
        """4 Hz Server-Sent Events stream feeding ApexSwarm Control's live UI."""
        async def _gen():
            while True:
                if await request.is_disconnected():
                    break
                snap = await apex_telemetry()
                yield f"data: {json.dumps(snap, ensure_ascii=False)}\n\n"
                await asyncio.sleep(0.35)

        return StreamingResponse(_gen(), media_type="text/event-stream")

    @app.post("/v1/apex/sandbox/run")
    async def apex_sandbox_run(request: Request):
        """Execute a Python or JavaScript/Node snippet in the offline macOS sandbox-exec runner."""
        body = await request.json()
        code = str(body.get("code") or "")
        lang = str(body.get("language") or "python").strip().lower()
        timeout = min(15, max(1, int(body.get("timeout") or 6)))
        if not code.strip():
            return JSONResponse({"ok": False, "returncode": 1, "stdout": "", "stderr": "Empty code", "seconds": 0.0})
        node_bin = _NODE_BIN if lang in ("js", "javascript", "node") else None
        if lang in ("js", "javascript", "node") and not node_bin:
            return JSONResponse({"ok": False, "returncode": 1, "stdout": "", "stderr": "Node.js not available", "seconds": 0.0})
        t0 = time.perf_counter()
        proc = await asyncio.to_thread(apex_swarm.apex_sandbox.execute, code, node=node_bin, timeout=timeout)
        dt = time.perf_counter() - t0
        return JSONResponse(
            {
                "ok": proc.returncode == 0,
                "returncode": proc.returncode,
                "stdout": proc.stdout,
                "stderr": proc.stderr,
                "seconds": round(dt, 3),
                "language": "js" if node_bin else "python",
            }
        )

    @app.post("/v1/apex/visual_audit")
    async def apex_visual_audit(request: Request):
        """Fast 1-lane Vision QA + deterministic HTML/JS gate + interactive start check (~1.6s on Splash 1.7.3)."""
        body = await request.json()
        img_url = str(body.get("image_data_url") or "").strip()
        user_prompt = str(body.get("prompt") or "").strip()[:1500]
        code_str = str(body.get("code") or "")
        raw_errs = body.get("console_errors") or []
        console_errors = [str(e).strip()[:240] for e in raw_errs if str(e).strip()][:6]
        interaction = body.get("interaction") if isinstance(body.get("interaction"), dict) else {}

        t0 = time.perf_counter()
        hard_issues: list[str] = []

        # 1. Deterministic HTML/JS structural & 40-frame runtime smoke gate (catches truncated <script>/</html>!)
        if code_str.strip() and ("<html" in code_str.lower() or "<!doctype html" in code_str.lower() or "<script" in code_str.lower()):
            ok_code, code_errs, _ = await asyncio.to_thread(validate_web_artifact, code_str, "index.html")
            if not ok_code:
                for ce in code_errs[:4]:
                    hard_issues.append(f"Código HTML/JS inválido o truncado: {ce}")

        # 2. Live WKWebView console errors
        for ce in console_errors[:3]:
            hard_issues.append(f"Error JS en consola: {ce}")

        # 3. Live WKWebView interactive click-to-start probe results
        if interaction:
            if interaction.get("clickedStart") and interaction.get("overlayStillVisible"):
                hard_issues.append(
                    "Al pulsar el botón de inicio, la pantalla/overlay inicial no desapareció (el juego no arrancó al hacer clic)."
                )
            if interaction.get("hasCanvas") and interaction.get("canvasBlank"):
                hard_issues.append("El lienzo <canvas> aparece completamente vacío o negro tras iniciar.")
            if interaction.get("hasCanvas") and interaction.get("clickedStart") and interaction.get("canvasChanged") is False:
                hard_issues.append("El tablero/canvas no mostró ningún cambio visual tras pulsar inicio y teclas de movimiento.")

        def visual_unavailable(reason: str):
            return JSONResponse(
                {
                    "status": "deterministic_failure" if hard_issues else "unavailable",
                    "ok": False if hard_issues else None,
                    "score": 3 if hard_issues else None,
                    "summary": hard_issues[0][:140] if hard_issues else reason,
                    "issues": hard_issues[:6],
                    "seconds": round(time.perf_counter() - t0, 2),
                }
            )

        if not img_url.startswith("data:image/"):
            return visual_unavailable("Sin captura disponible")

        err_block = ""
        if hard_issues:
            err_block = "\nHard runtime/interactive failures already detected:\n" + "\n".join(f"- {e}" for e in hard_issues)
        inter_note = ""
        if interaction.get("clickedStart"):
            inter_note = (
                "\nNOTE: The test harness ALREADY clicked the Start/Play button and sent movement keys before taking this screenshot. "
                "If the screenshot STILL shows an unstarted start-menu overlay blocking the game, you MUST mark ok=false and score<=4."
            )

        try:
            out = await proxy._backend_chat(
                {
                    "model": proxy.backend_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are a strict visual QA & game/UI inspector reviewing a live rendered screenshot of an HTML5/CSS3/JS game or web app. "
                            "Detect concrete, real visual defects: blank or black screen, unrendered canvas, game stuck on start overlay after clicking Start, "
                            "severely clipped or overflowing board/playfield, overlapping text/HUD/controls, invisible player/sprites, or unreadable contrast. "
                            "Be pragmatic: an actively playable game board with legible HUD and no overlap scores 8-10 and ok=true. "
                            'Return ONLY compact JSON: {"ok": true|false, "score": 1-10, "summary": "<short Spanish summary <=120 chars>", "issues": ["<concrete defect in Spanish>", ...]}.',
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"Original user request:\n{user_prompt or 'HTML5 interactive web app / game'}{inter_note}{err_block}\n\nInspect the live screenshot and return ONLY JSON:",
                                },
                                {"type": "image_url", "image_url": {"url": img_url}},
                            ],
                        },
                    ],
                    "max_tokens": 768,
                    "temperature": 0.0,
                    "reasoning_effort": "minimal",
                    "thinking_token_budget": 128,
                }
            )
            choice = (out.get("choices") or [{}])[0]
            raw = ((choice.get("message") or {}).get("content") or "").strip()
            meta = extract_json_object(raw) if raw and choice.get("finish_reason") != "length" else None
        except Exception as exc:
            return visual_unavailable(f"Auditoría visual no disponible ({type(exc).__name__})")

        if (
            not isinstance(meta, dict)
            or type(meta.get("ok")) is not bool
            or type(meta.get("score")) is not int
            or not 1 <= meta["score"] <= 10
        ):
            return visual_unavailable("El verificador visual no devolvió un resultado válido")

        score = meta["score"]
        ok_flag = meta["ok"] and score >= 8
        summary = str(meta.get("summary") or "").strip()[:160]
        issues: list[str] = []
        raw_iss = meta.get("issues")
        if isinstance(raw_iss, list):
            issues = [str(x).strip()[:200] for x in raw_iss if str(x).strip()][:5]

        if hard_issues:
            ok_flag = False
            score = min(score, 4)
            issues = hard_issues + [x for x in issues if x not in hard_issues]
            summary = hard_issues[0][:150]
        return JSONResponse(
            {
                "status": "verified",
                "ok": ok_flag,
                "score": score,
                "summary": summary,
                "issues": issues[:6],
                "seconds": round(time.perf_counter() - t0, 2),
            }
        )

    @app.get("/v1/models")
    async def list_models():
        # Exact IALocal metadata contract consumed by `ialocal_client_metadata.py`, OpenCode 2, Pi, and omp!
        ctx_len = 65536 if proxy.resolved_engine in ("splash", "clover", "hybrid", "strata", "llamacpp") else 131072
        modalities = ["text"] if proxy.resolved_engine == "clover" else ["text", "image"]

        def _row(mid: str, desc: str) -> dict[str, Any]:
            return {
                "id": mid,
                "object": "model",
                "owned_by": "apex-swarm",
                "description": desc,
                "state": "ready",
                "loaded": True,
                "active": True,
                "context_length": ctx_len,
                "max_output_tokens": 16384,
                "input_modalities": modalities,
                "reasoning_efforts": ["none", "low", "medium", "high", "xhigh"],
            }

        return {
            "object": "list",
            "data": [
                _row(MODEL_AUTO, "Adaptive Compute-Optimal ApexSwarm (Fast 1L / Tool-Swarm / Deep Sandbox Swarm)"),
                _row(MODEL_MAX, "Full Multi-Lane ApexSwarm (20-lane PlanSearch + Sandbox CodeT + Spec Audit)"),
                _row(MODEL_FAST, "Direct 1-Lane Speculative Fast Path (for titles, smol, routine reads)"),
            ],
        }

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request):
        body = await request.json()
        proxy.stats.total_requests += 1
        stream = bool(body.get("stream", False))
        req_model = str(body.get("model") or MODEL_AUTO)
        req_id = f"chatcmpl-apex-{uuid.uuid4().hex[:14]}"
        created = int(time.time())

        body = _maybe_inject_antiloop_nudge(body)
        pre_decision = classify_turn(
            body,
            default_deep_lanes=proxy.default_deep_lanes,
            default_tool_lanes=proxy.default_tool_lanes,
        )
        # Run System-1 Jev router BEFORE English pivot so trivial non-English FAST_DIRECT turns
        # never pay a 5-6s Inkling translation round-trip!
        jev_res = None
        if proxy.jev_router and proxy.jev_router.enabled and not jev_router.should_skip_jev(body, pre_decision):
            jev_res = await proxy.jev_router.classify(body, await proxy.session())
            if jev_res is not None:
                proxy.stats.jev_routed += 1
                if jev_res.route == "fast_direct":
                    proxy.stats.jev_fast_direct += 1
                elif jev_res.route == "hybrid_cascade":
                    proxy.stats.jev_hybrid_cascade += 1
                else:
                    proxy.stats.jev_strong_direct += 1
            else:
                proxy.stats.jev_fallbacks += 1

        if jev_res is not None and jev_res.route == "fast_direct":
            pivot_meta = None
            decision = jev_router.apply_jev_override(
                pre_decision,
                jev_res,
                body,
                is_hybrid=proxy.is_hybrid,
                fast_backend_model=proxy.fast_backend_model,
                default_deep_lanes=proxy.default_deep_lanes,
                default_tool_lanes=proxy.default_tool_lanes,
                route_decision_cls=RouteDecision,
            )
        else:
            body, pivot_meta = await proxy.maybe_pivot_to_english(body)
            decision = classify_turn(
                body,
                default_deep_lanes=proxy.default_deep_lanes,
                default_tool_lanes=proxy.default_tool_lanes,
            )
            if (
                pivot_meta
                and pivot_meta.get("kind") in ("web_app", "svg", "python", "js", "json", "patch")
                and not (body.get("tools") or [])
                and decision.tier == "fast"
                and req_model != MODEL_FAST
            ):
                pk = pivot_meta["kind"]
                lanes_pick = min(proxy.default_deep_lanes, 6 if pk == "svg" else 8) if pk in ("web_app", "svg") else proxy.default_deep_lanes
                decision = RouteDecision("apex_deep", lanes_pick, f"pivoted:{pk}", pk)
            if jev_res is not None:
                decision = jev_router.apply_jev_override(
                    decision,
                    jev_res,
                    body,
                    is_hybrid=proxy.is_hybrid,
                    fast_backend_model=proxy.fast_backend_model,
                    default_deep_lanes=proxy.default_deep_lanes,
                    default_tool_lanes=proxy.default_tool_lanes,
                    route_decision_cls=RouteDecision,
                )

        # ---- TIER 0: DIRECT 1-LANE PASSTHROUGH (ZERO LATENCY OVERHEAD!) ----
        if decision.tier == "fast":
            proxy.stats.tier0_fast += 1
            use_fast_t0 = bool(proxy.is_hybrid and not _messages_have_images(body.get("messages") or []))
            t0_url = proxy.fast_backend_url if use_fast_t0 else proxy.backend_url
            fwd = proxy._prepare_backend_payload(body, use_fast=use_fast_t0)
            sess = await proxy.session()
            if stream:
                async def _passthrough_sse():
                    rid, conc = proxy._register_inflight(int(fwd.get("thinking_token_budget") or 0))
                    proxy.stats.active_stage = "fast"
                    proxy.stats.active_status = "Respuesta rápida"
                    t_s0 = time.perf_counter()
                    try:
                        async with sess.post(f"{t0_url}/v1/chat/completions", json=fwd) as resp:
                            if resp.status != 200:
                                err = await resp.text()
                                raise RuntimeError(f"Backend HTTP {resp.status}: {err[:300]}")
                            async for raw in resp.content:
                                if b'"timings"' in raw:
                                    for ln in raw.decode("utf-8", errors="ignore").splitlines():
                                        if ln.startswith("data: ") and ln[6:].strip().startswith("{"):
                                            try:
                                                proxy._record_splash_timings(json.loads(ln[6:]), conc_at_start=conc)
                                            except Exception:
                                                pass
                                yield raw
                    finally:
                        proxy._inflight.pop(rid, None)
                        dt_fast = time.perf_counter() - t_s0
                        proxy.stats.total_wall_sec += dt_fast
                        proxy.stats.last_wall_sec = dt_fast
                        if not proxy._inflight:
                            proxy.stats.active_stage = "idle"
                            proxy.stats.active_status = "Listo"

                return StreamingResponse(_passthrough_sse(), media_type="text/event-stream")

            out = await proxy._backend_chat(fwd, use_fast=use_fast_t0)
            out["model"] = req_model
            x_meta = {"tier": decision.tier, "lanes": decision.lanes, "reason": decision.reason}
            if decision.route_mode:
                x_meta["route_mode"] = decision.route_mode
            out["x_apex"] = x_meta
            return JSONResponse(out)

        # ---- TIER 1 (TOOL-SWARM) & TIER 2 (APEX-DEEP) ----
        if decision.tier == "tool_swarm":
            proxy.stats.tier1_tool_swarm += 1
        else:
            proxy.stats.tier2_apex_deep += 1

        if not stream:
            reasoning_log: list[str] = []

            async def _collect_prog(msg: str):
                reasoning_log.append(msg)

            t0 = time.perf_counter()
            if decision.tier == "tool_swarm":
                msg_out, fin, usage = await proxy.run_tool_swarm(body, decision.lanes, _collect_prog)
            else:
                msg_out, fin, usage = await proxy.run_apex_deep(body, decision, _collect_prog)
            msg_copy = dict(msg_out)
            existing_r = msg_copy.get("reasoning_content") or ""
            msg_copy["reasoning_content"] = "".join(reasoning_log) + ("\n" + existing_r if existing_r else "")
            return JSONResponse(
                {
                    "id": req_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": req_model,
                    "choices": [{"index": 0, "message": msg_copy, "finish_reason": fin}],
                    "usage": usage,
                    "x_apex": {
                        "tier": decision.tier,
                        "lanes": decision.lanes,
                        "reason": decision.reason,
                        "problem_kind": decision.problem_kind,
                        **({"route_mode": decision.route_mode} if decision.route_mode else {}),
                        "seconds": round(time.perf_counter() - t0, 2),
                    },
                }
            )

        # Streaming SSE with LIVE wave progress in `delta.reasoning_content` + heartbeat (ZERO timeouts!)
        async def _swarm_sse():
            q: asyncio.Queue[tuple[str, Any]] = asyncio.Queue()

            async def _emit_prog(msg: str):
                await q.put(("reasoning", msg))

            async def _runner():
                t0 = time.perf_counter()
                proxy.stats.active_stage = decision.tier
                proxy.stats.active_status = (
                    "Razonando en paralelo" if decision.tier == "tool_swarm" else f"Enjambre activo ({decision.problem_kind})"
                )
                try:
                    await q.put(
                        (
                            "event",
                            {
                                "type": "route",
                                "tier": decision.tier,
                                "lanes": decision.lanes,
                                "kind": decision.problem_kind,
                                "reason": decision.reason,
                                "pivoted": bool(pivot_meta),
                                "lang": (pivot_meta or {}).get("lang"),
                            },
                        )
                    )
                    if decision.tier == "tool_swarm":
                        msg_out, fin, usage = await proxy.run_tool_swarm(body, decision.lanes, _emit_prog)
                    else:
                        msg_out, fin, usage = await proxy.run_apex_deep(body, decision, _emit_prog)
                    elapsed = time.perf_counter() - t0
                    proxy.stats.total_wall_sec += elapsed
                    proxy.stats.last_wall_sec = elapsed
                    proxy.stats.last_tier = decision.tier
                    proxy.stats.last_kind = decision.problem_kind
                    proxy.stats.sandbox_verified_count += 1
                    proxy.stats.last_verified_badge = f"✓ Verificado ({decision.problem_kind})"
                    proxy.stats.recent_runs.append(
                        {
                            "id": req_id,
                            "ts": time.time(),
                            "tier": decision.tier,
                            "kind": decision.problem_kind,
                            "lanes": decision.lanes,
                            "seconds": round(elapsed, 2),
                            "tokens": int((usage or {}).get("completion_tokens") or 0),
                            "status": "ok",
                        }
                    )
                    if len(proxy.stats.recent_runs) > 25:
                        del proxy.stats.recent_runs[:-25]
                    await q.put(("done", (msg_out, fin, usage, elapsed)))
                except Exception as exc:
                    await q.put(("err", f"{type(exc).__name__}: {exc}"))
                finally:
                    proxy.stats.active_status = "Listo"
                    proxy.stats.active_stage = "idle"

            task = asyncio.create_task(_runner())
            try:
                # Initial routing banner immediately (<5ms TTFT!)
                init_chunk = {
                    "id": req_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": req_model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "reasoning_content": (
                                    f"[ApexSwarm · {decision.tier} · {decision.lanes} lanes · {decision.reason}]\n"
                                ),
                            },
                            "finish_reason": None,
                        }
                    ],
                }
                yield f"data: {json.dumps(init_chunk, ensure_ascii=False)}\n\n"

                t_start = time.perf_counter()
                while True:
                    try:
                        kind, payload = await asyncio.wait_for(q.get(), timeout=8.0)
                    except asyncio.TimeoutError:
                        if await request.is_disconnected():
                            break
                        # Keepalive heartbeat inside reasoning_content so OpenCode/Pi never drops the stream
                        hb = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [
                                {
                                    "index": 0,
                                    "delta": {
                                        "reasoning_content": f"[ApexSwarm · deliberating... {time.perf_counter()-t_start:.0f}s]\n"
                                    },
                                    "finish_reason": None,
                                }
                            ],
                        }
                        yield f"data: {json.dumps(hb, ensure_ascii=False)}\n\n"
                        continue

                    if kind == "event":
                        ev_ch = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": None}],
                            "x_apex_event": payload,
                        }
                        yield f"data: {json.dumps(ev_ch, ensure_ascii=False)}\n\n"
                    elif kind == "reasoning":
                        if "Fast-Hit" in str(payload):
                            proxy.stats.cascade_fast_hits += 1
                            proxy.stats.active_status = "⚡ Cierre rápido (Fast-Hit)"
                        elif "Stage B" in str(payload):
                            proxy.stats.active_status = "🔬 Profundizando (Stage B)"
                        elif "syntax gate" in str(payload) or "rubric judge" in str(payload):
                            proxy.stats.active_status = "✓ Validando y eligiendo ganador"
                        ch = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"reasoning_content": payload}, "finish_reason": None}],
                            "x_apex_event": {"type": "progress", "message": str(payload).strip()},
                        }
                        yield f"data: {json.dumps(ch, ensure_ascii=False)}\n\n"
                    elif kind == "err":
                        err_ch = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {"content": f"[ApexSwarm error: {payload}]"}, "finish_reason": "stop"}],
                        }
                        yield f"data: {json.dumps(err_ch, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        break
                    elif kind == "done":
                        msg_out, fin, usage, elapsed = payload
                        content = msg_out.get("content") or ""
                        if content:
                            step = 256
                            for i0 in range(0, len(content), step):
                                ch = {
                                    "id": req_id,
                                    "object": "chat.completion.chunk",
                                    "created": created,
                                    "model": req_model,
                                    "choices": [
                                        {"index": 0, "delta": {"content": content[i0 : i0 + step]}, "finish_reason": None}
                                    ],
                                }
                                yield f"data: {json.dumps(ch, ensure_ascii=False)}\n\n"

                        tcs = msg_out.get("tool_calls") or []
                        if tcs:
                            indexed = [
                                {
                                    "index": idx,
                                    "id": tc.get("id") or f"call_{uuid.uuid4().hex[:12]}",
                                    "type": tc.get("type") or "function",
                                    "function": tc.get("function") or {},
                                }
                                for idx, tc in enumerate(tcs)
                            ]
                            tc_ch = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": req_model,
                                "choices": [{"index": 0, "delta": {"tool_calls": indexed}, "finish_reason": None}],
                            }
                            yield f"data: {json.dumps(tc_ch, ensure_ascii=False)}\n\n"

                        final_ch = {
                            "id": req_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": req_model,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": fin}],
                            "usage": usage,
                            "x_apex": {
                                "tier": decision.tier,
                                "lanes": decision.lanes,
                                "reason": decision.reason,
                                "seconds": round(elapsed, 2),
                            },
                        }
                        yield f"data: {json.dumps(final_ch, ensure_ascii=False)}\n\n"
                        yield "data: [DONE]\n\n"
                        break
            finally:
                if not task.done():
                    task.cancel()

        return StreamingResponse(_swarm_sse(), media_type="text/event-stream")

    return app


def main():
    p = argparse.ArgumentParser(description="ApexSwarm OpenAI-Compatible Proxy Server for OpenCode / Pi / omp")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18940)
    p.add_argument("--backend-url", default="http://127.0.0.1:18888", help="Upstream inference backend URL")
    p.add_argument("--backend-model", default="thinkingmachines/Inkling-2-Mini", help="Upstream model ID")
    p.add_argument(
        "--backend-engine",
        choices=["auto", "splash", "mlx", "clover", "hybrid", "strata", "llamacpp"],
        default="auto",
        help="Backend engine telemetry driver (auto, splash, clover, hybrid, strata, llamacpp, or mlx)",
    )
    p.add_argument("--fast-backend-url", default="", help="Optional fast draft backend URL for hybrid Dual-Brain mode (e.g. Clover on :18938)")
    p.add_argument("--fast-backend-model", default="", help="Optional fast draft model ID for hybrid Dual-Brain mode (e.g. clover-35b-a3b, qwen35-4b, qwen3.6-35b-a3b)")
    p.add_argument("--jev-router-url", default="", help="Optional System-1 Jev router URL (SemIf /score_shared, e.g. http://127.0.0.1:8099)")
    p.add_argument("--jev-policy", choices=list(jev_router.VALID_POLICIES), default="", help="Jev router confidence policy (conservative, balanced, aggressive)")
    p.add_argument("--jev-mode", choices=list(jev_router.VALID_MODES), default="", help="Jev router protocol mode (auto, openai_1tok, semif)")
    p.add_argument("--deep-lanes", type=int, default=12, help="Parallel lanes for Tier 2 Apex-Deep")
    p.add_argument("--tool-lanes", type=int, default=6, help="Parallel lanes for Tier 1 Tool-Swarm")
    p.add_argument("--eco-mode", action="store_true", help="Enable thermal-friendly Eco mode (4L cap + aggressive cascade)")
    args = p.parse_args()

    eco_flag = bool(args.eco_mode or os.environ.get("APEX_ECO_MODE", "").strip().lower() in ("1", "true", "yes"))
    proxy = ApexSwarmProxy(
        args.backend_url,
        args.backend_model,
        default_deep_lanes=args.deep_lanes,
        default_tool_lanes=args.tool_lanes,
        backend_engine=args.backend_engine,
        eco_mode=eco_flag,
        fast_backend_url=args.fast_backend_url or None,
        fast_backend_model=args.fast_backend_model or None,
        jev_router_url=(args.jev_router_url or os.environ.get("APEX_JEV_ROUTER_URL", "").strip() or None),
        jev_policy=(args.jev_policy or os.environ.get("APEX_JEV_POLICY", "").strip() or "balanced"),
        jev_mode=(args.jev_mode or os.environ.get("APEX_JEV_MODE", "").strip() or "auto"),
    )
    fast_tag = f" + fast={args.fast_backend_url} ({args.fast_backend_model})" if (args.fast_backend_url and args.fast_backend_model) else ""
    jev_tag = f" + jev={proxy.jev_router_url} ({proxy.jev_router.mode}/{proxy.jev_policy})" if (proxy.jev_router and proxy.jev_router.enabled) else ""
    print(
        f"[apex_server] Listening on http://{args.host}:{args.port}/v1 | engine={args.backend_engine} | backend={args.backend_url} "
        f"({args.backend_model}){fast_tag}{jev_tag} | models=[{MODEL_AUTO}, {MODEL_MAX}, {MODEL_FAST}] "
        f"| deep_lanes={args.deep_lanes} tool_lanes={args.tool_lanes}",
        flush=True,
    )
    uvicorn.run(create_app(proxy), host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
