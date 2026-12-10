"""Unified Tool-Driven Studio Review & Surgical Repair Agent (Layer 4 v2).

Replaces blind one-shot repair prompts with a closed, observable multi-turn agent loop:
- Phase 1 (Read-Only Evaluator): Runs `StudioBrowserLab.run_smoke_matrix` (deterministic
  runtime, CSP, network, layout, canvas/WebGL & input choreography) + selective Vision
  Critic (routed to the Vision-capable model, e.g. `qwen3-6-35b-a3b`) on a 2x2 Contact
  Sheet. Exits with 0 Fixer tokens when the artifact is already healthy & high quality.
- Phase 2 (Tool-Calling Surgical Fixer): Equips the reasoning/coding model with 9 native
  tools (`artifact_read`, `artifact_grep`, `artifact_patch`, `browser_reload`,
  `browser_inspect`, `browser_act`, `browser_screenshot`, `qa_run_smoke_matrix`,
  `qa_finish`) over a persistent headless Chromium session and the FULL untruncated source.
- Guardrails: Atomic `str_replace` with immediate pre-reload HTML/JS syntax gate,
  anti-destruction size guard, regression latch on `qa_finish`, and automatic rollback
  to the best verified checkpoint.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
import json
import re
import time
from typing import Any

from apex_utils import extract_json_object
from inkling_lab.routing import validate_web_artifact
from inkling_lab.studio_browser_lab import StudioBrowserLab


def _acc_usage(agg: dict[str, int], u: Any) -> None:
    if not isinstance(u, dict):
        return
    p = int(u.get("prompt_tokens") or 0)
    c = int(u.get("completion_tokens") or 0)
    t = int(u.get("swarm_total_tokens") or u.get("total_tokens") or (p + c))
    agg["prompt_tokens"] = agg.get("prompt_tokens", 0) + p
    agg["completion_tokens"] = agg.get("completion_tokens", 0) + c
    agg["total_tokens"] = agg.get("total_tokens", 0) + t
    agg["swarm_total_tokens"] = agg["total_tokens"]


def _compact_json(obj: Any, max_chars: int = 4200) -> str:
    txt = json.dumps(obj, ensure_ascii=False)
    if len(txt) <= max_chars:
        return txt
    return txt[: max_chars - 32] + '... [truncated]"}'


_MOTIVATED_MOVE_RUBRIC = (
    "MOTIVATED MOVE ANTI-SLOP CHECKLIST (web_app/dashboard): "
    "Every animation, badge, border, and gradient must communicate real state or hierarchy. "
    "Flag/remove: (1) decorative monospace tactical eyebrows ('// 01 — MODULE'), "
    "(2) prompt/stack leakage ('100% Client-Side', 'Built with...'), "
    "(3) pulsing neon dots/badges on perpetual static states, "
    "(4) generic #6366f1/#8b5cf6 purple aurora gradients, "
    "(5) bordered cards nested 3+ levels deep, "
    "(6) decorative emojis prefixed on headings/buttons, "
    "(7) vacuous hype copy ('Supercharge', 'Unleash', 'Elevate')."
)

_MEDIA_OVERFLOW_PATTERNS = (
    "413",
    "payload too large",
    "request entity too large",
    "too many images",
    "too many attachments",
    "context length",
    "maximum context",
    "request body",
    "image limit",
)


def _is_media_or_payload_error(exc: Exception) -> bool:
    msg = f"{type(exc).__name__}: {exc}".lower()
    return any(tok in msg for tok in _MEDIA_OVERFLOW_PATTERNS)


def recover_media_and_payload(
    messages: list[dict[str, Any]],
    *,
    max_inline_images: int = 2,
    max_payload_chars: int = 180_000,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """OpenCode v2.4.6-style automatic media recovery: trim older inline base64 images
    before falling back to full context compaction, preserving the newest `max_inline_images`.
    """
    import copy

    out = copy.deepcopy(messages)
    occurrences: list[tuple[int, int | None, str, int]] = []
    data_img_re = re.compile(r"data:image/[a-zA-Z0-9.+-]+;base64,[A-Za-z0-9+/=]{256,}")

    for mi, m in enumerate(out):
        content = m.get("content")
        if isinstance(content, list):
            for pi, part in enumerate(content):
                if isinstance(part, dict) and part.get("type") == "image_url":
                    url = str(((part.get("image_url") or {}).get("url")) or "")
                    if url.startswith("data:image/") or len(url) > 512:
                        occurrences.append((mi, pi, "image_url", len(url)))
        elif isinstance(content, str) and "data:image/" in content:
            for match in data_img_re.finditer(content):
                occurrences.append((mi, None, "inline_str", len(match.group(0))))

    trimmed_images = 0
    saved_chars = 0
    keep = max(0, int(max_inline_images))
    to_trim = occurrences[:-keep] if keep > 0 else occurrences
    trim_str_msgs: set[int] = set()

    for mi, pi, kind, sz in to_trim:
        if kind == "image_url" and pi is not None:
            kb = max(1, round(sz / 1024))
            out[mi]["content"][pi] = {
                "type": "text",
                "text": f"[trimmed earlier inline image ({kb} KB) for payload recovery; call browser_screenshot to re-inspect if needed]",
            }
            trimmed_images += 1
            saved_chars += sz
        elif kind == "inline_str":
            trim_str_msgs.add(mi)

    for mi in trim_str_msgs:
        c = str(out[mi].get("content") or "")
        def _repl(m_obj: re.Match[str]) -> str:
            nonlocal trimmed_images, saved_chars
            sz = len(m_obj.group(0))
            trimmed_images += 1
            saved_chars += sz
            return f"[trimmed earlier base64 image ({max(1, round(sz / 1024))} KB)]"
        out[mi]["content"] = data_img_re.sub(_repl, c)

    trimmed_tool_chars = 0
    est_size = sum(len(json.dumps(m, ensure_ascii=False)) for m in out)
    if est_size > max_payload_chars:
        for mi in range(len(out) - 2):
            if est_size <= max_payload_chars:
                break
            m = out[mi]
            if m.get("role") == "tool" and isinstance(m.get("content"), str) and len(m["content"]) > 1600:
                old_len = len(m["content"])
                m["content"] = m["content"][:1200] + f" ... [trimmed {old_len - 1200} chars for payload recovery]"
                delta = old_len - len(m["content"])
                est_size -= delta
                trimmed_tool_chars += delta

    stats = {
        "trimmed_images": trimmed_images,
        "saved_chars": saved_chars + trimmed_tool_chars,
        "trimmed_tool_chars": trimmed_tool_chars,
        "estimated_chars": est_size,
    }
    return out, stats


async def call_chat_with_media_recovery(
    chat_fn: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    payload: dict[str, Any],
    *,
    max_inline_images: int = 2,
    max_payload_chars: int = 180_000,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Invoke chat_fn with proactive inline-media budget + automatic retry trimming media on 413/context errors."""
    base_msgs = list(payload.get("messages") or [])
    cleaned, stats = recover_media_and_payload(
        base_msgs,
        max_inline_images=max_inline_images,
        max_payload_chars=max_payload_chars,
    )
    req = dict(payload)
    req["messages"] = cleaned
    retries = 0
    try:
        resp = await chat_fn(req)
        stats["recovery_retries"] = retries
        return resp, stats
    except Exception as exc:
        if not _is_media_or_payload_error(exc):
            raise
        last_exc: Exception = exc
        for fallback_keep, fallback_chars in ((1, 120_000), (0, 64_000)):
            retries += 1
            cleaned2, stats2 = recover_media_and_payload(
                base_msgs,
                max_inline_images=fallback_keep,
                max_payload_chars=fallback_chars,
            )
            req2 = dict(payload)
            req2["messages"] = cleaned2
            try:
                resp = await chat_fn(req2)
                stats2["recovery_retries"] = retries
                return resp, stats2
            except Exception as exc2:
                last_exc = exc2
                if not _is_media_or_payload_error(exc2):
                    raise
        raise last_exc


def _score_health_tuple(smoke: dict[str, Any], critic: dict[str, Any] | None) -> tuple[int, int, int, int]:
    """Higher is strictly better: (no_p0, no_p1, critic_score, -total_defects)."""
    defects = list(smoke.get("defects") or [])
    p0 = sum(1 for d in defects if str(d.get("severity", "")).startswith("P0"))
    p1 = sum(1 for d in defects if str(d.get("severity", "")).startswith("P1"))
    c_score = int((critic or {}).get("score") or (8 if (p0 == 0 and p1 == 0) else 3))
    return (1 if p0 == 0 else 0, 1 if p1 == 0 else 0, c_score, -len(defects))


class ArtifactWorkspace:
    """In-memory untruncated source workspace with line-numbered reads, grep, atomic patch & rollback."""

    def __init__(self, code: str, kind: str = "html"):
        self.initial_code = code
        self.code = code
        self.kind = kind
        self.revision = 0
        self.history: list[tuple[int, str, str]] = [(0, code, "initial")]
        self.edits_applied = 0

    def outline(self) -> dict[str, Any]:
        lines = self.code.splitlines()
        sections: list[dict[str, Any]] = []
        fn_re = re.compile(r"^\s*(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\(")
        slot_re = re.compile(r"BEGIN_SLOT:([A-Z0-9_]+)")
        for idx, ln in enumerate(lines, start=1):
            low = ln.strip().lower()
            if low.startswith("<style"):
                sections.append({"line": idx, "kind": "style", "label": "<style>"})
            elif low.startswith("<body"):
                sections.append({"line": idx, "kind": "body", "label": "<body>"})
            elif low.startswith("<script"):
                sections.append({"line": idx, "kind": "script", "label": "<script>"})
            else:
                sm = slot_re.search(ln)
                if sm:
                    sections.append({"line": idx, "kind": "slot", "label": f"SLOT:{sm.group(1)}"})
                else:
                    fm = fn_re.match(ln)
                    if fm and len(sections) < 48:
                        sections.append({"line": idx, "kind": "function", "label": f"function {fm.group(1)}()"})
        return {
            "total_lines": len(lines),
            "total_chars": len(self.code),
            "revision": self.revision,
            "sections": sections[:48],
        }

    def read_lines(self, start_line: int = 1, end_line: int = 120) -> dict[str, Any]:
        lines = self.code.splitlines()
        total = len(lines)
        lo = max(1, int(start_line or 1))
        hi = min(total, max(lo, int(end_line or (lo + 119))))
        # Bound per-call read to 180 lines to keep context flat
        if hi - lo + 1 > 180:
            hi = lo + 179
        numbered = "\n".join(f"{i}: {lines[i - 1]}" for i in range(lo, hi + 1))
        return {
            "revision": self.revision,
            "total_lines": total,
            "shown": [lo, hi],
            "content": numbered,
        }

    def grep(self, pattern: str, context_lines: int = 2) -> dict[str, Any]:
        pat = (pattern or "").strip()
        if not pat:
            return {"error": "pattern is required"}
        lines = self.code.splitlines()
        ctx = max(0, min(6, int(context_lines or 2)))
        try:
            rx = re.compile(pat, re.IGNORECASE)
        except re.error:
            rx = re.compile(re.escape(pat), re.IGNORECASE)
        hits: list[dict[str, Any]] = []
        for idx, ln in enumerate(lines, start=1):
            if rx.search(ln):
                lo = max(1, idx - ctx)
                hi = min(len(lines), idx + ctx)
                snippet = "\n".join(f"{j}: {lines[j - 1]}" for j in range(lo, hi + 1))
                hits.append({"line": idx, "snippet": snippet})
                if len(hits) >= 18:
                    break
        return {"pattern": pat, "match_count": len(hits), "matches": hits}

    def _replace_once(self, src: str, old_str: str, new_str: str) -> tuple[str, str | None]:
        if not old_str:
            return src, "empty old_str"
        cnt = src.count(old_str)
        if cnt == 1:
            return src.replace(old_str, new_str, 1), None
        if cnt > 1:
            return src, f"AMBIGUOUS_MATCH: old_str matched {cnt} times; include 2-3 surrounding lines to make it unique."

        # Whitespace-normalized single-match fallback
        old_lines = [ln.strip() for ln in old_str.splitlines()]
        while old_lines and not old_lines[0]:
            old_lines.pop(0)
        while old_lines and not old_lines[-1]:
            old_lines.pop()
        if not old_lines:
            return src, "empty old_str after trimming"

        src_lines = src.splitlines(keepends=True)
        m = len(old_lines)
        matches_at: list[int] = []
        for i in range(len(src_lines) - m + 1):
            if all(src_lines[i + k].strip() == old_lines[k] for k in range(m)):
                matches_at.append(i)
        if len(matches_at) == 1:
            idx = matches_at[0]
            tail_nl = src_lines[idx + m - 1].endswith(("\n", "\r"))
            rep = new_str if (not new_str or new_str.endswith(("\n", "\r")) or not tail_nl) else (new_str + "\n")
            return "".join(src_lines[:idx]) + rep + "".join(src_lines[idx + m :]), None
        if len(matches_at) > 1:
            return src, f"AMBIGUOUS_MATCH: whitespace-tolerant match found {len(matches_at)} locations; include more context."
        return src, "NO_MATCH: old_str not found in current file. Call artifact_grep or artifact_read first."

    def apply_patch(self, edits: list[dict[str, Any]], *, allow_large_shrink: bool = False) -> dict[str, Any]:
        if not isinstance(edits, list) or not edits:
            return {"ok": False, "error": "edits must be a non-empty list of {old_str, new_str}"}
        cand = self.code
        applied_n = 0
        for i, ed in enumerate(edits[:12]):
            if not isinstance(ed, dict):
                return {"ok": False, "error": f"edits[{i}] is not an object"}
            old_s = str(ed.get("old_str") or ed.get("search") or "")
            new_s = str(ed.get("new_str") if "new_str" in ed else ed.get("replace", ""))
            cand, err = self._replace_once(cand, old_s, new_s)
            if err:
                return {"ok": False, "failed_edit_index": i, "error": err}
            applied_n += 1

        if cand == self.code:
            return {"ok": False, "error": "Patch produced no change."}

        # Anti-destruction size & closing-tag guard
        low_cand = cand.lower()
        if self.kind == "html":
            if ("<html" in self.initial_code.lower() or "<!doctype html" in self.initial_code.lower()) and "</html>" not in low_cand:
                return {"ok": False, "error": "DESTRUCTIVE_EDIT_BLOCKED: patched HTML is missing closing </html> tag."}
            if (not allow_large_shrink) and len(self.initial_code) > 4000 and len(cand) < len(self.initial_code) * 0.55:
                return {
                    "ok": False,
                    "error": f"DESTRUCTIVE_EDIT_BLOCKED: file shrank from {len(self.initial_code)} to {len(cand)} chars (>45% deleted). Make surgical edits only.",
                }
            valid_ok, valid_errs, _ = validate_web_artifact(cand, "index.html")
            if not valid_ok:
                return {
                    "ok": False,
                    "error": "SYNTAX_INVALID: Pre-reload HTML/JS validation failed; edit NOT committed.",
                    "syntax_errors": valid_errs[:6],
                }
        elif self.kind == "svg":
            if "</svg>" not in low_cand:
                return {"ok": False, "error": "DESTRUCTIVE_EDIT_BLOCKED: patched SVG missing </svg>."}

        self.revision += 1
        self.code = cand
        self.edits_applied += applied_n
        self.history.append((self.revision, cand, f"patch_{applied_n}"))
        return {
            "ok": True,
            "revision": self.revision,
            "applied_edits": applied_n,
            "total_lines": len(cand.splitlines()),
            "total_chars": len(cand),
            "syntax_gate": "passed",
        }

    def restore(self, code: str) -> None:
        self.code = code
        self.revision += 1
        self.history.append((self.revision, code, "rollback"))


REVIEW_AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "artifact_read",
            "description": "Read a specific 1-indexed line range of the full untruncated HTML/SVG artifact (up to 180 lines per call) with exact line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "start_line": {"type": "integer", "description": "1-indexed first line to read."},
                    "end_line": {"type": "integer", "description": "1-indexed last line to read (max 180 lines per call)."},
                },
                "required": ["start_line", "end_line"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "artifact_grep",
            "description": "Search the full artifact by regex or substring and return matching line numbers with surrounding context.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regex or literal substring to search for."},
                    "context_lines": {"type": "integer", "description": "Lines of context before/after each match (0-6, default 2)."},
                },
                "required": ["pattern"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "artifact_patch",
            "description": "Apply one or more atomic surgical search/replace edits to the artifact. Runs an immediate HTML/JS syntax gate before committing; never rewrites the whole file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "edits": {
                        "type": "array",
                        "description": "Ordered list of exact surgical replacements.",
                        "items": {
                            "type": "object",
                            "properties": {
                                "old_str": {"type": "string", "description": "Exact existing snippet (include 2-3 surrounding lines for uniqueness)."},
                                "new_str": {"type": "string", "description": "Replacement snippet."},
                            },
                            "required": ["old_str", "new_str"],
                        },
                    }
                },
                "required": ["edits"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_reload",
            "description": "Reload the current artifact in the persistent headless Chromium lab and collect console/page errors (with full stack traces), network/CSP violations, rAF FPS, canvas blankness, and layout summary.",
            "parameters": {
                "type": "object",
                "properties": {
                    "viewport": {"type": "string", "enum": ["desktop", "compact", "tablet", "mobile"], "description": "Target viewport size (default desktop)."},
                    "csp_mode": {"type": "string", "enum": ["studio_strict", "permissive"], "description": "CSP policy (default studio_strict matching WKWebView)."},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_inspect",
            "description": "Inspect the live loaded page: 'aria_refs' (clickable interactive controls with [ref=eN]), 'layout_audit' (overflow, clipping, overlap, broken images, HUD occlusion), 'game_state' (window.__APEX_DEBUG__ / HUD values / slot errors), 'ui_smell_audit' (deterministic anti-LLM-UI-slop linter), or 'eval_js' (read-only JS expression).",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["aria_refs", "layout_audit", "game_state", "ui_smell_audit", "eval_js"]},
                    "expr": {"type": "string", "description": "JavaScript expression to evaluate (only when mode='eval_js')."},
                },
                "required": ["mode"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_act",
            "description": "Execute real user/gameplay actions on the live page and return ONLY runtime deltas (new errors, visual pixel diff ratio, state before/after).",
            "parameters": {
                "type": "object",
                "properties": {
                    "actions": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {
                                    "type": "string",
                                    "enum": ["click", "click_canvas_norm", "hold_keys", "press_key", "type", "drag_canvas", "step_frames", "wait_ms"],
                                },
                                "ref": {"type": "string"},
                                "selector": {"type": "string"},
                                "nx": {"type": "number"},
                                "ny": {"type": "number"},
                                "keys": {"type": "array", "items": {"type": "string"}},
                                "key": {"type": "string"},
                                "duration_ms": {"type": "integer"},
                                "text": {"type": "string"},
                                "from_nx": {"type": "number"},
                                "from_ny": {"type": "number"},
                                "to_nx": {"type": "number"},
                                "to_ny": {"type": "number"},
                                "frames": {"type": "integer"},
                                "ms": {"type": "integer"},
                            },
                            "required": ["type"],
                        },
                    }
                },
                "required": ["actions"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "browser_screenshot",
            "description": "Capture a live screenshot (optionally with a 10x10 normalized coordinate + hitbox debug overlay) and optionally query the Vision Critic model with a targeted visual question.",
            "parameters": {
                "type": "object",
                "properties": {
                    "label": {"type": "string", "description": "Short label for this capture."},
                    "clip": {"type": "string", "enum": ["viewport", "canvas"]},
                    "debug_overlay": {"type": "boolean", "description": "Draw normalized 0..1 grid and game debug hitboxes/vectors on top."},
                    "ask_vision_critic": {"type": "boolean", "description": "Send screenshot to the Vision Critic model for structured visual defect analysis."},
                    "question": {"type": "string", "description": "Specific visual question to ask the Vision Critic (e.g. sprite orientation, corridor width, contrast, overlap)."},
                },
                "required": ["label"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "qa_run_smoke_matrix",
            "description": "Run the full profile-aware automated smoke matrix (boot, start overlay check, sustained inputs, motion liveness, responsive mobile check, layout audit, 2x2 contact sheet).",
            "parameters": {
                "type": "object",
                "properties": {
                    "profile": {"type": "string", "enum": ["auto", "game_2d", "3d_scene", "shader_sdf", "web_app", "svg"]},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "qa_finish",
            "description": "Declare review/repair complete. The harness automatically runs a final regression gate before accepting.",
            "parameters": {
                "type": "object",
                "properties": {
                    "status": {"type": "string", "enum": ["fixed", "polished", "already_healthy", "partial"]},
                    "summary": {"type": "string", "description": "Concise Spanish summary (<=180 chars) of what was verified or fixed."},
                    "fixed_issues": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["status", "summary"],
            },
        },
    },
]


async def call_vision_critic(
    vision_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    img_b64: str,
    *,
    prompt: str,
    profile: str,
    question: str = "",
    deterministic_defects: list[dict[str, Any]] | None = None,
    foveated_crops: list[dict[str, Any]] | None = None,
    foveated_meta: dict[str, Any] | None = None,
    usage_acc: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Invoke the Vision-capable model on a single frame or 2x2 Contact Sheet and return structured JSON defects."""
    if not img_b64:
        return {"available": False, "ok": None, "score": None, "summary": "Sin captura", "defects": []}

    img_url = img_b64 if img_b64.startswith("data:image/") else f"data:image/jpeg;base64,{img_b64}"
    det_txt = ""
    if deterministic_defects:
        det_lines = [f"- [{d.get('severity')}] {d.get('category')}: {d.get('description')}" for d in deterministic_defects[:6]]
        det_txt = "\nAlready detected deterministic issues:\n" + "\n".join(det_lines)
    q_txt = f"\nSpecific inspection focus requested:\n{question.strip()[:600]}" if question.strip() else ""

    sys_prompt = (
        "You are an adversarial, read-only Visual QA & Game/UI Critic inspecting live Chromium screenshots "
        "(often a 2x2 contact sheet: 1=Boot, 2=Active, 3=After Input with optional 0..1 coordinate grid, 4=Late Frame). "
        "Report ONLY concrete, observable visual or gameplay defects: blank/black canvas, stuck start overlay, "
        "inverted/upside-down/misoriented sprites, corridors/gaps too narrow for player, severe HUD overlap over playfield, "
        "clipped/unreadable text, broken layout, or failure to fulfill the user's explicit visual fix request. "
        + (f"{_MOTIVATED_MOVE_RUBRIC}\n" if profile in ("web_app", "svg") else "")
        + "Be fair and pragmatic: a clean, playable, legible app with zero major defects scores 8-10 and ok=true.\n"
        'Return ONLY compact JSON: {"ok": true|false, "score": 1-10, "summary": "<short Spanish summary <=140 chars>", '
        '"defects": [{"severity": "P0_CRASH|P1_GAMEPLAY|P2_VISUAL|P3_POLISH", "category": "<slug>", '
        '"description": "<concrete defect in Spanish with exact coordinates/region if visible>", "location_hint": "<e.g. player sprite / HUD top / maze corridor>"}]}.'
    )
    fov_txt = ""
    valid_crops = [c for c in (foveated_crops or []) if isinstance(c, dict) and c.get("image_b64")][:2]
    if valid_crops:
        crop_lines = [
            "\nFoveated Visual QA Pyramid: Image 1 is the compact Level-0 Coarse 2x2 Contact Sheet; "
            f"attached Images 2..{len(valid_crops) + 1} are native-resolution Level-1 Foveal Zoom crops on deterministically flagged regions:"
        ]
        for c_idx, c in enumerate(valid_crops, start=2):
            bb = c.get("bbox_norm") or [0, 0, 1, 1]
            crop_lines.append(
                f"- Image {c_idx} [{c.get('crop_id', 'Z' + str(c_idx - 1))}] View {int(c.get('view_index', 0)) + 1} "
                f"({c.get('view_label', '')}) bbox={[round(float(v), 2) for v in bb[:4]]} "
                f"type={c.get('defect_type', 'defect')} score={c.get('score', 0)}: {str(c.get('reason', ''))[:140]}"
            )
        fov_txt = "\n".join(crop_lines)
    elif isinstance(foveated_meta, dict) and foveated_meta:
        fov_txt = "\nFoveated Visual QA: Level-0 compact 2x2 sheet (0 localized high-severity crops flagged)."

    user_text = (
        f"App profile: {profile}\n"
        f"User request / task:\n{(prompt or 'Interactive HTML5 app / game')[:1800]}"
        f"{q_txt}{det_txt}{fov_txt}\n\n"
        "Inspect the screenshot carefully and return ONLY the JSON object:"
    )
    user_content: list[dict[str, Any]] = [
        {"type": "text", "text": user_text},
        {"type": "image_url", "image_url": {"url": img_url}},
    ]
    for c in valid_crops:
        cb64 = str(c["image_b64"])
        c_url = cb64 if cb64.startswith("data:image/") else f"data:image/jpeg;base64,{cb64}"
        user_content.append({"type": "image_url", "image_url": {"url": c_url}})

    try:
        resp = await vision_chat(
            {
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {
                        "role": "user",
                        "content": user_content,
                    },
                ],
                "max_tokens": 900,
                "temperature": 0.0,
                "reasoning_effort": "none",
            }
        )
        if usage_acc is not None:
            _acc_usage(usage_acc, resp.get("usage"))
        raw = str((((resp.get("choices") or [{}])[0]).get("message") or {}).get("content") or "").strip()
        meta = extract_json_object(raw) if raw else None
    except Exception as exc:
        return {
            "available": False,
            "ok": None,
            "score": None,
            "summary": f"Vision Critic no disponible ({type(exc).__name__})",
            "defects": [],
        }

    if not isinstance(meta, dict) or not isinstance(meta.get("score"), int):
        return {
            "available": False,
            "ok": None,
            "score": None,
            "summary": "Vision Critic devolvió respuesta no estructurada",
            "defects": [],
        }

    score = max(1, min(10, int(meta["score"])))
    raw_defs = meta.get("defects") if isinstance(meta.get("defects"), list) else []
    clean_defs: list[dict[str, str]] = []
    for d in raw_defs[:8]:
        if isinstance(d, dict) and d.get("description"):
            clean_defs.append({
                "severity": str(d.get("severity") or "P2_VISUAL"),
                "category": str(d.get("category") or "visual_defect"),
                "description": str(d.get("description"))[:260],
                "location_hint": str(d.get("location_hint") or "")[:80],
            })
        elif isinstance(d, str) and d.strip():
            clean_defs.append({
                "severity": "P2_VISUAL",
                "category": "visual_defect",
                "description": d.strip()[:260],
                "location_hint": "",
            })

    ok_flag = bool(meta.get("ok")) and score >= 8 and not any(
        d["severity"].startswith(("P0", "P1")) for d in clean_defs
    )
    return {
        "available": True,
        "ok": ok_flag,
        "score": score,
        "summary": str(meta.get("summary") or "")[:180],
        "defects": clean_defs,
    }


async def run_review_session(
    *,
    fixer_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    fixer_model: str,
    vision_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    code: str,
    prompt: str = "",
    instruction: str = "",
    mode: str = "auto_verify",
    client_errors: list[str] | None = None,
    profile: str = "auto",
    csp_mode: str = "studio_strict",
    max_turns: int | None = None,
    on_event: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
) -> dict[str, Any]:
    """Execute the unified Review & Surgical Repair session with live SSE event emission."""
    t0 = time.perf_counter()
    usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "swarm_total_tokens": 0}
    norm_mode = (mode or "auto_verify").strip().lower()
    if norm_mode == "auto":
        norm_mode = "auto_verify"
    if max_turns is None:
        max_turns = 8 if norm_mode == "user_edit" else 6

    steps_trace: list[dict[str, Any]] = []

    async def emit(kind: str, label: str, detail: dict[str, Any] | None = None) -> None:
        ev = {
            "ts": round(time.perf_counter() - t0, 2),
            "kind": kind,
            "label": label,
            "detail": detail or {},
        }
        steps_trace.append(ev)
        if on_event is not None:
            try:
                await on_event(ev)
            except Exception:
                pass

    if not code or not code.strip():
        return {
            "ok": False,
            "changed": False,
            "action": "empty_code",
            "code": code,
            "summary": "No hay código que revisar.",
            "score": None,
            "defects": [],
            "steps": steps_trace,
            "media_recovery": media_recovery_stats,
            "usage": usage,
            "seconds": round(time.perf_counter() - t0, 2),
        }

    art_kind = "svg" if (code.lstrip().lower().startswith("<svg") and "<html" not in code.lower()) else "html"
    ws = ArtifactWorkspace(code, kind=art_kind)
    ext_errs = [str(e).strip()[:600] for e in (client_errors or []) if str(e).strip()][:15]

    async with StudioBrowserLab(profile=profile) as lab:
        # ── PHASE 1: Read-Only Deterministic Smoke Matrix + Vision Critic ──
        await emit("stage", "Ejecutando batería determinista en Chromium (Smoke Matrix)...")
        initial_smoke = await lab.run_smoke_matrix(ws.code, profile=profile, csp_mode=csp_mode)
        resolved_profile = str(initial_smoke.get("profile") or "web_app")

        # Merge client-reported WKWebView errors as P0/P1 defects if not already seen
        initial_defects = list(initial_smoke.get("defects") or [])
        for ce in ext_errs:
            if not any(ce[:80] in str(d.get("description", "")) for d in initial_defects):
                initial_defects.append({
                    "severity": "P0_CRASH",
                    "category": "client_webview_error",
                    "description": f"Error reportado en Vista Previa WKWebView: {ce[:280]}",
                })
        initial_smoke["defects"] = initial_defects
        initial_smoke["p0_p1_count"] = sum(
            1 for d in initial_defects if str(d.get("severity", "")).startswith(("P0", "P1"))
        )
        initial_smoke["ok"] = initial_smoke["p0_p1_count"] == 0

        rel0 = initial_smoke.get("reload") or {}
        await emit(
            "probe",
            f"Smoke Matrix ({resolved_profile}): {initial_smoke['p0_p1_count']} P0/P1 · {len(initial_defects)} total · FPS {rel0.get('raf_fps', 0)}",
            {"p0_p1": initial_smoke["p0_p1_count"], "fps": rel0.get("raf_fps", 0), "defects": initial_defects[:5]},
        )

        # Call Vision Critic on 2x2 Contact Sheet unless already hard-crashing with blank page in auto_fix mode
        initial_critic: dict[str, Any] = {"available": False, "ok": None, "score": None, "summary": "", "defects": []}
        sheet_b64 = str(initial_smoke.get("contact_sheet_b64") or "")
        should_run_vision = bool(sheet_b64) and (
            norm_mode in ("auto_verify", "polish", "user_edit")
            or (norm_mode == "auto_fix" and initial_smoke["p0_p1_count"] == 0)
        )
        if should_run_vision:
            fov_init_crops = initial_smoke.get("foveated_crops_b64")
            fov_init_meta = initial_smoke.get("foveated_qa")
            if isinstance(fov_init_meta, dict):
                n_fc = len(fov_init_crops or [])
                await emit("critic", f"Auditando pirámide foveada 2×2 + {n_fc} zoom(s) HD con Vision Critic...")
            else:
                await emit("critic", "Auditando contact sheet 2×2 con Vision Critic...")
            critic_q = instruction if norm_mode == "user_edit" else ""
            initial_critic = await call_vision_critic(
                vision_chat,
                sheet_b64,
                prompt=prompt or instruction,
                profile=resolved_profile,
                question=critic_q,
                deterministic_defects=initial_defects,
                foveated_crops=fov_init_crops,
                foveated_meta=fov_init_meta,
                usage_acc=usage,
            )
            if initial_critic.get("available"):
                await emit(
                    "critic",
                    f"Vision Critic: {initial_critic['score']}/10 — {initial_critic.get('summary') or 'revisado'}",
                    {"score": initial_critic["score"], "defects": initial_critic.get("defects", [])},
                )

        combined_defects = list(initial_defects) + list(initial_critic.get("defects") or [])
        has_p0_p1 = any(str(d.get("severity", "")).startswith(("P0", "P1")) for d in combined_defects)
        critic_score = initial_critic.get("score")
        healthy_enough = (not has_p0_p1) and (critic_score is None or critic_score >= 8)

        # Fast 0-Fixer-token exit when healthy and no explicit user edit / polish was requested
        if norm_mode in ("auto_verify", "auto_fix", "check") and healthy_enough:
            score_label = f" ({critic_score}/10)" if critic_score is not None else ""
            summary = (
                f"Verificado sin fallos P0/P1{score_label} · "
                f"{initial_critic.get('summary') or 'runtime y controles OK'}"
            )[:180]
            await emit("done", f"✓ {summary}")
            return {
                "ok": True,
                "changed": False,
                "action": "verified_healthy",
                "code": ws.code,
                "summary": summary,
                "score": critic_score,
                "defects": combined_defects,
                "playtest": {
                    "ok": True,
                    "console_errors": rel0.get("console_errors") or [],
                    "page_errors": rel0.get("page_errors") or [],
                    "is_blank": bool(rel0.get("page_blank") or rel0.get("canvas_blank")),
                    "frame_delta": float((initial_smoke.get("interaction") or {}).get("total_motion_diff") or 0.0),
                },
                "steps": steps_trace,
                "usage": usage,
                "seconds": round(time.perf_counter() - t0, 2),
            }

        # ── PHASE 2: Tool-Calling Surgical Fixer Loop ──
        best_code = ws.code
        best_tuple = _score_health_tuple(initial_smoke, initial_critic if initial_critic.get("available") else None)
        best_smoke = initial_smoke
        best_critic = initial_critic

        outline = ws.outline()
        defects_json = json.dumps(combined_defects[:10], ensure_ascii=False, indent=2)

        mode_directive = {
            "user_edit": (
                f"USER EDIT / BUG-FIX REQUEST (PRIMARY OBJECTIVE — MUST BE FULLY RESOLVED):\n{instruction}\n\n"
                "Reproduce or inspect the exact relevant code & live page state first, apply minimal surgical edits "
                "with `artifact_patch`, verify in the live browser (`browser_reload` + `browser_act` + `browser_screenshot` "
                "with `ask_vision_critic=true` if visual/orientation/layout), then call `qa_finish`."
            ),
            "polish": (
                "VISUAL & UX POLISH OBJECTIVE:\n"
                "Fix any P0/P1/P2 defects found below, remove any detected UI smells (`browser_inspect(mode='ui_smell_audit')` "
                "— Motivated Move checklist: no decorative monospace eyebrows, fake pulsing static badges, purple aurora monoculture, "
                "card inception, emoji-decorated controls, prompt leakage, or hype copy), plus apply 2-3 high-impact surgical visual/ergonomic improvements "
                "(framing, contrast, sprite readability, responsiveness, HUD spacing) without breaking any working feature. "
                "Verify with `qa_run_smoke_matrix` and `browser_screenshot(ask_vision_critic=true)` before `qa_finish`."
            ),
        }.get(
            norm_mode,
            "AUTO-REPAIR OBJECTIVE:\n"
            "Fix ALL P0/P1 runtime, gameplay, CSP, blank-canvas, and visual defects reported below with surgical edits. "
            "Verify every fix in the live browser before calling `qa_finish`.",
        )

        fixer_system = (
            "You are a principal interactive debugging & frontend/game engineering agent inside ApexStudio Review Harness.\n"
            "You have REAL tools to read/grep the FULL untruncated file, apply surgical `artifact_patch` edits (checked immediately "
            "by an HTML/JS syntax gate), reload & interact with a LIVE headless Chromium browser, inspect DOM/layout/game state, "
            "and consult the Vision Critic on screenshots (with optional coordinate/hitbox debug overlay).\n\n"
            "STRICT OPERATING RULES:\n"
            "1. NEVER guess code you haven't read. Use `artifact_grep` and `artifact_read` to inspect exact lines first.\n"
            "2. NEVER delete large sections of working code. Use targeted `artifact_patch` edits (`old_str` with 2-3 unique lines).\n"
            "3. Keep the artifact 100% self-contained / offline-safe under strict CSP (no unbundled CDN dependencies).\n"
            "4. After patching, ALWAYS call `browser_reload` and verify the exact behavior with `browser_act` / `browser_inspect` "
            "and (for visual/sprite/layout bugs) `browser_screenshot(debug_overlay=true, ask_vision_critic=true, question=...)`.\n"
            "5. Keep patches minimal & surgical — fix the root cause without bloating unrelated subsystems, and call `qa_finish` as soon as the fix is verified."
        )

        fixer_user = (
            f"Original App Prompt:\n{(prompt or 'Interactive HTML5 app / game')[:2200]}\n\n"
            f"{mode_directive}\n\n"
            f"Artifact Outline (FULL file is in workspace — use artifact_read/artifact_grep):\n"
            f"{json.dumps(outline, ensure_ascii=False)}\n\n"
            f"Phase-1 Live Browser Diagnostics (profile={resolved_profile}, csp={csp_mode}):\n"
            f"- Reload summary: {_compact_json(rel0, 1400)}\n"
            f"- Vision Critic: {json.dumps({k: initial_critic.get(k) for k in ('available', 'ok', 'score', 'summary')}, ensure_ascii=False)}\n"
            f"- Detected Defects:\n{defects_json}\n\n"
            "Begin your investigation using tools now."
        )

        messages: list[dict[str, Any]] = [
            {"role": "system", "content": fixer_system},
            {"role": "user", "content": fixer_user},
        ]

        await emit("stage", f"Iniciando Fixer quirúrgico con 9 tools (máx. {max_turns} turnos)...")
        finished_summary = ""
        finished_status = ""
        fixed_issues: list[str] = []
        media_recovery_stats = {"trimmed_images": 0, "saved_chars": 0, "recovery_retries": 0}

        for turn in range(max_turns):
            if turn == max_turns - 1 and ws.edits_applied > 0:
                messages.append({
                    "role": "user",
                    "content": f"[SYSTEM BUDGET NOTICE] Final turn ({turn + 1}/{max_turns}). You already applied {ws.edits_applied} edit(s); call `qa_finish` now to run the final regression gate.",
                })
            resp, mr = await call_chat_with_media_recovery(
                fixer_chat,
                {
                    "model": fixer_model,
                    "messages": messages,
                    "tools": REVIEW_AGENT_TOOLS,
                    "tool_choice": "auto",
                    "max_tokens": 4096,
                    "temperature": 0.15,
                    "reasoning_effort": "low",
                },
            )
            media_recovery_stats["trimmed_images"] += int(mr.get("trimmed_images") or 0)
            media_recovery_stats["saved_chars"] += int(mr.get("saved_chars") or 0)
            media_recovery_stats["recovery_retries"] += int(mr.get("recovery_retries") or 0)
            _acc_usage(usage, resp.get("usage"))
            ch0 = (resp.get("choices") or [{}])[0]
            msg0 = ch0.get("message") or {}
            tcs = msg0.get("tool_calls") or []
            txt = str(msg0.get("content") or "").strip()

            if not tcs:
                if txt:
                    finished_summary = txt[:220]
                break

            messages.append({"role": "assistant", "content": txt or None, "tool_calls": tcs})
            done_loop = False

            for tc_idx, tc in enumerate(tcs[:4]):
                tc_id = str(tc.get("id") or f"call_rev_{turn}_{tc_idx}")
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "").strip()
                raw_args = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args if isinstance(raw_args, dict) else {})
                except Exception:
                    args = {}

                result_obj: Any
                if fn_name == "artifact_read":
                    s_ln = int(args.get("start_line") or 1)
                    e_ln = int(args.get("end_line") or (s_ln + 119))
                    await emit("tool_call", f"📖 artifact_read(L{s_ln}–L{e_ln})")
                    result_obj = ws.read_lines(s_ln, e_ln)

                elif fn_name == "artifact_grep":
                    pat = str(args.get("pattern") or "")
                    await emit("tool_call", f"🔍 artifact_grep({pat[:40]!r})")
                    result_obj = ws.grep(pat, int(args.get("context_lines") or 2))

                elif fn_name == "artifact_patch":
                    edits = args.get("edits") if isinstance(args.get("edits"), list) else []
                    await emit("tool_call", f"🩹 artifact_patch({len(edits)} edit(s))")
                    result_obj = await asyncio.to_thread(ws.apply_patch, edits)
                    if result_obj.get("ok"):
                        await emit("patch", f"✓ Parche aplicado (rev {ws.revision} · sintaxis HTML/JS OK)")
                    else:
                        await emit("patch", f"⚠ Parche rechazado: {str(result_obj.get('error', ''))[:100]}")

                elif fn_name == "browser_reload":
                    vp = str(args.get("viewport") or "desktop")
                    cm = str(args.get("csp_mode") or csp_mode)
                    await emit("tool_call", f"🔄 browser_reload({vp}, {cm})")
                    rep = await lab.reload(ws.code, viewport=vp, csp_mode=cm)
                    result_obj = rep.to_compact_dict()

                elif fn_name == "browser_inspect":
                    imode = str(args.get("mode") or "aria_refs")
                    iexpr = str(args.get("expr") or "")
                    await emit("tool_call", f"🔬 browser_inspect({imode})")
                    result_obj = await lab.inspect(imode, iexpr)

                elif fn_name == "browser_act":
                    acts = args.get("actions") if isinstance(args.get("actions"), list) else []
                    await emit("tool_call", f"🎮 browser_act({len(acts)} acción(es))")
                    result_obj = await lab.act(acts)

                elif fn_name == "browser_screenshot":
                    lbl = str(args.get("label") or f"turn_{turn}")
                    clip = str(args.get("clip") or "viewport")
                    dbg = bool(args.get("debug_overlay", False))
                    ask_v = bool(args.get("ask_vision_critic", False))
                    q = str(args.get("question") or (instruction if norm_mode == "user_edit" else ""))
                    await emit("tool_call", f"📸 browser_screenshot({lbl}, overlay={dbg}, vision={ask_v})")
                    shot_bytes, meta = await lab.capture_screenshot(lbl, clip=clip, debug_overlay=dbg)
                    result_obj = dict(meta)
                    if ask_v and shot_bytes:
                        import base64

                        sb64 = base64.b64encode(shot_bytes).decode("ascii")
                        vc = await call_vision_critic(
                            vision_chat,
                            sb64,
                            prompt=prompt or instruction,
                            profile=resolved_profile,
                            question=q,
                            usage_acc=usage,
                        )
                        result_obj["vision_critic"] = vc
                        if vc.get("available"):
                            await emit("critic", f"👁️ Vision Critic ({lbl}): {vc['score']}/10 — {vc.get('summary','')[:90]}")
                            if int(vc.get("score") or 0) >= 8 and ws.edits_applied > 0 and not (lab.page_errors or lab.console_errors):
                                result_obj["next_step_hint"] = (
                                    "Vision Critic passed (>=8/10) with 0 runtime errors! "
                                    "Call `qa_finish` now to finalize unless an explicit requirement is still unresolved."
                                )

                elif fn_name == "qa_run_smoke_matrix":
                    prof = str(args.get("profile") or resolved_profile)
                    await emit("tool_call", f"🧪 qa_run_smoke_matrix({prof})")
                    sm = await lab.run_smoke_matrix(ws.code, profile=prof, csp_mode=csp_mode)
                    # Strip huge base64 before putting in tool message
                    sm_compact = {k: v for k, v in sm.items() if k not in ("contact_sheet_b64", "foveated_crops_b64")}
                    result_obj = sm_compact
                    cand_tuple = _score_health_tuple(sm, None)
                    if cand_tuple >= best_tuple and ws.code != best_code:
                        best_code = ws.code
                        best_tuple = cand_tuple
                        best_smoke = sm

                elif fn_name == "qa_finish":
                    finished_status = str(args.get("status") or "fixed")
                    finished_summary = str(args.get("summary") or "Revisión completada.")[:220]
                    fixed_issues = [str(x)[:160] for x in (args.get("fixed_issues") or [])][:8]
                    await emit("stage", "Ejecutando verificación final de regresión (Regression Latch)...")
                    final_sm = await lab.run_smoke_matrix(ws.code, profile=resolved_profile, csp_mode=csp_mode)
                    final_vc = initial_critic
                    if final_sm.get("contact_sheet_b64"):
                        final_vc = await call_vision_critic(
                            vision_chat,
                            str(final_sm["contact_sheet_b64"]),
                            prompt=prompt or instruction,
                            profile=resolved_profile,
                            question=instruction if norm_mode == "user_edit" else "",
                            deterministic_defects=final_sm.get("defects") or [],
                            foveated_crops=final_sm.get("foveated_crops_b64"),
                            foveated_meta=final_sm.get("foveated_qa"),
                            usage_acc=usage,
                        )
                    cand_tuple = _score_health_tuple(final_sm, final_vc if final_vc.get("available") else None)
                    # Gate: block finish if P0 crash introduced and we still have turns left
                    has_p0_now = any(str(d.get("severity", "")).startswith("P0") for d in (final_sm.get("defects") or []))
                    if has_p0_now and turn < max_turns - 1:
                        result_obj = {
                            "accepted": False,
                            "reason": "REGRESSION_GATE_BLOCKED: P0 runtime/blank error still present. Fix it before finishing.",
                            "defects": (final_sm.get("defects") or [])[:6],
                            "vision_critic": final_vc,
                        }
                        await emit("gate", f"⚠ Regression Gate bloqueó cierre ({len(final_sm.get('defects') or [])} defecto(s))")
                    else:
                        if norm_mode == "user_edit" and not has_p0_now and ws.edits_applied > 0:
                            best_code = ws.code
                            best_tuple = cand_tuple
                            best_smoke = final_sm
                            best_critic = final_vc
                        elif cand_tuple >= best_tuple and ws.edits_applied > 0:
                            best_code = ws.code
                            best_tuple = cand_tuple
                            best_smoke = final_sm
                            best_critic = final_vc
                        result_obj = {
                            "accepted": True,
                            "final_p0_p1": final_sm.get("p0_p1_count", 0),
                            "vision_score": final_vc.get("score"),
                        }
                        done_loop = True

                else:
                    result_obj = {"error": f"Unknown tool: {fn_name}"}

                messages.append({
                    "role": "tool",
                    "tool_call_id": tc_id,
                    "name": fn_name,
                    "content": _compact_json(result_obj, max_chars=4600),
                })

            if done_loop:
                break

        # Final safety check if loop ended without qa_finish while edits were made
        if ws.edits_applied > 0 and ws.code != best_code:
            await emit("stage", "Validando estado final tras finalizar turnos...")
            end_sm = await lab.run_smoke_matrix(ws.code, profile=resolved_profile, csp_mode=csp_mode)
            end_rel = end_sm.get("reload") or {}
            await emit(
                "probe",
                f"Smoke final ({resolved_profile}): {end_sm.get('p0_p1_count', 0)} P0/P1 · FPS {end_rel.get('raf_fps', 0)}",
                {"p0_p1": end_sm.get("p0_p1_count", 0), "defects": (end_sm.get("defects") or [])[:5]},
            )
            end_vc = best_critic
            if end_sm.get("contact_sheet_b64"):
                end_vc = await call_vision_critic(
                    vision_chat,
                    str(end_sm["contact_sheet_b64"]),
                    prompt=prompt or instruction,
                    profile=resolved_profile,
                    question=instruction if norm_mode == "user_edit" else "",
                    deterministic_defects=end_sm.get("defects") or [],
                    foveated_crops=end_sm.get("foveated_crops_b64"),
                    foveated_meta=end_sm.get("foveated_qa"),
                    usage_acc=usage,
                )
                if end_vc.get("available"):
                    await emit(
                        "critic",
                        f"Vision Critic final: {end_vc['score']}/10 — {end_vc.get('summary') or 'revisado'}",
                        {"score": end_vc["score"], "defects": end_vc.get("defects", [])},
                    )
            end_tuple = _score_health_tuple(end_sm, end_vc if end_vc.get("available") else None)
            has_p0_end = any(str(d.get("severity", "")).startswith("P0") for d in (end_sm.get("defects") or []))
            if (norm_mode == "user_edit" and not has_p0_end) or (end_tuple >= best_tuple):
                best_code = ws.code
                best_tuple = end_tuple
                best_smoke = end_sm
                best_critic = end_vc
            else:
                await emit("gate", "↩ Rollback automático al mejor checkpoint verificado (evitada regresión)")
                ws.restore(best_code)

        changed = best_code.strip() != ws.initial_code.strip()
        final_defects = list(best_smoke.get("defects") or []) + list((best_critic or {}).get("defects") or [])
        final_score = (best_critic or {}).get("score")
        final_ok = (best_smoke.get("p0_p1_count", 0) == 0) and (final_score is None or final_score >= 7)
        rel_f = best_smoke.get("reload") or {}

        if not finished_summary:
            if changed:
                sc_s = f" · {final_score}/10" if final_score is not None else ""
                finished_summary = f"Aplicados {ws.edits_applied} parche(s) quirúrgico(s){sc_s}."
            else:
                finished_summary = (
                    (best_critic or {}).get("summary")
                    or "Se mantuvo la versión original verificada sin regresiones."
                )[:180]

        action_label = (
            ("user_edit_verified" if norm_mode == "user_edit" else (finished_status or "surgical_repair"))
            if changed
            else "kept_original"
        )
        await emit("done", f"{'✓' if final_ok else '⚠'} {finished_summary}")

        return {
            "ok": final_ok,
            "changed": changed,
            "action": action_label,
            "code": best_code,
            "summary": finished_summary,
            "score": final_score,
            "edits_applied": ws.edits_applied,
            "fixed_issues": fixed_issues,
            "defects": final_defects[:10],
            "playtest": {
                "ok": best_smoke.get("ok", False),
                "console_errors": rel_f.get("console_errors") or [],
                "page_errors": rel_f.get("page_errors") or [],
                "is_blank": bool(rel_f.get("page_blank") or rel_f.get("canvas_blank")),
                "frame_delta": float((best_smoke.get("interaction") or {}).get("total_motion_diff") or 0.0),
            },
            "steps": steps_trace,
            "usage": usage,
            "seconds": round(time.perf_counter() - t0, 2),
        }
