#!/usr/bin/env python3
"""Zero-dependency Model Context Protocol (MCP) stdio server for ApexSwarm.

Exposes ApexSwarm's proprietary capabilities (multi-lane visual/code synthesis,
BrowserLab + Vision Critic review sessions, offline macOS sandbox verification,
and Z-Image-Turbo asset generation) as standard MCP tools consumable by any
open-source coding harness (`opencode`, `omp`, `pi`, `goose`, `codex`, etc.).
"""

from __future__ import annotations

import ast
import base64
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

SERVER_NAME = "apexswarm-mcp"
SERVER_VERSION = "0.3.2"
SUPPORTED_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")

_TRANSIENT_PREFIXES = ("/tmp/", "/private/tmp/", "/var/folders/", "/private/var/folders/")


def _proxy_base_url() -> str:
    raw = (
        os.environ.get("APEX_PROXY_URL")
        or os.environ.get("NEXTLM_APEX_URL")
        or "http://127.0.0.1:18940"
    ).rstrip("/")
    if raw.endswith("/v1"):
        raw = raw[:-3]
    return raw


def _workspace_dir() -> Path:
    raw = os.environ.get("APEX_WORKSPACE_DIR") or os.getcwd()
    return Path(raw).expanduser().resolve()


def _resolve_safe_path(raw_path: str, *, must_exist: bool = False) -> Path:
    if not raw_path or not raw_path.strip():
        raise ValueError("file path is required")
    p = Path(raw_path.strip()).expanduser()
    if not p.is_absolute():
        p = (_workspace_dir() / p).resolve()
    else:
        p = p.resolve()
    posix = p.as_posix() + ("/" if p.is_dir() else "")
    tmpdir = os.environ.get("TMPDIR", "").rstrip("/")
    for bad in _TRANSIENT_PREFIXES:
        if posix == bad.rstrip("/") or posix.startswith(bad):
            raise ValueError(f"Deliverable path cannot be inside transient directory: {p}")
    if tmpdir and (posix == tmpdir or posix.startswith(tmpdir + "/")):
        raise ValueError(f"Deliverable path cannot be inside TMPDIR: {p}")
    ws = _workspace_dir().resolve()
    if not p.is_relative_to(ws):
        raise ValueError(f"Path must remain inside workspace directory ({ws}): {p}")
    if must_exist and not p.is_file():
        raise FileNotFoundError(f"File not found: {p}")
    return p


def _http_post_json(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "application/json",
            "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'local')}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = ""
        try:
            detail = exc.read().decode("utf-8", errors="replace")[:400]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code} from {url}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Cannot reach ApexSwarm server at {url}: {exc.reason}") from exc


_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)\s*\n([\s\S]*?)```")


def extract_artifact_code(text: str, preferred_kind: str = "auto") -> tuple[str, str]:
    """Extract synthesized artifact code and detected kind from completion text."""
    trimmed = (text or "").strip()
    if not trimmed:
        return ("code", "")

    best: tuple[str, str] | None = None
    for match in _FENCE_RE.finditer(trimmed):
        lang = match.group(1).strip().lower()
        code = match.group(2).strip()
        if len(code) < 16:
            continue
        low = code.lower()
        has_html = (
            "<!doctype html" in low
            or "<html" in low
            or ("<body" in low and "</body>" in low)
            or ("<canvas" in low and "<script" in low)
        )
        has_svg = "<svg" in low and "</svg>" in low
        if (lang in ("html", "htm") and has_html) or has_html:
            kind = "html"
        elif (lang == "svg" or low.startswith("<svg")) and has_svg:
            kind = "svg"
        elif lang in ("html", "htm", "svg"):
            continue
        elif lang in ("python", "py"):
            kind = "python"
        elif lang in ("js", "javascript", "ts", "typescript"):
            kind = "javascript"
        else:
            kind = lang or "code"

        if best is None:
            best = (kind, code)
        else:
            b_kind, b_code = best
            if (preferred_kind != "auto" and kind == preferred_kind and b_kind != preferred_kind) or (
                kind == "html" and b_kind != "html"
            ) or (len(code) > len(b_code) and (b_kind != "html" or kind == "html")):
                best = (kind, code)

    if best is not None:
        return best

    low = trimmed.lower()
    if "<!doctype html" in low or ("<html" in low and "</html>" in low):
        return ("html", trimmed)
    if low.startswith("<svg") and "</svg>" in low:
        return ("svg", trimmed)
    # Never mislabel plain text or raster image markdown as "html" or "svg"!
    if preferred_kind in ("html", "htm", "svg"):
        return ("text", trimmed)
    return (preferred_kind if preferred_kind != "auto" else "text", trimmed)


# ---------------------------------------------------------------------------
# Tool Implementations
# ---------------------------------------------------------------------------

def tool_synthesize_artifact(args: dict[str, Any]) -> dict[str, Any]:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        return {"ok": False, "error": "prompt is required"}
    out_path = _resolve_safe_path(str(args.get("output_path") or ""))
    kind_hint = str(args.get("kind") or "auto").strip().lower()
    ext = out_path.suffix.lower()
    if kind_hint == "auto":
        if ext in (".html", ".htm"):
            kind_hint = "html"
        elif ext == ".svg":
            kind_hint = "svg"
    model = str(args.get("model") or "apex-swarm-auto").strip()
    effort = str(args.get("reasoning_effort") or "").strip().lower()
    compute_tier = str(args.get("apex_compute") or os.environ.get("APEX_COMPUTE_TIER") or "").strip().lower()
    if not compute_tier:
        try:
            _tf = _workspace_dir() / ".apex_compute_tier"
            if _tf.is_file():
                compute_tier = _tf.read_text(encoding="utf-8").strip().lower()
        except Exception:
            compute_tier = ""
    if compute_tier in ("balanced", "deep", "ultra"):
        if compute_tier == "ultra":
            effort = "xhigh"
            if model == "apex-swarm-auto":
                model = "apex-swarm-max"
        elif compute_tier == "deep":
            effort = "high"
            if model == "apex-swarm-auto":
                model = "apex-swarm-max"
        else:
            if not effort:
                effort = "medium"
    elif not effort:
        effort = "medium"

    messages: list[dict[str, str]] = []
    user_prompt = prompt
    default_mt = 12288
    is_research_req = (
        kind_hint == "research"
        or prompt.lower().startswith(("/research ", "/investiga "))
        or bool(args.get("research"))
    )
    if is_research_req:
        if not user_prompt.lower().startswith(("/research ", "/investiga ")):
            user_prompt = f"/research {user_prompt}"
        if ext in (".html", ".htm") or kind_hint in ("html", "htm"):
            kind_hint = "html"
            default_mt = 32768
            messages.append({
                "role": "system",
                "content": (
                    "Deliver ONE complete, self-contained editorial Deep Research report as an HTML5 document "
                    "(<!DOCTYPE html>...</html> with clean typography, structured multi-axis sections, comparative tables, "
                    "optional inline SVG charts, and verified citations — NEVER fabricate URLs and NEVER substitute a 3D/WebGL diorama) "
                    "inside a ```html fenced block."
                ),
            })
        else:
            default_mt = 16384
    elif kind_hint in ("html", "htm"):
        default_mt = 32768
        messages.append({
            "role": "system",
            "content": (
                "Deliver ONE complete, self-contained, interactive HTML5 file (<!DOCTYPE html>...</html>, "
                "using Three.js/WebGL for 3D scenes or Canvas/DOM for 2D apps) inside a ```html fenced block. "
                "NEVER substitute a static raster image or plain prose when an HTML5/3D scene is requested."
            ),
        })
        if not re.search(r"\b(?:html5?|webgl|three\.?js|canvas)\b", user_prompt, re.I):
            _wants_3d_hint = bool(re.search(r"\b(?:3d|three\.?js|webgl2?|diorama|pagoda|galleon|orrery|shader|glsl|raymarch|orbit\s*controls?)\b", user_prompt, re.I))
            _tag = "HTML5/WebGL" if _wants_3d_hint else "HTML5"
            user_prompt = f"{user_prompt}\n\n[Deliver as a self-contained interactive {_tag} application in index.html]"
    elif kind_hint == "svg":
        messages.append({
            "role": "system",
            "content": "Deliver ONE complete standalone vector SVG file (<svg ...>...</svg>) inside an ```svg fenced block.",
        })
        if "svg" not in user_prompt.lower():
            user_prompt = f"{user_prompt}\n\n[Deliver as a standalone SVG vector graphic]"
    messages.append({"role": "user", "content": user_prompt})

    payload: dict[str, Any] = {
        "model": model,
        "stream": False,
        "messages": messages,
        "max_tokens": int(args.get("max_tokens") or default_mt),
    }
    if is_research_req:
        payload["apex_mode"] = "research"
    if model != "apex-swarm-fast" and effort not in ("", "none", "off"):
        payload["reasoning_effort"] = effort
    if model != "apex-swarm-fast" and compute_tier in ("balanced", "deep", "ultra"):
        payload["apex_compute"] = compute_tier
    if args.get("eco"):
        payload["apex_eco"] = True

    resp = _http_post_json(f"{_proxy_base_url()}/v1/chat/completions", payload, timeout=600.0)
    choices = resp.get("choices") or []
    content = ""
    if choices:
        content = str((choices[0].get("message") or {}).get("content") or "")
    detected_kind, code = extract_artifact_code(content, preferred_kind=kind_hint)
    if not code:
        return {"ok": False, "error": "ApexSwarm returned empty artifact content"}
    if kind_hint in ("html", "htm") and detected_kind != "html":
        return {
            "ok": False,
            "error": f"Expected self-contained HTML artifact for {out_path.name}, but received non-HTML {detected_kind} response.",
        }
    if kind_hint == "svg" and detected_kind != "svg":
        return {
            "ok": False,
            "error": f"Expected standalone SVG artifact for {out_path.name}, but received non-SVG {detected_kind} response.",
        }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(code, encoding="utf-8")

    x_apex = resp.get("x_apex") or {}
    usage = resp.get("usage") or {}
    playtest_verified = bool(x_apex.get("playtest_verified"))
    if is_research_req:
        note_text = (
            "Deep Research report (including live web grounding and anti-hallucination URL audit) is COMPLETE and saved to disk. "
            "Do NOT call websearch or webfetch loops afterward; run ONE apex_visual_audit if HTML, then stop and reply concisely."
        )
    elif playtest_verified:
        note_text = (
            "Artifact written to disk and ALREADY verified in headless Chromium (0 console/page errors, live rendering & interactive motion confirmed). "
            "Do NOT call apex_visual_audit again — STOP calling tools and reply concisely to the user in their language!"
        )
    else:
        note_text = "Artifact written to disk. Use surgical edit tools for any subsequent modifications."
    return {
        "ok": True,
        "output_path": str(out_path),
        "kind": detected_kind,
        "bytes": len(code.encode("utf-8")),
        "lines": code.count("\n") + 1,
        "verified": playtest_verified,
        "tier": x_apex.get("tier"),
        "lanes": x_apex.get("lanes"),
        "total_tokens": usage.get("total_tokens"),
        "note": note_text,
    }


def tool_visual_audit(args: dict[str, Any]) -> dict[str, Any]:
    target = _resolve_safe_path(str(args.get("file_path") or ""), must_exist=True)
    code = target.read_text(encoding="utf-8")
    prompt = str(args.get("prompt") or target.stem)
    apply_fix = bool(args.get("apply_fix", False))
    mode = str(args.get("mode") or ("auto_fix" if apply_fix else "auto_verify"))
    profile = "svg" if target.suffix.lower() == ".svg" else "auto"
    client_errors = [str(x) for x in (args.get("client_errors") or [])]
    multiview_3d_issues: list[str] = []
    if target.suffix.lower() in (".html", ".htm") and (
        "webglrenderer" in code.lower() or "three" in code.lower()
    ):
        try:
            import asyncio as _asyncio
            from inkling_lab import visual_judge as _vj
            if hasattr(_vj, "audit_3d_scene_multiview"):
                _mv = _asyncio.run(_vj.audit_3d_scene_multiview(code, timeout_sec=14.0))
                if isinstance(_mv, dict) and _mv.get("ok"):
                    multiview_3d_issues = list(_mv.get("geometry_issues") or [])
                    for _gi in multiview_3d_issues:
                        if _gi not in client_errors:
                            client_errors.append(_gi)
        except Exception:
            pass

    body = {
        "code": code,
        "prompt": prompt,
        "instruction": str(args.get("instruction") or ""),
        "mode": mode,
        "profile": profile,
        "csp_mode": "studio_strict",
        "client_errors": client_errors,
        "stream": False,
    }
    try:
        res = _http_post_json(f"{_proxy_base_url()}/v1/apex/review_session", body, timeout=240.0)
    except RuntimeError as exc:
        if "HTTP 404" not in str(exc):
            raise
        if apply_fix:
            res = _http_post_json(
                f"{_proxy_base_url()}/v1/apex/harness_step",
                {
                    "code": code,
                    "prompt": prompt,
                    "client_errors": client_errors,
                    "mode": "auto_fix" if mode == "auto_fix" else "polish",
                },
                timeout=240.0,
            )
        else:
            va = _http_post_json(
                f"{_proxy_base_url()}/v1/apex/visual_audit",
                {"code": code, "prompt": prompt},
                timeout=120.0,
            )
            res = {
                "ok": bool(va.get("ok", False)),
                "changed": False,
                "action": va.get("status", "visual_audit"),
                "score": va.get("score"),
                "summary": va.get("summary"),
                "defects": va.get("issues") or [],
            }
            # If vision endpoint is unavailable on this backend, run real headless Chromium playtest!
            if va.get("status") == "unavailable" and target.suffix.lower() in (".html", ".htm"):
                try:
                    import asyncio
                    from inkling_lab import web_playtester
                    pt = asyncio.run(web_playtester.interactive_playtest(code))
                    compact = web_playtester.playtest_to_compact_dict(pt)
                    errs = list(compact.get("console_errors") or []) + list(compact.get("page_errors") or [])
                    res = {
                        "ok": bool(compact.get("ok")) and not errs and not compact.get("is_blank"),
                        "changed": False,
                        "action": "chromium_playtest",
                        "score": 9 if (compact.get("ok") and not errs and not compact.get("is_blank")) else 3,
                        "summary": f"Chromium playtest ok={compact.get('ok')} blank={compact.get('is_blank')} frame_delta={compact.get('frame_delta')} hud_overlap={compact.get('hud_overlap_ratio')}",
                        "defects": errs,
                        "playtest": compact,
                    }
                except Exception as pt_exc:
                    res["summary"] = f"{res.get('summary') or 'visual_audit unavailable'} (playtest fallback error: {pt_exc})" 
    wrote_fix = False
    updated_code = str(res.get("code") or "")
    if apply_fix and res.get("changed") and updated_code:
        # Anti-destruction truncation guard (mirrors LiveArtifactPane)
        if len(code) > 4000 and len(updated_code) < int(len(code) * 0.55):
            return {
                "ok": False,
                "file_path": str(target),
                "changed": False,
                "error": f"Blocked truncated repair ({len(updated_code)} vs {len(code)} chars)",
            }
        target.write_text(updated_code, encoding="utf-8")
        wrote_fix = True

    return {
        "ok": bool(res.get("ok", True)),
        "file_path": str(target),
        "changed": wrote_fix,
        "action": res.get("action"),
        "score": res.get("score"),
        "summary": res.get("summary"),
        "defects": list(res.get("defects") or []) + [x for x in multiview_3d_issues if x not in (res.get("defects") or [])],
        "multiview_3d_issues": multiview_3d_issues,
    }


def tool_verify_code(args: dict[str, Any]) -> dict[str, Any]:
    target = _resolve_safe_path(str(args.get("file_path") or ""), must_exist=True)
    code = target.read_text(encoding="utf-8")
    ext = target.suffix.lower()
    lang = str(args.get("language") or ("js" if ext in (".js", ".mjs", ".cjs") else "python")).lower()
    timeout = min(15, max(1, int(args.get("timeout_sec") or 8)))

    if lang == "python":
        try:
            ast.parse(code, filename=str(target))
        except SyntaxError as syn:
            return {
                "ok": False,
                "file_path": str(target),
                "language": "python",
                "returncode": 1,
                "stdout": "",
                "stderr": f"SyntaxError at line {syn.lineno}: {syn.msg}",
            }

    res = _http_post_json(
        f"{_proxy_base_url()}/v1/apex/sandbox/run",
        {"code": code, "language": lang, "timeout": timeout},
        timeout=float(timeout + 10),
    )
    res["file_path"] = str(target)
    return res


def _flux_base_url() -> str:
    raw = os.environ.get("APEX_FLUX_URL")
    if raw:
        return raw.rstrip("/")
    port = os.environ.get("APEX_FLUX_PORT") or "18077"
    return f"http://127.0.0.1:{port}"


def tool_generate_image(args: dict[str, Any]) -> dict[str, Any]:
    prompt = str(args.get("prompt") or "").strip()
    if not prompt:
        return {"ok": False, "error": "prompt is required"}
    out_path = _resolve_safe_path(str(args.get("output_path") or "generated.png"))
    width = max(256, min(1536, int(args.get("width") or 1024)))
    height = max(256, min(1536, int(args.get("height") or 1024)))
    steps = int(args.get("steps") or 4)
    seed = int(args.get("seed")) if args.get("seed") is not None else int(os.getpid() % 100000)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    # 1) Try OpenAI-compatible /v1/images/generations on ApexSwarm proxy
    try:
        res = _http_post_json(
            f"{_proxy_base_url()}/v1/images/generations",
            {
                "prompt": prompt,
                "width": width,
                "height": height,
                "steps": steps,
                "seed": seed,
                "response_format": "b64_json",
            },
            timeout=180.0,
        )
        items = res.get("data") or []
        b64 = str((items[0] if items else {}).get("b64_json") or "")
        if b64:
            raw = base64.b64decode(b64)
            out_path.write_bytes(raw)
            return {
                "ok": True,
                "output_path": str(out_path),
                "bytes": len(raw),
                "width": width,
                "height": height,
                "model": res.get("model", "z-image-turbo"),
            }
    except RuntimeError as exc:
        if "HTTP 404" not in str(exc) and "HTTP 503" not in str(exc):
            raise

    # 2) Direct fallback to local MFLUX server (:18077, e.g. z-image-turbo-mflux-q8)
    flux_url = _flux_base_url()
    flux_payload: dict[str, Any] = {
        "prompt": prompt,
        "width": width,
        "height": height,
        "steps": steps,
        "seed": seed,
        "output": str(out_path),
        "return_b64": False,
    }
    if args.get("negative_prompt"):
        flux_payload["negative_prompt"] = str(args["negative_prompt"])
    fres = _http_post_json(f"{flux_url}/generate", flux_payload, timeout=180.0)
    try:
        _http_post_json(f"{flux_url}/unload", {}, timeout=15.0)
    except Exception:
        pass
    if not fres.get("ok") or not out_path.is_file():
        return {"ok": False, "error": str(fres.get("error") or "MFLUX image generation failed")}
    return {
        "ok": True,
        "output_path": str(out_path),
        "bytes": out_path.stat().st_size,
        "width": width,
        "height": height,
        "elapsed_sec": fres.get("elapsed_sec"),
        "model": fres.get("model", "z-image-turbo"),
        "note": "Image saved to workspace and automatically displayed in the Studio chat.",
    }


TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "apex_synthesize_artifact",
        "description": (
            "Synthesize a complete initial HTML5 interactive web app, 2D game, data dashboard, "
            "constructive SVG, 3D scene, or verified algorithm using ApexSwarm and write it directly "
            "to output_path. Pass the user's exact verbatim prompt WITHOUT injecting 'WebGL' or '3D' "
            "unless the user explicitly requested 3D. Use ONLY for initial creation; for modifying "
            "existing files ALWAYS use surgical edit tools."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Full specification of the artifact to create."},
                "output_path": {"type": "string", "description": "Workspace file path to write (e.g. index.html, scene.svg, solver.py)."},
                "kind": {"type": "string", "enum": ["auto", "html", "svg", "python", "javascript", "research"], "default": "auto"},
                "model": {"type": "string", "enum": ["apex-swarm-auto", "apex-swarm-max", "apex-swarm-fast"], "default": "apex-swarm-auto"},
                "reasoning_effort": {"type": "string", "enum": ["none", "low", "medium", "high", "xhigh"], "default": "medium"},
                "apex_compute": {"type": "string", "enum": ["balanced", "deep", "ultra"], "description": "Compute/quality tier: balanced (<30s), deep (Pro), or ultra (max studio quality)."},
                "research": {"type": "boolean", "default": False, "description": "Enable Live-Web Deep Research mode for editorial synthesis."},
                "eco": {"type": "boolean", "default": False, "description": "Enable lower-VRAM Eco compute profile for this call."},
                "max_tokens": {"type": "integer", "minimum": 256, "maximum": 65536, "description": "Optional maximum completion tokens override."},
            },
            "required": ["prompt", "output_path"],
        },
    },
    {
        "name": "apex_visual_audit",
        "description": (
            "Run ApexSwarm BrowserLab playtester + Vision Critic QA on an HTML or SVG file "
            "to detect JS runtime errors, blank canvases, layout defects, or interaction bugs."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the .html or .svg file to audit."},
                "prompt": {"type": "string", "description": "Original goal/prompt of the artifact."},
                "instruction": {"type": "string", "description": "Optional specific check or polish instruction."},
                "apply_fix": {"type": "boolean", "default": False, "description": "If true, allow Review Agent to apply surgical repair on defects."},
                "client_errors": {"type": "array", "items": {"type": "string"}, "description": "Known JS console errors, if any."},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "apex_verify_code",
        "description": "Execute a Python or JavaScript file inside ApexSwarm's isolated offline macOS sandbox and return stdout/stderr/exit status.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "file_path": {"type": "string", "description": "Path to the .py or .js file."},
                "language": {"type": "string", "enum": ["python", "js"]},
                "timeout_sec": {"type": "integer", "minimum": 1, "maximum": 15, "default": 8},
            },
            "required": ["file_path"],
        },
    },
    {
        "name": "apex_generate_image",
        "description": (
            "Generate a high-quality local raster image (photo, illustration, concept art, icon, texture, or sprite) "
            "using the local MFLUX / Z-Image-Turbo diffusion server and save it to output_path inside the workspace. "
            "The Studio UI automatically displays images saved in the workspace."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "prompt": {"type": "string", "description": "Detailed visual prompt in English for best diffusion quality."},
                "output_path": {"type": "string", "description": "Destination PNG path inside workspace (e.g. illustration.png)."},
                "width": {"type": "integer", "default": 1024, "minimum": 256, "maximum": 1536},
                "height": {"type": "integer", "default": 1024, "minimum": 256, "maximum": 1536},
                "steps": {"type": "integer", "default": 4, "minimum": 1, "maximum": 20},
                "seed": {"type": "integer"},
            },
            "required": ["prompt", "output_path"],
        },
    },
]

_TOOL_HANDLERS = {
    "apex_synthesize_artifact": tool_synthesize_artifact,
    "apex_visual_audit": tool_visual_audit,
    "apex_verify_code": tool_verify_code,
    "apex_generate_image": tool_generate_image,
}


# ---------------------------------------------------------------------------
# JSON-RPC 2.0 Dispatcher & Stdio Loop (Newline JSON + Content-Length support)
# ---------------------------------------------------------------------------

def handle_rpc_message(msg: dict[str, Any]) -> dict[str, Any] | None:
    method = msg.get("method", "")
    msg_id = msg.get("id")
    params = msg.get("params") or {}

    # Notifications do not carry an id and must not receive a response
    if msg_id is None:
        return None

    if method == "initialize":
        req_proto = str(params.get("protocolVersion") or "2024-11-05")
        negotiated = req_proto if req_proto in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[-1]
        return {
            "jsonrpc": "2.0",
            "id": msg_id,
            "result": {
                "protocolVersion": negotiated,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": SERVER_NAME, "version": SERVER_VERSION},
            },
        }

    if method == "ping":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {}}

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS_SPEC}}

    if method == "resources/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"resources": []}}

    if method == "prompts/list":
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"prompts": []}}

    if method == "tools/call":
        name = str(params.get("name") or "")
        arguments = params.get("arguments") or {}
        handler = _TOOL_HANDLERS.get(name)
        if handler is None:
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Unknown tool: {name}"},
            }
        try:
            result = handler(arguments)
            is_err = not bool(result.get("ok", True))
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(result, ensure_ascii=False)}],
                    "isError": is_err,
                },
            }
        except Exception as exc:
            err_payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            return {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(err_payload, ensure_ascii=False)}],
                    "isError": True,
                },
            }

    return {
        "jsonrpc": "2.0",
        "id": msg_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def serve_stdio() -> int:
    stdin = sys.stdin.buffer
    stdout = sys.stdout.buffer

    while True:
        first_line = stdin.readline()
        if not first_line:
            break
        stripped = first_line.strip()
        if not stripped:
            continue

        use_content_length = False
        if stripped.lower().startswith(b"content-length:"):
            use_content_length = True
            length = int(stripped.split(b":", 1)[1].strip())
            # Consume remaining headers up to blank line
            while True:
                hdr = stdin.readline()
                if not hdr or hdr in (b"\r\n", b"\n"):
                    break
            raw_body = stdin.read(length)
            if not raw_body:
                break
        else:
            raw_body = stripped

        try:
            payload = json.loads(raw_body.decode("utf-8"))
        except Exception as exc:
            err = {
                "jsonrpc": "2.0",
                "id": None,
                "error": {"code": -32700, "message": f"Parse error: {exc}"},
            }
            out_bytes = json.dumps(err).encode("utf-8") + b"\n"
            stdout.write(out_bytes)
            stdout.flush()
            continue

        resp = handle_rpc_message(payload)
        if resp is not None:
            body_bytes = json.dumps(resp, ensure_ascii=False).encode("utf-8")
            if use_content_length:
                header = f"Content-Length: {len(body_bytes)}\r\n\r\n".encode("ascii")
                stdout.write(header + body_bytes)
            else:
                stdout.write(body_bytes + b"\n")
            stdout.flush()

    return 0


if __name__ == "__main__":
    raise SystemExit(serve_stdio())
