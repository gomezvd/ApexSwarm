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
SERVER_VERSION = "0.5.0"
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


def _http_post_json(
    url: str,
    payload: dict[str, Any],
    timeout: float = 300.0,
    extra_headers: dict[str, str] | None = None,
) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "Authorization": f"Bearer {os.environ.get('OPENAI_API_KEY', 'local')}",
    }
    if extra_headers:
        headers.update(extra_headers)
    req = urllib.request.Request(
        url,
        data=data,
        method="POST",
        headers=headers,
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


# ---------------------------------------------------------------------------
# Pull-Only Memory MCP Tools (/v1/memory/* with LocalMemoryAuth)
# ---------------------------------------------------------------------------

def _memory_tools_enabled() -> bool:
    if os.environ.get("APEX_MEMORY_NAMESPACE", "").strip():
        return True
    if os.environ.get("APEX_MCP_MEMORY_TOOLS", "").strip().lower() in ("1", "true", "yes", "on"):
        return True
    raw_mode = os.environ.get("APEX_MEMORY_MODE", "off").strip().lower()
    return raw_mode in ("l0", "deterministic")


def _resolve_memory_namespace(args: dict[str, Any]) -> tuple[str | None, dict[str, Any] | None]:
    ns = str(args.get("namespace") or os.environ.get("APEX_MEMORY_NAMESPACE") or "").strip()
    if not ns:
        return (
            None,
            {
                "ok": False,
                "error": "Missing memory namespace: pass explicit 'namespace' argument or set APEX_MEMORY_NAMESPACE.",
            },
        )
    return ns, None


def _memory_auth_headers() -> dict[str, str]:
    from inkling_lab.memory_store import LocalMemoryAuth

    auth = LocalMemoryAuth(auto_create=True)
    return auth.headers()


def _memory_http_post_json(path: str, payload: dict[str, Any], timeout: float = 30.0) -> dict[str, Any]:
    url = f"{_proxy_base_url()}{path}"
    return _http_post_json(url, payload, timeout=timeout, extra_headers=_memory_auth_headers())


def tool_memory_recall(args: dict[str, Any]) -> dict[str, Any]:
    ns, err = _resolve_memory_namespace(args)
    if err is not None:
        return err
    query = str(args.get("query") or "").strip()
    if not query:
        return {"ok": False, "error": "query is required"}
    repo_root = str(args.get("repo_root") or os.environ.get("APEX_WORKSPACE_DIR") or "").strip() or None
    payload: dict[str, Any] = {
        "namespace": ns,
        "query": query,
        "limit": max(1, min(50, int(args.get("limit") or 8))),
        "min_score": float(args.get("min_score", 0.15)),
        "include_episodes": bool(args.get("include_episodes", True)),
        "include_facts": bool(args.get("include_facts", True)),
        "include_playbooks": bool(args.get("include_playbooks", True)),
        "include_stale": bool(args.get("include_stale", True)),
        "auto_inject": False,
        "update_hits": False,
        "enable_bilingual": bool(args.get("enable_bilingual", True)),
        "constraints_only": bool(args.get("constraints_only", False)),
        "max_chars": max(200, min(16000, int(args.get("max_chars") or 2400))),
    }
    if args.get("session_id"):
        payload["session_id"] = str(args["session_id"]).strip()
    if args.get("turn_index") is not None:
        payload["turn_index"] = int(args["turn_index"])
    if repo_root:
        payload["repo_root"] = repo_root
    return _memory_http_post_json("/v1/memory/recall", payload)


def tool_memory_store(args: dict[str, Any]) -> dict[str, Any]:
    ns, err = _resolve_memory_namespace(args)
    if err is not None:
        return err
    item_type = str(args.get("item_type") or "episode").strip().lower()
    content = str(args.get("content") or args.get("claim") or args.get("rule_text") or "").strip()
    if not content:
        return {"ok": False, "error": "content (or claim / rule_text) is required"}
    repo_root = str(args.get("repo_root") or os.environ.get("APEX_WORKSPACE_DIR") or "").strip() or None
    # Fail-closed trust enforcement: MCP callers may NEVER self-certify verified_oracle or user_explicit.
    payload: dict[str, Any] = {
        "namespace": ns,
        "item_type": item_type,
        "content": content,
        "trust_level": "assistant_observed",
        "verified_by": "",
    }
    for opt_k in (
        "kind",
        "category",
        "scope_pattern",
        "file_anchors",
        "source_episode_ids",
        "git_sha",
        "git_anchor_sha",
        "session_id",
        "swarm_id",
        "confidence",
        "ttl_seconds",
    ):
        if opt_k in args and args[opt_k] is not None:
            payload[opt_k] = args[opt_k]
    if repo_root:
        payload["repo_root"] = repo_root
    return _memory_http_post_json("/v1/memory/store", payload)


def tool_memory_verify_anchor(args: dict[str, Any]) -> dict[str, Any]:
    ns, err = _resolve_memory_namespace(args)
    if err is not None:
        return err
    item_id = str(args.get("item_id") or "").strip()
    file_anchors = args.get("file_anchors")
    if not item_id and file_anchors is None:
        return {"ok": False, "error": "item_id or file_anchors is required"}
    repo_root = str(args.get("repo_root") or os.environ.get("APEX_WORKSPACE_DIR") or "").strip() or None
    payload: dict[str, Any] = {"namespace": ns}
    if item_id:
        payload["item_id"] = item_id
    if file_anchors is not None:
        payload["file_anchors"] = file_anchors
    if args.get("git_anchor_sha"):
        payload["git_anchor_sha"] = str(args["git_anchor_sha"])
    if "check_git_dirty" in args:
        payload["check_git_dirty"] = bool(args["check_git_dirty"])
    if repo_root:
        payload["repo_root"] = repo_root
    return _memory_http_post_json("/v1/memory/verify", payload)


def tool_memory_list_playbooks(args: dict[str, Any]) -> dict[str, Any]:
    ns, err = _resolve_memory_namespace(args)
    if err is not None:
        return err
    payload: dict[str, Any] = {
        "namespace": ns,
        "status": args.get("status", "active"),
        "limit": max(1, min(200, int(args.get("limit") or 50))),
    }
    return _memory_http_post_json("/v1/memory/playbooks", payload)


def tool_memory_forget(args: dict[str, Any]) -> dict[str, Any]:
    ns, err = _resolve_memory_namespace(args)
    if err is not None:
        return err
    item_id = str(args.get("item_id") or "").strip() or None
    query = str(args.get("query") or "").strip() or None
    if not item_id and not query:
        return {"ok": False, "error": "item_id or query is required"}
    payload: dict[str, Any] = {"namespace": ns}
    if item_id:
        payload["item_id"] = item_id
    if query:
        payload["query"] = query
    if args.get("item_type"):
        payload["item_type"] = str(args["item_type"])
    return _memory_http_post_json("/v1/memory/forget", payload)


MEMORY_TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "memory_recall",
        "description": (
            "Pull-only deterministic recall from ApexSwarm workspace memory (FTS5 + ByteEngramIndex + "
            "read-time <2ms file/git staleness verification). Requires explicit namespace or APEX_MEMORY_NAMESPACE."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search query, symbol name, error code, or file path."},
                "namespace": {"type": "string", "description": "Workspace memory namespace (defaults to APEX_MEMORY_NAMESPACE)."},
                "limit": {"type": "integer", "default": 8, "minimum": 1, "maximum": 50},
                "min_score": {"type": "number", "default": 0.15},
                "include_stale": {"type": "boolean", "default": True},
                "include_episodes": {"type": "boolean", "default": True},
                "include_facts": {"type": "boolean", "default": True},
                "include_playbooks": {"type": "boolean", "default": True},
                "enable_bilingual": {"type": "boolean", "default": True, "description": "Enable deterministic ES<->EN concept bridge."},
                "constraints_only": {"type": "boolean", "default": False, "description": "Format recalled items as anti-parrot constraints only."},
                "session_id": {"type": "string", "description": "Optional session identifier for cooldown tracking."},
                "max_chars": {"type": "integer", "default": 2400},
                "repo_root": {"type": "string", "description": "Optional repository root for anchor freshness checks."},
            },
            "required": ["query"],
        },
    },
    {
        "name": "memory_store",
        "description": (
            "Store a secret-scrubbed observation episode or anchored semantic fact into ApexSwarm workspace memory. "
            "MCP writes are always capped at assistant_observed trust (cannot self-certify oracle verification)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "content": {"type": "string", "description": "Verbatim episode text or anchored semantic fact claim."},
                "item_type": {"type": "string", "enum": ["episode", "fact", "playbook"], "default": "episode"},
                "namespace": {"type": "string", "description": "Workspace memory namespace (defaults to APEX_MEMORY_NAMESPACE)."},
                "kind": {"type": "string", "default": "observation"},
                "category": {"type": "string", "default": "general"},
                "scope_pattern": {"type": "string", "description": "Optional scope glob/module pattern."},
                "file_anchors": {"type": "array", "items": {"type": "object"}},
                "repo_root": {"type": "string"},
            },
            "required": ["content"],
        },
    },
    {
        "name": "memory_verify_anchor",
        "description": "Verify file/git freshness anchors for a stored memory item_id or explicit file_anchors list (<2ms).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_id": {"type": "string", "description": "Stored semantic fact or episode ID to verify."},
                "file_anchors": {"type": "array", "items": {"type": "object"}},
                "namespace": {"type": "string", "description": "Workspace memory namespace (defaults to APEX_MEMORY_NAMESPACE)."},
                "repo_root": {"type": "string"},
                "git_anchor_sha": {"type": "string"},
                "check_git_dirty": {"type": "boolean", "default": False},
            },
        },
    },
    {
        "name": "memory_list_playbooks",
        "description": "List active (or quarantined) ACE procedural playbooks stored for the workspace memory namespace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "namespace": {"type": "string", "description": "Workspace memory namespace (defaults to APEX_MEMORY_NAMESPACE)."},
                "status": {"type": "string", "default": "active"},
                "limit": {"type": "integer", "default": 50, "minimum": 1, "maximum": 200},
            },
        },
    },
    {
        "name": "memory_forget",
        "description": "Delete/invalidate memory entries by item_id or query within a workspace namespace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "item_id": {"type": "string", "description": "Exact episode/fact/playbook ID to forget."},
                "query": {"type": "string", "description": "Search query matching items to forget."},
                "item_type": {"type": "string", "enum": ["episode", "fact", "playbook"]},
                "namespace": {"type": "string", "description": "Workspace memory namespace (defaults to APEX_MEMORY_NAMESPACE)."},
            },
        },
    },
]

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
    "memory_recall": tool_memory_recall,
    "memory_store": tool_memory_store,
    "memory_verify_anchor": tool_memory_verify_anchor,
    "memory_list_playbooks": tool_memory_list_playbooks,
    "memory_forget": tool_memory_forget,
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
        tools_out = list(TOOLS_SPEC) + (list(MEMORY_TOOLS_SPEC) if _memory_tools_enabled() else [])
        return {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": tools_out}}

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
