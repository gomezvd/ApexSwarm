#!/usr/bin/env python3
"""Shared Forge utilities for Ultrafast and General Game/Code Forges.

Zero external dependencies beyond the Python standard library.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any


DEFAULT_ENDPOINT = "http://127.0.0.1:18888/v1/chat/completions"

_SPANISH_NON_ASCII_RE = re.compile(r"[áéíóúüñ¿¡]", re.IGNORECASE)
_WORD_RE = re.compile(r"[a-zA-ZáéíóúüñÁÉÍÓÚÜÑ]+")

_SPANISH_MARKERS = {
    "el", "la", "los", "las", "un", "una", "unos", "unas",
    "con", "para", "por", "que", "del", "al", "como", "sin", "sobre", "entre",
    "crear", "crea", "hacer", "haz", "construir", "construye", "desarrollar",
    "desarrolla", "implementar", "implementa", "generar", "genera",
    "juego", "tablero", "nave", "enemigos", "puntaje", "puntuacion",
    "pantalla", "teclado", "raton", "sonido", "efectos", "niveles",
    "aplicacion", "sistema", "libreria", "modulo", "pruebas", "prueba",
    "espanol", "español", "idioma", "interfaz", "usuario", "usando",
    "debe", "tener", "incluir", "incluye", "ademas", "pero", "donde",
    "informe", "documento", "graficos", "gráficos", "tabla", "tablas",
    "interactivo", "interactiva", "secciones", "datos", "resumen",
    "diseno", "diseño", "pagina", "página", "comparativa",
}

_ENGLISH_MARKERS = {
    "the", "and", "with", "for", "from", "that", "this", "into", "using",
    "without", "must", "have", "include", "including", "build", "create",
    "make", "implement", "develop", "generate", "game", "board", "player",
    "score", "screen", "keyboard", "mouse", "sound", "levels", "system",
    "library", "module", "tests", "test", "unit", "suite", "english",
    "language", "interface", "user", "where", "when", "should",
}


def _is_executable_file(candidate: str | Path | None) -> bool:
    if not candidate:
        return False
    p = Path(candidate).expanduser()
    return p.is_file() and os.access(p, os.X_OK)


def _version_sort_key(path: Path) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", str(path))]
    return tuple(nums) if nums else (0,)


def resolve_node_bin() -> str | None:
    """Resolve a working Node.js binary even under minimal GUI app PATHs."""
    env_node = os.environ.get("NODE_BIN")
    if _is_executable_file(env_node):
        return str(Path(env_node).expanduser())  # type: ignore[arg-type]

    which_node = shutil.which("node")
    if _is_executable_file(which_node):
        return which_node

    home = Path.home()
    static_candidates = [
        Path("/opt/homebrew/bin/node"),
        Path("/usr/local/bin/node"),
        home / ".local" / "node" / "bin" / "node",
        home / ".volta" / "bin" / "node",
        home / ".asdf" / "shims" / "node",
        Path("/opt/local/bin/node"),
    ]

    nvm_candidates = sorted(
        home.glob(".nvm/versions/node/*/bin/node"),
        key=_version_sort_key,
        reverse=True,
    )
    fnm_candidates = sorted(
        home.glob(".fnm/node-versions/*/installation/bin/node"),
        key=_version_sort_key,
        reverse=True,
    )

    ordered = [
        static_candidates[0],
        static_candidates[1],
        static_candidates[2],
        *nvm_candidates,
        static_candidates[3],
        *fnm_candidates,
        static_candidates[4],
        static_candidates[5],
    ]
    for cand in ordered:
        if _is_executable_file(cand):
            return str(cand)
    return None


def resolve_venv_tool(name: str, repo_root: Path | None = None) -> str | None:
    """Resolve a tool from .venv/bin/<name> first, falling back to PATH."""
    candidates: list[Path] = []
    if repo_root is not None:
        candidates.append(Path(repo_root) / ".venv" / "bin" / name)
    candidates.append(Path(__file__).resolve().parent.parent / ".venv" / "bin" / name)
    candidates.append(Path.cwd() / ".venv" / "bin" / name)
    # Preserve venv bin path without resolving python symlink to base interpreter.
    candidates.append(Path(sys.executable).parent / name)

    for cand in candidates:
        if _is_executable_file(cand):
            return str(cand)

    which_tool = shutil.which(name)
    if _is_executable_file(which_tool):
        return which_tool
    return None


def normalize_chat_url(url: str) -> str:
    """Normalize base URL or full chat completions URL to .../v1/chat/completions."""
    clean = (url or "").strip().rstrip("/")
    if not clean:
        return DEFAULT_ENDPOINT
    if clean.endswith("/v1/chat/completions"):
        return clean
    if clean.endswith("/v1"):
        return f"{clean}/chat/completions"
    return f"{clean}/v1/chat/completions"


def strip_thinking_tags(text: str) -> str:
    """Strip any stray <think>...</think> blocks if a backend emits them."""
    return re.sub(r"<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()


def stitch_continuation(prefix: str, continuation: str) -> str:
    """Cleanly stitch a truncated LLM response with its continuation, removing overlap."""
    if not prefix:
        return continuation
    if not continuation:
        return prefix

    cont = continuation

    # Strip accidental repeated opening markdown fence on continuation.
    fence_open = re.match(r"^```[a-zA-Z0-9_-]*[ \t]*\r?\n", cont)
    if fence_open:
        prefix_fences = len(re.findall(r"^```", prefix, flags=re.MULTILINE))
        prefix_head = prefix.lstrip()[:80].lower()
        looks_like_raw_artifact = (
            prefix_fences % 2 == 1
            or prefix_head.startswith(("<!doctype", "<html"))
            or "=== file:" in prefix[:500].lower()
        )
        if looks_like_raw_artifact:
            cont = cont[fence_open.end():]
            if prefix_fences == 0:
                cont = re.sub(r"\r?\n```\s*$", "", cont)

    if not cont:
        return prefix

    # 1. Exact suffix/prefix overlap (handles mid-line and mid-word repeats).
    max_k = min(len(prefix), len(cont), 400)
    for k in range(max_k, 11, -1):
        overlap = cont[:k]
        if len(overlap.strip()) >= 8 and prefix.endswith(overlap):
            return prefix + cont[k:]

    # 2. Boundary-whitespace-normalized suffix/prefix overlap.
    prefix_r = prefix.rstrip()
    cont_l = cont.lstrip()
    if prefix_r and cont_l:
        max_k_norm = min(len(prefix_r), len(cont_l), 400)
        for k in range(max_k_norm, 14, -1):
            overlap = cont_l[:k]
            if len(overlap.strip()) >= 10 and prefix_r.endswith(overlap):
                return prefix_r + cont_l[k:]

    return prefix + cont


def _compute_native_decode_tok_s(usage: dict[str, Any], completion_tokens: int) -> tuple[float, float, float]:
    """Extract (decode_ms, prefill_ms, native_decode_tok_s) from Kapitsa/OpenAI usage metadata."""
    kapitsa = usage.get("kapitsa") if isinstance(usage.get("kapitsa"), dict) else {}
    decode_ms = float(kapitsa.get("decode_ms") or 0.0)
    prefill_ms = float(kapitsa.get("prefill_ms") or 0.0)
    if decode_ms > 0 and completion_tokens > 1:
        native_tps = round((completion_tokens - 1) * 1000.0 / decode_ms, 2)
        return decode_ms, prefill_ms, native_tps
    return decode_ms, prefill_ms, 0.0


def _single_chat_request(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float,
    max_tokens: int,
    enable_thinking: bool,
    timeout: int,
    stream: bool = False,
    on_progress: Any = None,
) -> dict[str, Any]:
    """Execute one OpenAI-compatible /v1/chat/completions HTTP POST (streaming or non-streaming)."""
    use_stream = bool(stream or on_progress is not None)
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": use_stream,
        "chat_template_kwargs": {"enable_thinking": enable_thinking},
    }
    if os.environ.get("FORGE_ENGINE_FAMILY") == "splash" or ("inkling" in model.lower() and "gguf" in model.lower()):
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        if not enable_thinking:
            payload["thinking_token_budget"] = 0
            payload["reasoning_effort"] = "low"
        else:
            payload["reasoning_effort"] = "high"
    if use_stream:
        payload["stream_options"] = {"include_usage": True}
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if not use_stream:
                raw = resp.read().decode("utf-8", errors="replace")
                elapsed = time.perf_counter() - t0
                parsed = json.loads(raw)
                choices = parsed.get("choices") or []
                if not choices:
                    raise RuntimeError(f"Empty choices from {url}: {raw[:400]}")
                choice = choices[0]
                content = choice.get("message", {}).get("content", "") or ""
                finish_reason = choice.get("finish_reason") or "stop"
                usage = parsed.get("usage") or {}
            else:
                parts: list[str] = []
                finish_reason = "stop"
                usage: dict[str, Any] = {}
                t_first_tok: float | None = None
                last_emit = t0
                chunk_tokens_est = 0
                raw_fallback_lines: list[str] = []
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line:
                        continue
                    if line.startswith("data:"):
                        payload_str = line[5:].strip()
                        if payload_str == "[DONE]":
                            break
                        try:
                            ev = json.loads(payload_str)
                        except json.JSONDecodeError:
                            continue
                        if isinstance(ev.get("usage"), dict) and ev["usage"]:
                            usage = ev["usage"]
                        choices = ev.get("choices") or []
                        if choices:
                            ch = choices[0]
                            delta = ch.get("delta") or {}
                            txt = delta.get("content") or ""
                            if txt:
                                if t_first_tok is None:
                                    t_first_tok = time.perf_counter()
                                parts.append(txt)
                                chunk_tokens_est += max(1, len(txt) // 4)
                            fr = ch.get("finish_reason")
                            if fr:
                                finish_reason = fr
                        if on_progress is not None and t_first_tok is not None:
                            now = time.perf_counter()
                            if (now - last_emit) >= 0.35:
                                last_emit = now
                                dec_s = max(now - t_first_tok, 1e-3)
                                live_tps = round(chunk_tokens_est / dec_s, 1)
                                try:
                                    on_progress({
                                        "tokens_generated": chunk_tokens_est,
                                        "tok_s": live_tps,
                                        "elapsed_s": round(now - t0, 2),
                                    })
                                except Exception:
                                    pass
                    else:
                        raw_fallback_lines.append(line)
                elapsed = time.perf_counter() - t0
                if not parts and raw_fallback_lines:
                    # Fallback if a mock/server returned plain JSON instead of SSE
                    parsed = json.loads("\n".join(raw_fallback_lines))
                    choices = parsed.get("choices") or []
                    if choices:
                        choice = choices[0]
                        parts.append(choice.get("message", {}).get("content", "") or "")
                        finish_reason = choice.get("finish_reason") or "stop"
                    if isinstance(parsed.get("usage"), dict):
                        usage = parsed["usage"]
                content = "".join(parts)
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")[:500]
        raise RuntimeError(f"HTTP {exc.code} from {url}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Connection error to {url}: {exc.reason}") from exc

    if not enable_thinking:
        content = strip_thinking_tags(content)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    completion_tokens = int(usage.get("completion_tokens") or max(1, len(content) // 4))
    decode_ms, prefill_ms, native_tps = _compute_native_decode_tok_s(usage, completion_tokens)
    wall_tok_s = round(completion_tokens / max(elapsed, 1e-6), 2)
    tok_s = native_tps if native_tps > 0 else wall_tok_s
    return {
        "content": content,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "elapsed_sec": round(elapsed, 3),
        "decode_ms": round(decode_ms, 2),
        "prefill_ms": round(prefill_ms, 2),
        "server_tok_s": native_tps if native_tps > 0 else None,
        "wall_tok_s": wall_tok_s,
        "tok_s": tok_s,
    }


def chat_complete_with_autocontinue(
    endpoint: str,
    model: str,
    messages: list[dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 10000,
    max_continuations: int = 2,
    enable_thinking: bool = False,
    timeout: int = 180,
    continuation_prompt: str | None = None,
    stream: bool = False,
    on_progress: Any = None,
) -> dict[str, Any]:
    """Call /v1/chat/completions and auto-continue cleanly when finish_reason == 'length'."""
    url = normalize_chat_url(endpoint)
    conv_messages = [dict(m) for m in messages]
    cont_prompt = continuation_prompt or (
        "Continue from the exact character where you stopped. "
        "Output ONLY the remaining content with no preamble and without repeating earlier lines."
    )

    t_all = time.perf_counter()
    raw_calls: list[dict[str, Any]] = []
    stitched = ""
    continuations = 0
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_decode_ms = 0.0
    total_prefill_ms = 0.0
    last_finish_reason = "stop"

    for attempt in range(max_continuations + 1):
        res = _single_chat_request(
            url,
            model,
            conv_messages,
            temperature=temperature,
            max_tokens=max_tokens,
            enable_thinking=enable_thinking,
            timeout=timeout,
            stream=stream,
            on_progress=on_progress,
        )
        chunk = res["content"]
        last_finish_reason = res["finish_reason"]
        total_prompt_tokens += res["prompt_tokens"]
        total_completion_tokens += res["completion_tokens"]
        total_decode_ms += float(res.get("decode_ms") or 0.0)
        total_prefill_ms += float(res.get("prefill_ms") or 0.0)
        raw_calls.append(
            {
                "call_index": attempt,
                "finish_reason": last_finish_reason,
                "prompt_tokens": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "elapsed_sec": res["elapsed_sec"],
                "decode_ms": res.get("decode_ms", 0.0),
                "prefill_ms": res.get("prefill_ms", 0.0),
                "server_tok_s": res.get("server_tok_s"),
                "wall_tok_s": res.get("wall_tok_s", res["tok_s"]),
                "tok_s": res["tok_s"],
            }
        )

        if attempt == 0:
            stitched = chunk
        else:
            continuations += 1
            stitched = stitch_continuation(stitched, chunk)

        if last_finish_reason != "length" or attempt >= max_continuations or not chunk:
            break

        conv_messages.append({"role": "assistant", "content": chunk})
        conv_messages.append({"role": "user", "content": cont_prompt})

    total_sec = round(time.perf_counter() - t_all, 3)
    wall_tok_s = round(total_completion_tokens / max(total_sec, 1e-6), 2)
    server_tok_s = (
        round(max(1, total_completion_tokens - len(raw_calls)) * 1000.0 / total_decode_ms, 2)
        if total_decode_ms > 0 and total_completion_tokens > 1
        else None
    )
    tok_s = server_tok_s if server_tok_s else wall_tok_s
    return {
        "content": stitched,
        "finish_reason": last_finish_reason,
        "continuations": continuations,
        "prompt_tokens": total_prompt_tokens,
        "completion_tokens": total_completion_tokens,
        "total_sec": total_sec,
        "decode_ms": round(total_decode_ms, 2),
        "prefill_ms": round(total_prefill_ms, 2),
        "server_tok_s": server_tok_s,
        "wall_tok_s": wall_tok_s,
        "tok_s": tok_s,
        "raw_calls": raw_calls,
    }


def is_likely_english(text: str) -> bool:
    """Heuristically detect whether a prompt is already in English."""
    clean = (text or "").strip()
    if not clean:
        return True
    if _SPANISH_NON_ASCII_RE.search(clean):
        return False

    words = [w.lower() for w in _WORD_RE.findall(clean)]
    if not words:
        return True
    if any(any(ord(ch) > 127 for ch in w) for w in words):
        return False

    es_hits = sum(1 for w in words if w in _SPANISH_MARKERS)
    en_hits = sum(1 for w in words if w in _ENGLISH_MARKERS)
    if es_hits >= 2 and es_hits >= en_hits:
        return False
    if es_hits >= 1 and en_hits == 0:
        return False
    return True


def translate_prompt_to_en(
    endpoint: str,
    model: str,
    objective: str,
    domain: str = "game",
    *,
    force: bool = False,
    temperature: float = 0.0,
    max_tokens: int = 512,
    enable_thinking: bool = False,
    timeout: int = 60,
) -> dict[str, Any]:
    """Translate/normalize non-English prompts to crisp English specs while preserving UI language."""
    if not force and is_likely_english(objective):
        return {
            "translated_prompt": objective,
            "was_translated": False,
            "skipped": True,
            "detected_language": "en",
            "translate_sec": 0.0,
            "translate_tok_s": 0.0,
        }

    if domain == "code":
        system = (
            "You translate and normalize software engineering prompts into a crisp English "
            "engineering specification followed by a short Acceptance Test Checklist (3-5 bullet points). "
            "If the user explicitly requests a UI/CLI/output language (e.g. Spanish, French), "
            "preserve that requirement explicitly as 'UI Language: <language>'. "
            "Output ONLY the normalized English specification, no preamble."
        )
    elif domain == "game":
        system = (
            "You translate and normalize game build prompts into a concise English technical specification "
            "(strictly <= 150 words, 6-10 compact lines) for an HTML5 Canvas 2D game generator. "
            "If the user explicitly requests a UI/HUD language (e.g. Spanish, French), "
            "preserve that requirement explicitly as 'UI Language: <language>'. "
            "Output ONLY the concise English specification, no preamble."
        )
    elif domain == "html":
        system = (
            "You translate and normalize web/HTML5 document prompts into a crisp, concise English "
            "plain-text specification (bullet points) covering layout, visual hierarchy, interactivity, "
            "charts/SVG diagrams, and components. NEVER output HTML, CSS, JavaScript, <!DOCTYPE>, or code. "
            "CRITICAL: Explicitly preserve the user's visible document/UI language. If the input prompt "
            "is written in a non-English language (e.g. Spanish, French) or specifies a target UI language, "
            "explicitly append 'Keep all visible page copy, headings, labels, and UI text in <language>.' "
            "(for example: 'Keep all visible page copy, headings, labels, and UI text in Spanish.'). "
            "Output ONLY the normalized plain-text English specification, no preamble and no code."
        )
    else:
        system = (
            "You translate and normalize technical prompts into crisp, concise English "
            "specifications, preserving any explicit UI or output language requirements. "
            "Output ONLY the normalized English specification, no preamble."
        )

    res = chat_complete_with_autocontinue(
        endpoint,
        model,
        [
            {"role": "system", "content": system},
            {"role": "user", "content": objective},
        ],
        temperature=temperature,
        max_tokens=max_tokens,
        max_continuations=0,
        enable_thinking=enable_thinking,
        timeout=timeout,
    )
    translated = res["content"].strip() or objective
    head_l = translated.lstrip().lower()
    if head_l.startswith(("<!doctype", "<html", "```html")):
        return {
            "translated_prompt": objective,
            "was_translated": False,
            "skipped": False,
            "detected_language": "non-en",
            "translate_sec": res["total_sec"],
            "translate_tok_s": res["tok_s"],
        }
    return {
        "translated_prompt": translated,
        "was_translated": True,
        "skipped": False,
        "detected_language": "non-en",
        "translate_sec": res["total_sec"],
        "translate_tok_s": res["tok_s"],
    }


def _norm_ws_line(line: str) -> str:
    return re.sub(r"\s+", " ", line.strip())


def _leading_indent(line: str) -> str:
    m = re.match(r"^[ \t]*", line)
    return m.group(0) if m else ""


def _adjust_replace_indent(
    replace_lines: list[str],
    search_lines: list[str],
    matched_lines: list[str],
) -> list[str]:
    """Preserve base indentation shift when a whitespace-normalized block matches."""
    src_first = next((ln for ln in search_lines if ln.strip()), "")
    dst_first = next((ln for ln in matched_lines if ln.strip()), "")
    src_indent = _leading_indent(src_first)
    dst_indent = _leading_indent(dst_first)
    if src_indent == dst_indent:
        return replace_lines

    out: list[str] = []
    for ln in replace_lines:
        if not ln.strip():
            out.append("")
        elif src_indent and ln.startswith(src_indent):
            out.append(dst_indent + ln[len(src_indent):])
        elif not src_indent:
            out.append(dst_indent + ln)
        else:
            out.append(ln)
    return out


def apply_search_replace_blocks(
    original: str,
    patch_text: str,
) -> tuple[str, int, list[str]]:
    """Apply <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks with whitespace-normalized fallback."""
    pattern = re.compile(
        r"<<<<<<<\s*SEARCH[ \t]*\r?\n(.*?)\r?\n=======[ \t]*\r?\n(.*?)>>>>>>>\s*REPLACE",
        flags=re.DOTALL,
    )
    blocks = pattern.findall(patch_text)
    if not blocks:
        return original, 0, ["No SEARCH/REPLACE blocks found"]

    updated = original
    applied = 0
    failed: list[str] = []

    for raw_search, raw_replace in blocks:
        replace_block = raw_replace
        if replace_block.endswith("\r\n"):
            replace_block = replace_block[:-2]
        elif replace_block.endswith("\n"):
            replace_block = replace_block[:-1]

        if raw_search in updated:
            updated = updated.replace(raw_search, replace_block, 1)
            applied += 1
            continue

        norm_updated = updated.replace("\r\n", "\n")
        norm_search = raw_search.replace("\r\n", "\n")
        norm_replace = replace_block.replace("\r\n", "\n")
        if norm_search in norm_updated:
            updated = norm_updated.replace(norm_search, norm_replace, 1)
            applied += 1
            continue

        # Whitespace-normalized line-sequence fallback.
        orig_lines = norm_updated.split("\n")
        search_lines = norm_search.split("\n")
        search_norm = [_norm_ws_line(ln) for ln in search_lines]
        replace_lines = norm_replace.split("\n")

        match_idx = -1
        win = len(search_norm)
        if win > 0 and win <= len(orig_lines):
            for idx in range(len(orig_lines) - win + 1):
                candidate = [_norm_ws_line(ln) for ln in orig_lines[idx:idx + win]]
                if candidate == search_norm:
                    match_idx = idx
                    break

        if match_idx >= 0:
            adjusted = _adjust_replace_indent(
                replace_lines,
                search_lines,
                orig_lines[match_idx:match_idx + win],
            )
            new_lines = orig_lines[:match_idx] + adjusted + orig_lines[match_idx + win:]
            updated = "\n".join(new_lines)
            applied += 1
        else:
            failed.append(raw_search[:120])

    return updated, applied, failed


def run_node_syntax_check(js_code: str) -> tuple[bool, str]:
    """Run `node --check` on JavaScript source using resolve_node_bin()."""
    if not (js_code or "").strip():
        return False, "No inline <script> content found"

    node_bin = resolve_node_bin()
    if not node_bin:
        return True, "skipped: node binary not found"

    with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False, encoding="utf-8") as tf:
        tf.write(js_code)
        tmp_js = Path(tf.name)
    try:
        proc = subprocess.run(
            [node_bin, "--check", str(tmp_js)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if proc.returncode != 0:
            return False, (proc.stderr or proc.stdout).strip()[:1200]
        return True, ""
    except subprocess.TimeoutExpired:
        return False, "node --check timed out (10s)"
    finally:
        tmp_js.unlink(missing_ok=True)


def _iter_project_files(target_dir: Path, suffixes: tuple[str, ...]) -> list[Path]:
    ignore_dirs = {".venv", "venv", ".git", "__pycache__", "node_modules", ".pytest_cache"}
    matched: list[Path] = []
    for root, dirs, files in os.walk(target_dir):
        dirs[:] = sorted(d for d in dirs if d not in ignore_dirs)
        for fname in sorted(files):
            if fname.endswith(suffixes):
                matched.append(Path(root) / fname)
    return matched


def run_ruff_ef(target_dir: Path) -> tuple[bool, list[str], bool]:
    """Run `.venv/bin/ruff check --select E,F --ignore E501` on Python files in target_dir."""
    ruff_bin = resolve_venv_tool("ruff")
    if not ruff_bin:
        return False, [], True

    base = Path(target_dir).resolve()
    py_files = _iter_project_files(base, (".py",))
    if not py_files:
        return True, [], True

    proc = subprocess.run(
        [
            ruff_bin,
            "check",
            "--select",
            "E,F",
            "--ignore",
            "E501",
            "--output-format",
            "json",
            *[str(p) for p in py_files],
        ],
        capture_output=True,
        text=True,
        timeout=20,
    )

    ef_errors: list[str] = []
    raw_out = proc.stdout.strip()
    if raw_out:
        try:
            items = json.loads(raw_out)
            for item in items:
                filename = item.get("filename") or ""
                try:
                    rel = str(Path(filename).resolve().relative_to(base))
                except Exception:
                    rel = filename
                loc = item.get("location") or {}
                row = loc.get("row", 0)
                col = loc.get("column", 0)
                code = str(item.get("code") or "")
                msg = str(item.get("message") or "")
                ef_errors.append(f"{rel}:{row}:{col} {code} {msg}".strip())
        except json.JSONDecodeError:
            for line in raw_out.splitlines():
                if line.strip():
                    ef_errors.append(line.strip())

    if proc.returncode != 0 and not ef_errors:
        err_text = (proc.stderr or proc.stdout).strip()
        if err_text:
            ef_errors.append(err_text[:500])

    return True, ef_errors, len(ef_errors) == 0


def _is_python_test_file(path: Path) -> bool:
    name = path.name
    return name.endswith(".py") and (
        name.startswith("test_") or name.endswith("_test.py") or "test_" in name
    )


def _is_js_test_file(path: Path) -> bool:
    return path.name.endswith((".test.mjs", ".test.js", ".spec.js", ".spec.mjs"))


def run_project_tests(project_dir: Path, timeout: int = 20) -> dict[str, Any]:
    """Run pytest (fallback unittest) for Python and/or `node --test` for JS/MJS."""
    base = Path(project_dir).resolve()
    py_files = _iter_project_files(base, (".py",))
    js_files = _iter_project_files(base, (".mjs", ".js"))
    py_tests = [p for p in py_files if _is_python_test_file(p)]
    js_tests = [p for p in js_files if _is_js_test_file(p)]

    if not py_tests and not js_tests:
        return {
            "ran": False,
            "runner": "none",
            "passed": 0,
            "failed": 0,
            "errors": 0,
            "returncode": 0,
            "output": "No automated test files detected",
        }

    env = dict(os.environ)
    env["PYTHONPATH"] = str(base) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")

    runners: list[str] = []
    total_passed = 0
    total_failed = 0
    total_errors = 0
    last_rc = 0
    outputs: list[str] = []
    ran_any = False

    if py_tests:
        pytest_bin = resolve_venv_tool("pytest")
        py_bin = resolve_venv_tool("python") or sys.executable
        runner = "pytest" if pytest_bin else "unittest"
        runners.append(runner)
        cmd = [pytest_bin, "-q"] if pytest_bin else [py_bin, "-m", "unittest", "discover", "-v"]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(base),
                env=env,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            ran_any = True
            last_rc = proc.returncode
            out = (proc.stdout + "\n" + proc.stderr).strip()
            outputs.append(out)

            if pytest_bin:
                m_pass = re.search(r"(\d+)\s+passed", out)
                m_fail = re.search(r"(\d+)\s+failed", out)
                m_err = re.search(r"(\d+)\s+error", out)
                passed = int(m_pass.group(1)) if m_pass else 0
                failed = int(m_fail.group(1)) if m_fail else 0
                errors = int(m_err.group(1)) if m_err else 0
            else:
                m_ran = re.search(r"Ran\s+(\d+)\s+test", out)
                m_fail = re.search(r"failures=(\d+)", out)
                m_err = re.search(r"errors=(\d+)", out)
                ran_cnt = int(m_ran.group(1)) if m_ran else 0
                failed = int(m_fail.group(1)) if m_fail else 0
                errors = int(m_err.group(1)) if m_err else 0
                passed = max(0, ran_cnt - failed - errors) if proc.returncode == 0 or ran_cnt else 0

            if proc.returncode != 0 and failed == 0 and errors == 0:
                errors = 1
            total_passed += passed
            total_failed += failed
            total_errors += errors
        except subprocess.TimeoutExpired:
            ran_any = True
            last_rc = 124
            total_errors += 1
            outputs.append(f"{runner} timed out ({timeout}s)")

    if js_tests:
        node_bin = resolve_node_bin()
        runners.append("node --test")
        if not node_bin:
            outputs.append("node binary not found; skipped JS tests")
        else:
            rel_js = [str(p.relative_to(base)) for p in js_tests]
            try:
                proc = subprocess.run(
                    [node_bin, "--test", *rel_js],
                    cwd=str(base),
                    capture_output=True,
                    text=True,
                    timeout=timeout,
                )
                ran_any = True
                if proc.returncode != 0:
                    last_rc = proc.returncode
                out = (proc.stdout + "\n" + proc.stderr).strip()
                outputs.append(out)
                m_pass = re.search(r"(?:^|\s)pass\s+(\d+)", out, flags=re.MULTILINE)
                m_fail = re.search(r"(?:^|\s)fail\s+(\d+)", out, flags=re.MULTILINE)
                passed = int(m_pass.group(1)) if m_pass else (len(js_tests) if proc.returncode == 0 else 0)
                failed = int(m_fail.group(1)) if m_fail else (0 if proc.returncode == 0 else 1)
                total_passed += passed
                total_failed += failed
            except subprocess.TimeoutExpired:
                ran_any = True
                last_rc = 124
                total_errors += 1
                outputs.append(f"node --test timed out ({timeout}s)")

    combined_output = "\n---\n".join(o for o in outputs if o)
    return {
        "ran": ran_any,
        "runner": "+".join(runners) if runners else "none",
        "passed": total_passed,
        "failed": total_failed,
        "errors": total_errors,
        "returncode": last_rc,
        "output": combined_output[-3000:],
    }
