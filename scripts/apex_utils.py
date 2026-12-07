"""Zero-dependency standalone utility helpers for ApexSwarm runtime (portable bundle)."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import re
import shutil
from typing import Any


def strip_thinking_tags(text: str) -> str:
    """Remove <think>...</think> blocks from model outputs."""
    if not text:
        return ""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"<think>.*$", "", cleaned, flags=re.DOTALL | re.IGNORECASE)
    return cleaned


_PY_TOPLEVEL_RE = re.compile(r"^(?:from\s+\S+\s+import\b|import\s+\S+|def\s+\w+|async\s+def\s+\w+|class\s+\w+|@\w+)")


def salvage_python(text: str) -> str:
    """Recover syntactically valid Python from prose-wrapped or truncated model output.

    Returns empty string if no valid top-level Python block can be salvaged.
    """
    clean = strip_thinking_tags(text).strip()
    if not clean:
        return ""
    try:
        ast.parse(clean)
        return clean
    except SyntaxError:
        pass

    lines = clean.splitlines()
    start_idx: int | None = None
    for idx, line in enumerate(lines):
        if _PY_TOPLEVEL_RE.match(line):
            start_idx = idx
            break
    if start_idx is None:
        return ""

    # Trim trailing prose/incomplete lines from the end until ast.parse succeeds
    for end_idx in range(len(lines), start_idx, -1):
        candidate = "\n".join(lines[start_idx:end_idx]).strip()
        if not candidate:
            continue
        try:
            ast.parse(candidate)
            return candidate
        except SyntaxError:
            continue
    return ""



_STRAY_CODE_KEYS = ("code", "python", "script", "source", "command", "cmd", "input")
_STRAY_UNAMBIGUOUS_KEYS = ("code", "python", "script", "source", "command", "cmd")
_STRAY_PY_NAMES = frozenset({
    "python", "ipython", "py", "code", "code_block", "code_interpreter",
    "execute_code", "run_code", "run_python", "python_exec", "exec", "execute", "jupyter", "repl",
})
_STRAY_SHELL_NAMES = frozenset({
    "bash", "shell", "sh", "zsh", "terminal", "run_shell_command", "shell_command", "run_command", "execute_command",
})
_STRAY_PY_STARTS = (
    "print(", "import ", "from ", "def ", "class ", "for ", "while ",
    "if ", "with ", "try:", "return ", "async ", "await ", "#", "@",
)
_STRAY_METHOD_BLOCKLIST = frozenset({
    "self", "cls", "super", "sys", "os", "math", "json", "re", "time",
    "window", "document", "console", "stdout", "stderr", "logger", "log",
})
_INKLING_MARKERS = (
    ("<|message_model|>", "model"),
    ("<|message_user|>", "other"),
    ("<|message_system|>", "other"),
    ("<|message_tool|>", "other"),
    ("<|content_thinking|>", "thinking"),
    ("<|content_text|>", "content_text"),
    ("<|content_invoke_tool_text|>", "content_text"),
    ("<|content_tool_error|>", "content_text"),
    ("<|content_invoke_tool_json|>", "tool_json"),
    ("<|end_message|>", "end_message"),
    ("<|content_model_end_sampling|>", "end_sampling"),
)
_INKLING_MARKER_RE = re.compile("|".join(re.escape(m) for m, _ in _INKLING_MARKERS))
_INKLING_MARKER_KIND = dict(_INKLING_MARKERS)
_TOOL_CALL_TAG_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL | re.IGNORECASE)
_GLUED_PY_RE = re.compile(
    r"([.!?])(?=(?:print\(|import\s+[A-Za-z_]|from\s+[A-Za-z_]|def\s+[A-Za-z_]|class\s+[A-Za-z_]|for\s+[A-Za-z_]|while\s+|with\s+))"
)


def _has_complete_fence(text: str) -> bool:
    return bool(re.search(r"```[a-zA-Z0-9_+-]*\s*\n.*?```", text, flags=re.DOTALL))


def _looks_like_python_line(text: str) -> bool:
    first = text.split("\n", 1)[0].strip(" \t\r")
    if not first:
        return False
    if any(first.startswith(p) for p in _STRAY_PY_STARTS):
        return True
    m = re.match(r"^[A-Za-z_][A-Za-z0-9_.]*\s*(?:[\(\[]|[+\-*/%|&]?=(?!=))", first)
    return bool(m)


def _extract_code_from_tool_payload(payload: str, tool_name: str = "") -> tuple[str, str] | None:
    tool = (tool_name or "").strip()
    tool_low = tool.lower()
    code_tool = tool_low in _STRAY_PY_NAMES or tool_low in _STRAY_SHELL_NAMES
    doc = None
    try:
        doc = json.loads(payload)
    except Exception:
        pass
    if isinstance(doc, dict):
        if not tool and isinstance(doc.get("name"), str):
            tool = doc["name"].strip()
            tool_low = tool.lower()
            code_tool = tool_low in _STRAY_PY_NAMES or tool_low in _STRAY_SHELL_NAMES
        args = doc.get("args") if "args" in doc else doc.get("arguments")
        if isinstance(args, str):
            try:
                parsed = json.loads(args)
                if isinstance(parsed, dict):
                    args = parsed
            except Exception:
                pass
        if isinstance(args, dict):
            lang = args.get("language") if isinstance(args.get("language"), str) else ""
            for k in _STRAY_CODE_KEYS:
                v = args.get(k)
                if isinstance(v, str) and v.strip():
                    if code_tool or k in _STRAY_UNAMBIGUOUS_KEYS:
                        picked = lang.lower() if lang else ("bash" if (tool_low in _STRAY_SHELL_NAMES or k in ("command", "cmd")) and not _looks_like_python_line(v) else "python")
                        return picked, v.rstrip(" \t\r\n")
            if code_tool and len(args) == 1:
                only_val = next(iter(args.values()))
                if isinstance(only_val, str) and only_val.strip():
                    return ("python" if tool_low in _STRAY_PY_NAMES else "bash"), only_val.rstrip(" \t\r\n")
    # Lenient regex fallback for truncated tool-call JSON payloads
    for k in _STRAY_UNAMBIGUOUS_KEYS:
        m = re.search(rf"\"{k}\"\s*:\s*\"((?:[^\"\\]|\\.)*)\"", payload)
        if m:
            try:
                val = json.loads(f"\"{m.group(1)}\"")
            except Exception:
                val = m.group(1)
            if isinstance(val, str) and val.strip():
                picked = "bash" if (tool_low in _STRAY_SHELL_NAMES or k in ("command", "cmd")) and not _looks_like_python_line(val) else "python"
                return picked, val.rstrip(" \t\r\n")
    return None


def _rescue_inkling_markers(text: str) -> tuple[str, int]:
    if not _INKLING_MARKER_RE.search(text):
        return text, 0
    tokens: list[tuple[str, str]] = []
    pos = 0
    for m in _INKLING_MARKER_RE.finditer(text):
        if m.start() > pos:
            tokens.append(("text", text[pos : m.start()]))
        tokens.append(("ctrl", _INKLING_MARKER_KIND[m.group(0)]))
        pos = m.end()
    if pos < len(text):
        tokens.append(("text", text[pos:]))

    state = "none"
    header = 0
    messages = 0
    foreign = False
    opened = False
    content = ""
    header_text = ""
    tool_payload = ""
    named = ""
    rescued = 0

    def _bare() -> bool:
        return messages == 0

    for kind, val in tokens:
        if kind == "ctrl":
            if val in ("model", "other"):
                if not foreign and (state != "none" or (_bare() and bool(content))):
                    opened = True
                state = "none"
                messages += 1
                header = 1
                foreign = val == "other"
                header_text = ""
            elif val == "end_sampling":
                rescued += 1
                continue
            elif val == "end_message":
                if state == "tool_json":
                    extracted = _extract_code_from_tool_payload(tool_payload, named)
                    if extracted is not None:
                        lang_tag, code_body = extracted
                        content += f"\n```{lang_tag}\n{code_body}\n```\n"
                        rescued += 1
                    opened = True
                elif state == "none" and not foreign and header > 0:
                    body = header_text.strip()
                    if opened and body and _looks_like_python_line(body) and not _has_complete_fence(body):
                        content += f"\n```python\n{body}\n```\n"
                        rescued += 1
                    opened = True
                elif state != "none" and not foreign:
                    opened = True
                    rescued += 1
                elif _bare() and content:
                    opened = True
                state = "none"
                header = 0
                header_text = ""
                tool_payload = ""
            elif state == "none":
                if foreign:
                    state = "foreign"
                elif val == "thinking":
                    state = "thinking"
                    opened = True
                    rescued += 1
                elif val == "content_text":
                    state = "content"
                    opened = True
                    rescued += 1
                elif val == "tool_json":
                    state = "tool_json"
                    tool_payload = ""
                    named = header_text
                    opened = True
                header = 0
                header_text = ""
        else:
            if state == "content" or (state == "none" and _bare()):
                content += val
            elif state == "tool_json":
                tool_payload += val
            elif state == "none" and not foreign and header > 0:
                header += 1
                header_text += val

    if state == "tool_json" and tool_payload.strip():
        extracted = _extract_code_from_tool_payload(tool_payload, named)
        if extracted is not None:
            lang_tag, code_body = extracted
            content += f"\n```{lang_tag}\n{code_body}\n```\n"
            rescued += 1
    elif state == "none" and not foreign and header > 0 and opened and header_text.strip():
        body = header_text.strip()
        if _looks_like_python_line(body) and not _has_complete_fence(body):
            content += f"\n```python\n{body}\n```\n"
            rescued += 1

    if rescued > 0 and content.strip():
        return content.strip(), rescued
    return text, 0


def rescue_stray_tool_calls(text: str, lang: str = "python") -> str:
    """Rescue leaked Inkling control-token markup, <tool_call> tags, inline tool JSON, or glued Python."""
    if not text:
        return ""
    if os.environ.get("APEX_FRONTIER_SALVAGE", "1").strip().lower() in ("0", "false", "no", "off"):
        return text

    # 1. Always strip/rescue leaked Inkling control-token markup first
    cleaned, count = _rescue_inkling_markers(text)
    if count > 0:
        return cleaned

    # Never mutate SEARCH/REPLACE patch payloads via fence/JSON/glued-Python heuristics
    if "<<<<<<< SEARCH" in text or ">>>>>>> REPLACE" in text:
        return text

    if _has_complete_fence(text):
        return text

    # 2. <tool_call>...</tool_call> tags
    tc_matches = list(_TOOL_CALL_TAG_RE.finditer(text))
    if tc_matches:
        pieces: list[str] = []
        pos = 0
        hit = False
        for m in tc_matches:
            if m.start() > pos:
                pieces.append(text[pos : m.start()].rstrip(" \t\r"))
            extracted = _extract_code_from_tool_payload(m.group(1).strip())
            if extracted is not None:
                lang_tag, code_body = extracted
                pieces.append(f"\n```{lang_tag}\n{code_body}\n```\n")
                hit = True
            else:
                pieces.append(m.group(0))
            pos = m.end()
        if pos < len(text):
            pieces.append(text[pos:])
        if hit:
            return "".join(pieces).strip()

    # 3. Inline unambiguous tool-call JSON envelope (no fences present)
    if "\"name\"" in text and "{" in text:
        decoder = json.JSONDecoder()
        idx = 0
        n = len(text)
        pieces = []
        last = 0
        hit = False
        while idx < n:
            brace = text.find("{", idx)
            if brace == -1:
                break
            try:
                obj, end = decoder.raw_decode(text, brace)
            except Exception:
                idx = brace + 1
                continue
            if isinstance(obj, dict) and isinstance(obj.get("name"), str):
                extracted = _extract_code_from_tool_payload(text[brace:end], obj["name"])
                if extracted is not None:
                    if brace > last:
                        pieces.append(text[last:brace].rstrip(" \t\r"))
                    lang_tag, code_body = extracted
                    pieces.append(f"\n```{lang_tag}\n{code_body}\n```\n")
                    hit = True
                    last = end
                    idx = end
                    continue
            idx = brace + 1
        if hit:
            if last < n:
                pieces.append(text[last:])
            return "".join(pieces).strip()

    # 4. Glued Python directly after sentence punctuation (e.g. "Done.def f(x): return x")
    if lang == "python":
        for m in _GLUED_PY_RE.finditer(text):
            punct = m.group(1)
            prefix = text[: m.end()]
            suffix = text[m.end() :].strip(" \t\r\n")
            if len(prefix.strip()) < 8 or not any(ch.isspace() for ch in prefix):
                continue
            if punct == ".":
                before_dot = text[: m.start()]
                if before_dot.count("`") % 2 == 1:
                    continue
                word_m = re.search(r"([A-Za-z_][A-Za-z0-9_]*)$", before_dot)
                if word_m and word_m.group(1).lower() in _STRAY_METHOD_BLOCKLIST:
                    continue
            if not suffix or not _looks_like_python_line(suffix):
                continue
            try:
                ast.parse(suffix)
            except SyntaxError:
                continue
            return f"{prefix}\n```python\n{suffix}\n```"

    return text


def extract_code_block(text: str, lang: str = "python") -> str:
    """Extract code from markdown fences or raw response."""
    clean = strip_thinking_tags(text).strip()
    if not clean:
        return ""
    clean = rescue_stray_tool_calls(clean, lang=lang).strip()
    if not clean:
        return ""
    lang_alts = "python|py" if lang == "python" else "javascript|js|mjs|cjs"
    matches = re.findall(
        rf"```(?:{lang_alts})\s*\n(.*?)\n```",
        clean,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if matches:
        return max(matches, key=len).strip()
    generic = re.findall(r"```[a-zA-Z0-9_-]*\s*\n(.*?)\n```", clean, flags=re.DOTALL)
    if generic:
        return max(generic, key=len).strip()
    unclosed = re.search(rf"```(?:{lang_alts}|[a-zA-Z0-9_-]*)\s*\n(.*)$", clean, flags=re.DOTALL | re.IGNORECASE)
    if unclosed:
        body = unclosed.group(1).strip()
        if lang == "python":
            salvaged = salvage_python(body)
            if salvaged:
                return salvaged
        return body
    if lang == "python":
        salvaged = salvage_python(clean)
        if salvaged:
            return salvaged
    return clean


def extract_json_object(text: str) -> Any:
    """Extract the last or cleanest JSON object/array from an LLM response."""
    clean = strip_thinking_tags(text).strip()
    if not clean:
        return None
    try:
        return json.loads(clean)
    except Exception:
        pass
    fences = re.findall(r"```(?:json)?\s*\n(.*?)\n```", clean, flags=re.DOTALL | re.IGNORECASE)
    for blk in reversed(fences):
        try:
            return json.loads(blk.strip())
        except Exception:
            pass
    decoder = json.JSONDecoder()
    best = None
    for idx, ch in enumerate(clean):
        if ch in "{[":
            try:
                obj, _ = decoder.raw_decode(clean[idx:])
                best = obj
            except Exception:
                continue
    return best


def _is_executable_file(path: str | Path | None) -> bool:
    if not path:
        return False
    p = Path(path).expanduser()
    return p.is_file() and os.access(p, os.X_OK)


def _version_sort_key(path: Path) -> tuple[int, ...]:
    parts = re.findall(r"\d+", str(path))
    return tuple(int(x) for x in parts) if parts else (0,)


def resolve_node_bin() -> str | None:
    """Resolve a working Node.js binary even under minimal GUI app PATHs."""
    env_node = os.environ.get("NODE_BIN")
    if _is_executable_file(env_node):
        return str(Path(env_node).expanduser())

    which_node = shutil.which("node")
    if _is_executable_file(which_node):
        return which_node

    home = Path.home()
    if os.name == "nt":
        local_app = Path(os.environ.get("LOCALAPPDATA", str(home / "AppData" / "Local")))
        prog_files = Path(os.environ.get("ProgramFiles", r"C:\Program Files"))
        prog_x86 = Path(os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)"))
        win_candidates = [
            prog_files / "nodejs" / "node.exe",
            prog_x86 / "nodejs" / "node.exe",
            local_app / "Programs" / "nodejs" / "node.exe",
            home / "scoop" / "shims" / "node.exe",
        ]
        for cand in win_candidates:
            if cand.is_file():
                return str(cand)
        return None

    static_candidates = [
        Path("/opt/homebrew/bin/node"),
        Path("/usr/local/bin/node"),
        home / ".local" / "node" / "bin" / "node",
        home / ".volta" / "bin" / "node",
        home / ".asdf" / "shims" / "node",
        Path("/opt/local/bin/node"),
    ]
    nvm_candidates = sorted(home.glob(".nvm/versions/node/*/bin/node"), key=_version_sort_key, reverse=True)
    fnm_candidates = sorted(
        home.glob(".fnm/node-versions/*/installation/bin/node"), key=_version_sort_key, reverse=True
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
