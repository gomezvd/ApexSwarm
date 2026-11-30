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


def extract_code_block(text: str, lang: str = "python") -> str:
    """Extract code from markdown fences or raw response."""
    clean = strip_thinking_tags(text).strip()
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
