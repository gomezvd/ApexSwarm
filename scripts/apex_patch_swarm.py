"""General-purpose Executable Surgical Patch Verification & Composition Engine for ApexSwarm.

Provides deterministic, domain-agnostic surgical patch tooling:
  1. Patch request detection (`detect_patch_request`) for SEARCH/REPLACE, unified diffs,
     and multi-file patch specifications without false positives on JSON/audit tasks.
  2. Embedded base-source extraction (`extract_embedded_sources`) supporting multi-file
     headers, fenced blocks (filtering out SEARCH/REPLACE template fences), and unfenced
     Python/JavaScript modules.
  3. Line-state-machine parsing (`parse_search_replace_blocks`, `parse_unified_diff`,
     `parse_patch_hunks`) + conservative anchor resolution/repair (`repair_patch_anchors`,
     `apply_patch_candidate`) that fixes minor whitespace/indentation drift ONLY on unique
     non-ambiguous spans.
  4. Executable differential verification (`score_patch_candidates_executable`) inside
     `apex_sandbox` for both single-file and multi-file Python/JS modules, comparing
     unpatched base vs patched candidates to reward real differential bug-kills and
     heavily penalize syntax breaks, no-ops, failed hunks, and regressions.
  5. Cross-lane / cross-family disjoint hunk composition (`compose_disjoint_verified_patches`)
     that splices strictly non-conflicting edits from complementary candidates and accepts
     a union ONLY if it applies cleanly, passes AST/syntax checks, causes zero regressions
     against its base parent, and strictly beats both parents on the executable suite.
  6. Zero-mangle round-trip-verified output formatting (`format_verified_patch_output`)
     for verbatim SEARCH/REPLACE blocks and canonical unified diffs.
  7. Lightweight tool-call edit validation (`validate_tool_patch_calls`,
     `should_elevate_tool_patch_turn`) for coding harnesses (`edit_file`, `str_replace`, etc.).
"""

from __future__ import annotations

import ast
import asyncio
from collections import Counter
from dataclasses import dataclass, field
import difflib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import textwrap
from typing import Any, Awaitable, Callable

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import apex_sandbox  # noqa: E402
from apex_utils import extract_code_block, resolve_node_bin, strip_thinking_tags  # noqa: E402
from swarm_code_utils import (  # noqa: E402
    ANGLES,
    _summarize_sandbox_error,
    split_python_test_suite,
)

try:
    import apex_verify_guards as _verify_guards
except Exception:  # pragma: no cover - optional fallback
    _verify_guards = None  # type: ignore[assignment]


__all__ = [
    "PatchRequestSpec",
    "EmbeddedSource",
    "PatchHunk",
    "ResolvedHunk",
    "PatchApplicationResult",
    "ExecutablePatchScore",
    "PatchSwarmEvaluation",
    "detect_patch_request",
    "extract_embedded_sources",
    "extract_prompt_inline_tests",
    "parse_search_replace_blocks",
    "parse_search_replace_blocks_with_diagnostics",
    "parse_unified_diff",
    "parse_patch_hunks",
    "repair_patch_anchors",
    "apply_patch_candidate",
    "build_sandbox_harness_source",
    "score_patch_candidates_executable",
    "compose_disjoint_verified_patches",
    "format_verified_patch_output",
    "run_surgical_patch_swarm",
    "validate_tool_patch_calls",
    "should_elevate_tool_patch_turn",
]


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PatchRequestSpec:
    is_patch: bool
    output_format: str = "unknown"  # "search_replace" | "unified_diff" | "unknown"
    multi_file: bool = False
    file_header_style: str = "none"  # "none" | "equals_file" | "comment_file" | "markdown_path" | "diff_ab"
    confidence: float = 0.0
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True)
class EmbeddedSource:
    path: str
    content: str
    language: str = "python"  # "python" | "js" | "json" | "other"
    explicit_path: bool = False


@dataclass(frozen=True)
class PatchHunk:
    file_path: str
    search: str
    replace: str
    source_format: str = "search_replace"  # "search_replace" | "unified_diff"
    hunk_index: int = 0
    old_start_hint: int | None = None
    search_lines: tuple[str, ...] | None = None
    replace_lines: tuple[str, ...] | None = None

    def get_search_lines(self) -> tuple[str, ...]:
        if self.search_lines is not None:
            return self.search_lines
        if self.search == "":
            return ()
        return tuple(self.search.replace("\r\n", "\n").split("\n"))

    def get_replace_lines(self) -> tuple[str, ...]:
        if self.replace_lines is not None:
            return self.replace_lines
        if self.replace == "":
            return ()
        return tuple(self.replace.replace("\r\n", "\n").split("\n"))


@dataclass(frozen=True)
class ResolvedHunk:
    file_path: str
    start_line: int  # 0-based inclusive in original base file
    end_line: int  # 0-based exclusive in original base file
    verbatim_search: str
    verbatim_replace: str
    repair_mode: str = "exact"
    is_noop: bool = False
    replace_lines: tuple[str, ...] = ()


@dataclass
class PatchApplicationResult:
    raw_patch: str
    patched_sources: dict[str, str]
    resolved_hunks: list[ResolvedHunk] = field(default_factory=list)
    applied_hunks: int = 0
    failed_hunks: int = 0
    repaired_hunks: int = 0
    ambiguous_hunks: int = 0
    noop_hunks: int = 0
    malformed_markers: int = 0
    failed_reasons: list[str] = field(default_factory=list)
    syntax_ok: bool = True
    syntax_errors: list[str] = field(default_factory=list)
    hygiene_issues: list[str] = field(default_factory=list)
    has_fatal_hygiene: bool = False
    changed_files: list[str] = field(default_factory=list)
    is_noop_patch: bool = True


@dataclass
class ExecutablePatchScore:
    candidate_index: int
    label: str
    family: str
    application: PatchApplicationResult
    module_loads_ok: bool = False
    module_load_error: str = ""
    suite_vector: tuple[bool, ...] = ()
    suite_errors: tuple[str, ...] = ()
    bug_kills: int = 0
    regression_passes: int = 0
    regressions: int = 0
    total_passes: int = 0
    weighted_score: float = 0.0
    rank_tuple: tuple[Any, ...] = ()
    composed_from: tuple[int, ...] = ()


@dataclass
class PatchSwarmEvaluation:
    scores: list[ExecutablePatchScore]
    best: ExecutablePatchScore | None
    formatted_output: str
    kept_suites: list[str]
    bug_catcher_flags: list[bool]
    base_vector: tuple[bool, ...]
    composed_winner: bool = False
    tied_indices: list[int] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Constants & Regexes
# ---------------------------------------------------------------------------

_CODE_EXTS = (
    ".py", ".pyi", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx",
    ".json", ".go", ".rs", ".c", ".h", ".cc", ".cpp", ".hpp",
    ".java", ".kt", ".swift", ".rb", ".php", ".sh", ".bash",
    ".html", ".htm", ".css", ".scss", ".sql", ".yaml", ".yml", ".toml",
)

_EXT_TO_LANG = {
    ".py": "python",
    ".pyi": "python",
    ".js": "js",
    ".mjs": "js",
    ".cjs": "js",
    ".json": "json",
}

_SEARCH_MARKER_RE = re.compile(
    r"^\s*<{6,}(?:\s*SEARCH)+(?:\s*[: ]\s*([^\s`]+))?\s*$",
    re.IGNORECASE,
)
_SEP_MARKER_RE = re.compile(r"^\s*={6,}\s*$")
_REPLACE_MARKER_RE = re.compile(
    r"^\s*>{6,}(?:\s*REPLACE)+\s*$",
    re.IGNORECASE,
)
_STRAY_MARKER_RE = re.compile(r"^\s*(?:<{6,}|={6,}|>{6,})(?:\s|$)")

_UNIFIED_HUNK_RE = re.compile(
    r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@"
)

_HEADER_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "equals_file",
        re.compile(
            r"^\s*(?:#|//)?\s*={3,}\s*(?:FILE\s*:\s*)?([^\s=`'\"]+?)\s*={3,}\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "comment_file",
        re.compile(
            r"^\s*(?:#|//)\s*(?:FILE|PATH|FILENAME)\s*:\s*`?([^\s`'\"]+)`?\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "comment_file",
        re.compile(
            r"^\s*(?:FILE|FILENAME)\s*:\s*`?([^\s`'\"]+)`?\s*$",
            re.IGNORECASE,
        ),
    ),
    (
        "markdown_path",
        re.compile(
            r"^\s*(?:#{1,4}\s+)?(?:\*\*|__)?`?([A-Za-z0-9_./-]+\.[A-Za-z0-9_+-]+)`?(?:\*\*|__)?\s*:?\s*$"
        ),
    ),
    (
        "equals_file",
        re.compile(
            r"^\s*-{3,}\s*(?:FILE\s*:\s*)?([A-Za-z0-9_./-]+\.[A-Za-z0-9_+-]+)\s*-{3,}\s*$",
            re.IGNORECASE,
        ),
    ),
)

_JSON_ONLY_RE = re.compile(
    r"(?:return|output|emit|respond\s+with)\s+only\s+(?:raw\s+)?(?:valid\s+|strict\s+|a\s+|single\s+)?json\b",
    re.IGNORECASE,
)
_SR_MARKER_RE = re.compile(r"(?:<{6,}\s*SEARCH|>{6,}\s*REPLACE)", re.IGNORECASE)
_SR_EXPLICIT_RE = re.compile(
    r"(?:<{6,}\s*SEARCH|>{6,}\s*REPLACE|\bSEARCH\s*/\s*REPLACE\b|\bSEARCH-REPLACE\b|"
    r"\bsearch\s+and\s+replace\s+block)",
    re.IGNORECASE,
)
_UNIFIED_ACTION_RE = re.compile(
    r"(?:(?:output|return|produce|emit|provide|write|generate|apply|fix|patch|using|format|only)"
    r"[^.\n]{0,60}\b(?:(?:standard|valid|exact|strict)\s+)?(?:unified|git|patch)\s+diff\b|"
    r"(?:output|return|produce|emit|provide|write|generate)\s+(?:only\s+)?(?:a\s+|valid\s+|exact\s+|strict\s+)?(?:unified\s+)?diff\b|"
    r"\b(?:unified|git)\s+diff\b[^.\n]{0,40}\b(?:only|format|blocks?|hunks?|patch)\b|"
    r"---\s+a/\S+.*\+\+\+\s+b/\S+)",
    re.IGNORECASE | re.DOTALL,
)
_UNIFIED_EXPLICIT_RE = re.compile(
    r"(?:\bunified\s+diff\b|\bgit\s+diff\b|\bstandard\s+unified\s+diff\b|"
    r"---\s+a/\S+.*\+\+\+\s+b/\S+)",
    re.IGNORECASE | re.DOTALL,
)
_PATCH_PROSE_QUESTION_RE = re.compile(
    r"^\s*(?:explain|describe|define|what\s+is|what\s+are|how\s+does|compare|summarize|tell\s+me\s+about)\b",
    re.IGNORECASE,
)

_FENCE_RE = re.compile(r"```([a-zA-Z0-9_+-]*)[ \t]*\r?\n(.*?)```", re.DOTALL)
_UNFENCED_PY_START_RE = re.compile(
    r"^(?:from\s+[A-Za-z_][\w.]*\s+import\b|import\s+[A-Za-z_][\w.]*|class\s+[A-Za-z_]\w*\b|"
    r"(?:async\s+)?def\s+[A-Za-z_]\w*\s*\(|@[A-Za-z_]\w*)"
)
_UNFENCED_JS_START_RE = re.compile(
    r"^(?:const\s+|let\s+|var\s+|function\s+[A-Za-z_$]|async\s+function\s+[A-Za-z_$]|"
    r"class\s+[A-Za-z_$]|export\s+(?:default\s+|function\s+|class\s+|const\s+)|module\.exports\s*=)"
)


# ---------------------------------------------------------------------------
# Internal Helpers
# ---------------------------------------------------------------------------

def _normalize_path(raw: str) -> str:
    p = (raw or "").strip().strip("`'\"<>")
    if p.startswith(("a/", "b/")):
        p = p[2:]
    while p.startswith("./"):
        p = p[2:]
    return p


def _looks_like_code_path(raw: str) -> bool:
    p = _normalize_path(raw)
    if not p or len(p) > 160 or any(ch in p for ch in (" ", "\t", "\n", "*", "?", "|", ";")):
        return False
    low = p.lower()
    if any(low.endswith(ext) for ext in _CODE_EXTS):
        return True
    return False


def _infer_language(path: str = "", fence_lang: str = "", content: str = "") -> str:
    fl = (fence_lang or "").strip().lower()
    if fl in ("py", "python", "python3"):
        return "python"
    if fl in ("js", "javascript", "node", "mjs", "cjs"):
        return "js"
    if fl in ("json",):
        return "json"
    low_p = (path or "").lower()
    for ext, lang in _EXT_TO_LANG.items():
        if low_p.endswith(ext):
            return lang
    if content:
        if re.search(r"^\s*(?:def |class |from \S+ import |import )", content, re.M):
            return "python"
        if re.search(r"^\s*(?:function |const |let |module\.exports|export )", content, re.M):
            return "js"
    return "python"


def _match_file_header(line: str) -> tuple[str, str] | None:
    """Return (normalized_path, header_style) if `line` is a file path header."""
    for style, rx in _HEADER_PATTERNS:
        m = rx.match(line)
        if m:
            cand = _normalize_path(m.group(1))
            if _looks_like_code_path(cand):
                return cand, style
    return None


def _is_patch_template_fence(lang: str, body: str) -> bool:
    """Detect tiny SEARCH/REPLACE or diff format instructions inside a prompt fence."""
    low_lang = (lang or "").strip().lower()
    if "<<<<<<<" in body and ">>>>>>>" in body:
        return True
    if low_lang in ("diff", "patch"):
        return True
    stripped = body.strip()
    if not stripped:
        return True
    if "<exact" in stripped.lower() and "replace" in stripped.lower():
        return True
    return False


def _coerce_sources(
    base_sources: dict[str, EmbeddedSource] | dict[str, str],
) -> dict[str, EmbeddedSource]:
    out: dict[str, EmbeddedSource] = {}
    for path, val in base_sources.items():
        if isinstance(val, EmbeddedSource):
            norm_content = val.content.replace("\r\n", "\n")
            out[val.path] = EmbeddedSource(
                path=val.path,
                content=norm_content,
                language=val.language,
                explicit_path=val.explicit_path,
            )
        else:
            norm_path = _normalize_path(path) or "module.py"
            norm_content = str(val).replace("\r\n", "\n")
            out[norm_path] = EmbeddedSource(
                path=norm_path,
                content=norm_content,
                language=_infer_language(norm_path, content=norm_content),
                explicit_path=(norm_path not in ("module.py", "module.js")),
            )
    return out


def _norm_ws_line(line: str) -> str:
    return re.sub(r"[ \t]+", " ", line.strip())


def _leading_ws(line: str) -> str:
    return line[: len(line) - len(line.lstrip(" \t"))]


def _check_python_syntax_strict(src: str) -> tuple[bool, str]:
    try:
        ast.parse(src)
        return True, ""
    except SyntaxError as exc:
        return False, f"SyntaxError line {exc.lineno}: {exc.msg}"


def _check_js_syntax(src: str, node_bin: str | None = None) -> tuple[bool, str]:
    nb = node_bin or resolve_node_bin()
    if not nb:
        return True, ""
    fd, tmp_name = tempfile.mkstemp(suffix=".cjs", prefix="apex_jschk_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(src)
        proc = subprocess.run([nb, "--check", tmp_name], capture_output=True, text=True, timeout=6)
        if proc.returncode == 0:
            return True, ""
        # Retry as ES module if ESM syntax (import/export) triggered CommonJS error
        if "import" in src or "export" in src:
            fd2, tmp_mjs = tempfile.mkstemp(suffix=".mjs", prefix="apex_jschk_")
            try:
                with os.fdopen(fd2, "w", encoding="utf-8") as f2:
                    f2.write(src)
                proc2 = subprocess.run([nb, "--check", tmp_mjs], capture_output=True, text=True, timeout=6)
                if proc2.returncode == 0:
                    return True, ""
            finally:
                try:
                    os.unlink(tmp_mjs)
                except OSError:
                    pass
        err_msg = (proc.stderr or proc.stdout).strip().splitlines()
        return False, (err_msg[-1] if err_msg else f"node --check exit={proc.returncode}")[:240]
    except Exception as exc:
        return False, f"node --check error: {exc}"
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass


def _strip_embedded_code_for_intent(prompt: str) -> str:
    """Remove large code fences so intent regexes inspect instructions, not variable names."""
    if not prompt:
        return ""
    stripped = _FENCE_RE.sub(
        lambda m: m.group(0) if _is_patch_template_fence(m.group(1), m.group(2)) else "\n[CODE_BLOCK]\n",
        prompt,
    )
    if len(stripped) > 4000:
        return stripped[:3000] + "\n" + stripped[-1000:]
    return stripped


# ---------------------------------------------------------------------------
# 1. Patch Task & Base-Source Extraction
# ---------------------------------------------------------------------------

def detect_patch_request(prompt: str, contract: str = "") -> PatchRequestSpec:
    """Detect whether a prompt/contract requests a surgical code patch (SEARCH/REPLACE or unified diff)."""
    prompt_s = prompt or ""
    contract_s = contract or ""
    intent_text = f"{contract_s}\n{_strip_embedded_code_for_intent(prompt_s)}"
    reasons: list[str] = []

    sources = extract_embedded_sources(prompt_s)
    has_sr_marker = bool(_SR_MARKER_RE.search(intent_text))
    has_sr_phrase = bool(_SR_EXPLICIT_RE.search(intent_text))
    has_sr = has_sr_marker or (
        has_sr_phrase
        and (
            bool(sources)
            or bool(_SR_EXPLICIT_RE.search(contract_s))
            or not _PATCH_PROSE_QUESTION_RE.match(prompt_s.strip())
        )
    )
    has_unified_action = bool(_UNIFIED_ACTION_RE.search(intent_text))
    has_unified_contract = bool(_UNIFIED_EXPLICIT_RE.search(contract_s))
    has_unified_with_code = bool(sources) and bool(_UNIFIED_EXPLICIT_RE.search(intent_text))
    has_unified = has_unified_action or has_unified_contract or has_unified_with_code
    if (
        not sources
        and not has_sr_marker
        and not contract_s.strip()
        and _PATCH_PROSE_QUESTION_RE.match(prompt_s.strip())
        and not ("--- a/" in prompt_s and "+++ b/" in prompt_s)
    ):
        has_sr = False
        has_unified = False

    # Strict anti-false-positive guard: JSON-only audit prompts (even with multi-file repos & bug terms)
    # are NOT patch tasks unless they explicitly ask for SEARCH/REPLACE or unified diff output.
    is_json_only = bool(_JSON_ONLY_RE.search(contract_s) or _JSON_ONLY_RE.search(intent_text[:1500]))
    if is_json_only and not has_sr and not has_unified:
        return PatchRequestSpec(
            is_patch=False,
            output_format="unknown",
            multi_file=False,
            file_header_style="none",
            confidence=0.0,
            reasons=("json_only_output_guard",),
        )

    if has_sr:
        reasons.append("explicit_search_replace")
    if has_unified:
        reasons.append("explicit_unified_diff")

    if not has_sr and not has_unified:
        return PatchRequestSpec(
            is_patch=False,
            output_format="unknown",
            multi_file=False,
            file_header_style="none",
            confidence=0.0,
            reasons=(),
        )

    if has_sr and not has_unified:
        out_fmt = "search_replace"
    elif has_unified and not has_sr:
        out_fmt = "unified_diff"
    else:
        if _SR_EXPLICIT_RE.search(contract_s):
            out_fmt = "search_replace"
        elif _UNIFIED_EXPLICIT_RE.search(contract_s):
            out_fmt = "unified_diff"
        else:
            m_sr = _SR_EXPLICIT_RE.search(intent_text)
            m_ud = _UNIFIED_EXPLICIT_RE.search(intent_text)
            out_fmt = "search_replace" if (m_sr and (not m_ud or m_sr.start() <= m_ud.start())) else "unified_diff"

    multi_file = len(sources) >= 2
    header_style = _detect_prompt_header_style(prompt_s, out_fmt)
    conf = 0.98 if (sources and (has_sr or has_unified)) else 0.85
    if multi_file:
        reasons.append(f"multi_file:{len(sources)}")
    elif sources:
        reasons.append("single_embedded_source")

    return PatchRequestSpec(
        is_patch=True,
        output_format=out_fmt,
        multi_file=multi_file,
        file_header_style=header_style,
        confidence=conf,
        reasons=tuple(reasons),
    )


def _detect_prompt_header_style(prompt: str, output_format: str) -> str:
    if output_format == "unified_diff":
        return "diff_ab"
    for line in prompt.splitlines():
        hdr = _match_file_header(line)
        if hdr is not None:
            return hdr[1]
    return "none"


def _extract_fenced_sources(prompt: str) -> dict[str, EmbeddedSource]:
    """Extract all genuine source-code fenced blocks (single or multi-file), skipping patch templates."""
    norm_prompt = prompt.replace("\r\n", "\n")
    lines = norm_prompt.splitlines()
    line_starts: list[int] = []
    pos = 0
    for ln in lines:
        line_starts.append(pos)
        pos += len(ln) + 1

    def _offset_to_line(offset: int) -> int:
        lo, hi = 0, len(line_starts) - 1
        while lo <= hi:
            mid = (lo + hi) // 2
            if line_starts[mid] <= offset:
                lo = mid + 1
            else:
                hi = mid - 1
        return max(0, hi)

    named: dict[str, EmbeddedSource] = {}
    unnamed: list[tuple[str, str]] = []

    for m in _FENCE_RE.finditer(norm_prompt):
        lang_tag = (m.group(1) or "").strip()
        body = m.group(2)
        if _is_patch_template_fence(lang_tag, body):
            continue
        clean_body = body.rstrip("\n")
        if not clean_body.strip():
            continue

        start_ln = _offset_to_line(m.start())
        found_path = ""
        for back in range(1, 4):
            idx = start_ln - back
            if idx < 0:
                break
            cand_line = lines[idx].strip()
            if not cand_line:
                continue
            hdr = _match_file_header(cand_line)
            if hdr is not None:
                found_path = hdr[0]
                break
            break

        if not found_path:
            first_line = clean_body.splitlines()[0]
            hdr = _match_file_header(first_line)
            if hdr is not None:
                found_path = hdr[0]

        if found_path:
            lang = _infer_language(found_path, lang_tag, clean_body)
            if found_path not in named or len(clean_body) > len(named[found_path].content):
                named[found_path] = EmbeddedSource(
                    path=found_path,
                    content=clean_body,
                    language=lang,
                    explicit_path=True,
                )
        else:
            unnamed.append((lang_tag, clean_body))

    if named:
        return named

    if unnamed:
        best_lang_tag, best_body = max(unnamed, key=lambda pair: len(pair[1]))
        lang = _infer_language("", best_lang_tag, best_body)
        default_path = "module.js" if lang == "js" else ("module.json" if lang == "json" else "module.py")
        inferred_path = ""
        m_ud = re.search(r"---\s+a/([A-Za-z0-9_./-]+\.[A-Za-z0-9_+-]+)", norm_prompt)
        if m_ud and _looks_like_code_path(m_ud.group(1)):
            inferred_path = _normalize_path(m_ud.group(1))
        else:
            bt_hits = [
                _normalize_path(m.group(1))
                for m in re.finditer(r"`([A-Za-z0-9_./-]+\.(?:py|js|mjs|cjs|ts|json))`", norm_prompt[:1500])
                if _looks_like_code_path(m.group(1))
            ]
            uniq_bt = list(dict.fromkeys(bt_hits))
            if len(uniq_bt) == 1:
                inferred_path = uniq_bt[0]
        final_path = inferred_path or default_path
        return {
            final_path: EmbeddedSource(
                path=final_path,
                content=best_body,
                language=_infer_language(final_path, best_lang_tag, best_body),
                explicit_path=bool(inferred_path),
            )
        }
    return {}


def _trim_trailing_non_python(raw: str) -> str:
    """Trim trailing prose/instructions after an unfenced Python section without truncating valid code."""
    text = raw.strip("\n")
    if not text.strip():
        return ""
    ok, _ = _check_python_syntax_strict(text)
    if ok:
        return text
    lines = text.splitlines()
    for end in range(len(lines) - 1, 0, -1):
        cand = "\n".join(lines[:end]).rstrip()
        if not cand:
            break
        ok_c, _ = _check_python_syntax_strict(cand)
        if ok_c:
            return cand
    return text


def _extract_unfenced_multifile_sources(prompt: str) -> dict[str, EmbeddedSource]:
    """Extract multi-file unfenced/fenced sections separated by `# === FILE: path ===`, `=== path ===`, etc."""
    norm = prompt.replace("\r\n", "\n")
    lines = norm.splitlines()
    headers: list[tuple[int, str]] = []
    in_fence = False
    for idx, line in enumerate(lines):
        if line.strip().startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        hdr = _match_file_header(line)
        if hdr is not None:
            headers.append((idx, hdr[0]))

    if len(headers) < 2:
        return {}

    sources: dict[str, EmbeddedSource] = {}
    for h_i, (line_idx, path) in enumerate(headers):
        next_idx = headers[h_i + 1][0] if h_i + 1 < len(headers) else len(lines)
        seg_lines = lines[line_idx + 1 : next_idx]
        while seg_lines and not seg_lines[0].strip():
            seg_lines.pop(0)
        while seg_lines and not seg_lines[-1].strip():
            seg_lines.pop()
        if not seg_lines:
            continue
        seg_text = "\n".join(seg_lines)
        m_f = _FENCE_RE.search(seg_text)
        if m_f and not _is_patch_template_fence(m_f.group(1), m_f.group(2)):
            body = m_f.group(2).rstrip("\n")
            lang = _infer_language(path, m_f.group(1), body)
        else:
            body = seg_text
            lang = _infer_language(path, "", body)
            if lang == "python":
                body = _trim_trailing_non_python(body)
        if body.strip():
            sources[path] = EmbeddedSource(
                path=path,
                content=body,
                language=lang,
                explicit_path=True,
            )
    return sources


def _extract_unfenced_single_source(prompt: str) -> dict[str, EmbeddedSource]:
    """Extract an unfenced Python (or JS) module embedded inside a patch prompt."""
    norm = prompt.replace("\r\n", "\n")
    lines = norm.splitlines()
    n = len(lines)
    if n < 4:
        return {}

    best_py = ""
    best_py_start = -1
    for start in range(n):
        line = lines[start]
        if not line.strip() or line[0] in (" ", "\t"):
            continue
        is_start = bool(_UNFENCED_PY_START_RE.match(line))
        if not is_start and line.startswith(('"""', "'''")):
            for look in range(start + 1, min(n, start + 8)):
                if _UNFENCED_PY_START_RE.match(lines[look]):
                    is_start = True
                    break
        if not is_start:
            continue

        found_for_start = ""
        for end in range(n, start + 3, -1):
            snippet = "\n".join(lines[start:end]).strip("\n")
            non_empty = [ln for ln in snippet.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
            if len(non_empty) < 4:
                break
            try:
                tree = ast.parse(snippet)
            except SyntaxError:
                continue
            if any(isinstance(nd, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) for nd in tree.body):
                found_for_start = snippet
                break
        if found_for_start and len(found_for_start) > len(best_py):
            best_py = found_for_start
            best_py_start = start
            if len(best_py.splitlines()) >= max(8, (n - start) - 20):
                break

    if best_py:
        found_path = ""
        for back in range(1, 4):
            idx = best_py_start - back
            if idx < 0:
                break
            hdr = _match_file_header(lines[idx])
            if hdr is not None:
                found_path = hdr[0]
                break
        path = found_path or "module.py"
        return {
            path: EmbeddedSource(
                path=path,
                content=best_py,
                language="python",
                explicit_path=bool(found_path),
            )
        }

    for start in range(n):
        line = lines[start]
        if not line.strip() or line[0] in (" ", "\t"):
            continue
        if _UNFENCED_JS_START_RE.match(line):
            snippet = "\n".join(lines[start:]).strip("\n")
            if len(snippet.splitlines()) >= 4 and ("function " in snippet or "=>" in snippet or "class " in snippet):
                found_path = ""
                for back in range(1, 4):
                    if start - back >= 0:
                        hdr = _match_file_header(lines[start - back])
                        if hdr is not None:
                            found_path = hdr[0]
                            break
                path = found_path or "module.js"
                return {
                    path: EmbeddedSource(
                        path=path,
                        content=snippet,
                        language="js",
                        explicit_path=bool(found_path),
                    )
                }
    return {}


def extract_embedded_sources(prompt: str) -> dict[str, EmbeddedSource]:
    """Extract embedded base source file(s) from a surgical patch prompt.

    Supports:
      - Multi-file fenced or unfenced prompts (`=== FILE: path ===`, `# File: path`, etc.)
      - Single-file fenced prompts (ignoring SEARCH/REPLACE format example fences)
      - Single-file unfenced Python/JS modules
    """
    if not prompt or not prompt.strip():
        return {}

    multi = _extract_unfenced_multifile_sources(prompt)
    if len(multi) >= 2:
        return multi

    fenced = _extract_fenced_sources(prompt)
    if fenced:
        max_fenced_len = max(len(s.content) for s in fenced.values())
        if len(fenced) == 1 and max_fenced_len < 120:
            unfenced = _extract_unfenced_single_source(prompt)
            if unfenced and max(len(s.content) for s in unfenced.values()) > max_fenced_len * 2:
                return unfenced
        return fenced

    return _extract_unfenced_single_source(prompt)


def extract_prompt_inline_tests(
    prompt: str,
    sources: dict[str, EmbeddedSource] | dict[str, str],
) -> list[str]:
    """Conservatively extract any standalone fenced executable test blocks embedded in the prompt."""
    if not prompt:
        return []
    coerced = _coerce_sources(sources)
    src_contents = {s.content.strip() for s in coerced.values()}
    tests: list[str] = []
    for m in _FENCE_RE.finditer(prompt.replace("\r\n", "\n")):
        lang_tag = (m.group(1) or "").strip().lower()
        body = m.group(2).strip()
        if not body or body in src_contents or _is_patch_template_fence(lang_tag, body):
            continue
        if lang_tag in ("", "py", "python", "python3"):
            if "assert " not in body:
                continue
            ok, _ = _check_python_syntax_strict(body)
            if ok and not re.search(r"^\s*class\s+\w+", body, re.M):
                tests.append(body)
    return list(dict.fromkeys(tests))


# ---------------------------------------------------------------------------
# 2. Deterministic Patch Parsing (SEARCH/REPLACE & Unified Diff)
# ---------------------------------------------------------------------------

def parse_search_replace_blocks_with_diagnostics(patch_text: str) -> tuple[list[PatchHunk], int]:
    """Parse <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks and count malformed/unclosed markers.

    Handles LLM marker stutters (e.g. `<<<<<<< SEARCH SEARCH`, `>>>>>>> REPLACE REPLACE`) cleanly
    without ever crossing block boundaries on empty SEARCH or empty REPLACE blocks.
    """
    clean = strip_thinking_tags(patch_text or "").replace("\r\n", "\n")
    if not clean.strip():
        return [], 0

    lines = clean.split("\n")
    state = "OUTSIDE"
    current_file = ""
    block_file = ""
    search_buf: list[str] = []
    replace_buf: list[str] = []
    hunks: list[PatchHunk] = []
    malformed = 0

    for line in lines:
        if state == "OUTSIDE":
            m_s = _SEARCH_MARKER_RE.match(line)
            if m_s:
                inline_path = _normalize_path(m_s.group(1) or "")
                block_file = inline_path if _looks_like_code_path(inline_path) else current_file
                search_buf = []
                replace_buf = []
                state = "IN_SEARCH"
                continue
            if _match_file_header(line) is None and (
                _SEP_MARKER_RE.match(line)
                or _REPLACE_MARKER_RE.match(line)
                or _STRAY_MARKER_RE.match(line)
            ):
                malformed += 1
                continue
            if line.startswith("+++ "):
                cand = _normalize_path(line[4:].split("\t", 1)[0])
                if _looks_like_code_path(cand):
                    current_file = cand
                continue
            hdr = _match_file_header(line)
            if hdr is not None:
                current_file = hdr[0]
        elif state == "IN_SEARCH":
            if _SEP_MARKER_RE.match(line):
                state = "IN_REPLACE"
            elif _SEARCH_MARKER_RE.match(line):
                malformed += 1
                m_new = _SEARCH_MARKER_RE.match(line)
                inline_path = _normalize_path((m_new.group(1) if m_new else "") or "")
                block_file = inline_path if _looks_like_code_path(inline_path) else current_file
                search_buf = []
                replace_buf = []
            elif _REPLACE_MARKER_RE.match(line):
                malformed += 1
                state = "OUTSIDE"
            else:
                search_buf.append(line)
        elif state == "IN_REPLACE":
            if _REPLACE_MARKER_RE.match(line):
                hunks.append(
                    PatchHunk(
                        file_path=block_file,
                        search="\n".join(search_buf),
                        replace="\n".join(replace_buf),
                        source_format="search_replace",
                        hunk_index=len(hunks),
                        search_lines=tuple(search_buf),
                        replace_lines=tuple(replace_buf),
                    )
                )
                state = "OUTSIDE"
            elif _SEARCH_MARKER_RE.match(line):
                # Unclosed REPLACE block interrupted by a new SEARCH block
                malformed += 1
                m_new = _SEARCH_MARKER_RE.match(line)
                inline_path = _normalize_path((m_new.group(1) if m_new else "") or "")
                block_file = inline_path if _looks_like_code_path(inline_path) else current_file
                search_buf = []
                replace_buf = []
                state = "IN_SEARCH"
            else:
                replace_buf.append(line)

    if state != "OUTSIDE":
        malformed += 1

    return hunks, malformed


def parse_search_replace_blocks(patch_text: str) -> list[PatchHunk]:
    """Parse <<<<<<< SEARCH / ======= / >>>>>>> REPLACE blocks using a deterministic line state machine."""
    hunks, _ = parse_search_replace_blocks_with_diagnostics(patch_text)
    return hunks


def parse_unified_diff(patch_text: str) -> list[PatchHunk]:
    """Parse standard unified diff (`--- / +++ / @@ -l,s +l,s @@`) hunks."""
    clean = strip_thinking_tags(patch_text or "").replace("\r\n", "\n")
    if not clean.strip():
        return []

    diff_fences = [
        m.group(2)
        for m in _FENCE_RE.finditer(clean)
        if m.group(1).strip().lower() in ("diff", "patch", "udiff", "")
        and ("@@ " in m.group(2) or ("--- " in m.group(2) and "+++ " in m.group(2)))
    ]
    source_text = "\n".join(diff_fences) if diff_fences else clean
    lines = source_text.split("\n")

    current_file = ""
    hunks: list[PatchHunk] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        if line.startswith("diff --git "):
            parts = line.split()
            if len(parts) >= 4:
                cand = _normalize_path(parts[3])
                if _looks_like_code_path(cand):
                    current_file = cand
            i += 1
            continue
        if line.startswith("--- "):
            cand = _normalize_path(line[4:].split("\t", 1)[0])
            if cand != "/dev/null" and _looks_like_code_path(cand):
                current_file = cand
            i += 1
            continue
        if line.startswith("+++ "):
            cand = _normalize_path(line[4:].split("\t", 1)[0])
            if cand != "/dev/null" and _looks_like_code_path(cand):
                current_file = cand
            i += 1
            continue
        m_h = _UNIFIED_HUNK_RE.match(line)
        if not m_h:
            hdr = _match_file_header(line)
            if hdr is not None:
                current_file = hdr[0]
            i += 1
            continue

        old_start = int(m_h.group(1))
        old_count = int(m_h.group(2)) if m_h.group(2) is not None else 1
        new_count = int(m_h.group(4)) if m_h.group(4) is not None else 1
        i += 1
        s_lines: list[str] = []
        r_lines: list[str] = []

        while i < n:
            cur = lines[i]
            if (
                cur.startswith("diff --git ")
                or cur.startswith("--- ")
                or cur.startswith("+++ ")
                or _UNIFIED_HUNK_RE.match(cur)
                or cur.strip().startswith("```")
            ):
                break
            if cur.startswith("\\ No newline at end of file"):
                i += 1
                continue
            if cur.startswith(" "):
                s_lines.append(cur[1:])
                r_lines.append(cur[1:])
                i += 1
                continue
            if cur.startswith("-"):
                s_lines.append(cur[1:])
                i += 1
                continue
            if cur.startswith("+"):
                r_lines.append(cur[1:])
                i += 1
                continue
            if cur == "":
                more_diff = (i + 1 < n) and lines[i + 1].startswith((" ", "-", "+"))
                if more_diff or (len(s_lines) < old_count and len(r_lines) < new_count):
                    s_lines.append("")
                    r_lines.append("")
                    i += 1
                    continue
                break
            break

        if s_lines or r_lines:
            hunks.append(
                PatchHunk(
                    file_path=current_file,
                    search="\n".join(s_lines),
                    replace="\n".join(r_lines),
                    source_format="unified_diff",
                    hunk_index=len(hunks),
                    old_start_hint=old_start,
                    search_lines=tuple(s_lines),
                    replace_lines=tuple(r_lines),
                )
            )

    return hunks


def parse_patch_hunks(
    patch_text: str,
    *,
    preferred_format: str = "auto",
) -> list[PatchHunk]:
    """Parse surgical patch hunks from SEARCH/REPLACE or unified diff text."""
    sr = parse_search_replace_blocks(patch_text)
    ud = parse_unified_diff(patch_text)
    if preferred_format == "unified_diff":
        return ud if ud else sr
    if preferred_format == "search_replace":
        return sr if sr else ud
    if sr and not ud:
        return sr
    if ud and not sr:
        return ud
    return sr if len(sr) >= len(ud) else ud


# ---------------------------------------------------------------------------
# 3. Conservative Anchor Resolution, Auto-Repair & Patch Application
# ---------------------------------------------------------------------------

def _disambiguate_matches(
    matches: list[int],
    old_start_hint: int | None,
) -> tuple[int | None, bool]:
    """Return (chosen_idx, is_ambiguous). Never guesses when ambiguous."""
    if not matches:
        return None, False
    if len(matches) == 1:
        return matches[0], False
    if old_start_hint is not None:
        target = max(0, old_start_hint - 1)
        ranked = sorted(matches, key=lambda idx: abs(idx - target))
        d0 = abs(ranked[0] - target)
        d1 = abs(ranked[1] - target)
        if d0 <= 15 and (d1 - d0) >= 5:
            return ranked[0], False
    return None, True


def _reindent_by_delta(lines: tuple[str, ...], delta: int, indent_char: str = " ") -> tuple[str, ...]:
    out: list[str] = []
    for ln in lines:
        if not ln.strip():
            out.append("")
        elif delta > 0:
            out.append((indent_char * delta) + ln)
        elif delta < 0:
            remove = min(-delta, len(_leading_ws(ln)))
            out.append(ln[remove:])
        else:
            out.append(ln)
    return tuple(out)


def _reindent_replace_against_orig(
    replace_lines: tuple[str, ...],
    search_lines: tuple[str, ...],
    matched_orig: list[str],
) -> tuple[str, ...]:
    src_indents = [_leading_ws(ln) for ln in search_lines if ln.strip()]
    dst_indents = [_leading_ws(ln) for ln in matched_orig if ln.strip()]
    if not src_indents or not dst_indents:
        return replace_lines
    src_base = min(src_indents, key=len)
    dst_base = min(dst_indents, key=len)
    if src_base == dst_base:
        return replace_lines
    out: list[str] = []
    for ln in replace_lines:
        if not ln.strip():
            out.append("")
        elif src_base and ln.startswith(src_base):
            out.append(dst_base + ln[len(src_base) :])
        elif not src_base:
            out.append(dst_base + ln)
        else:
            out.append(ln)
    return tuple(out)


def _try_empty_search_ast_def_rescue(
    orig_lines: list[str],
    r_lines: tuple[str, ...],
) -> tuple[int, int, tuple[str, ...], str] | None:
    """Conservatively rescue an empty SEARCH block ONLY when REPLACE is a complete def/class
    whose exact name + node type exists UNIQUELY in the original Python file.

    Never prepends at byte 0 and never guesses when a symbol name occurs >= 2 times.
    """
    non_empty = [ln for ln in r_lines if ln.strip()]
    if not non_empty:
        return None
    r_text = "\n".join(r_lines)
    dedented = textwrap.dedent(r_text).strip("\n")
    try:
        r_tree = ast.parse(dedented)
    except SyntaxError:
        return None
    if len(r_tree.body) != 1:
        return None
    r_node = r_tree.body[0]
    if not isinstance(r_node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return None

    orig_text = "\n".join(orig_lines)
    try:
        o_tree = ast.parse(orig_text)
    except SyntaxError:
        return None

    matches: list[ast.AST] = [
        nd
        for nd in ast.walk(o_tree)
        if type(nd) is type(r_node) and getattr(nd, "name", None) == r_node.name
    ]
    if len(matches) != 1:
        return None

    target = matches[0]
    end_lineno = getattr(target, "end_lineno", None)
    lineno = getattr(target, "lineno", None)
    if lineno is None or end_lineno is None:
        return None

    decs = getattr(target, "decorator_list", None) or []
    r_has_decs = bool(getattr(r_node, "decorator_list", None))
    start_line = (min(d.lineno for d in decs) - 1) if (decs and r_has_decs) else (lineno - 1)
    end_line = end_lineno

    orig_indent = _leading_ws(orig_lines[lineno - 1])
    first_r_indent = _leading_ws(non_empty[0])
    if orig_indent != first_r_indent:
        delta = len(orig_indent) - len(first_r_indent)
        ich = orig_indent[0] if orig_indent else " "
        adj_r = _reindent_by_delta(r_lines, delta, ich)
    else:
        adj_r = r_lines
    return (start_line, end_line, adj_r, "empty_search_ast_def")


def _locate_hunk_in_lines(
    orig_lines: list[str],
    hunk: PatchHunk,
    *,
    strict_exact: bool = False,
) -> tuple[tuple[int, int, tuple[str, ...], str] | None, str]:
    """Conservatively locate a hunk in `orig_lines`.

    Returns:
      ((start_line, end_line, adjusted_replace_lines, repair_mode), "") on unique match
      (None, reason) on failure or ambiguity (never guesses!).
    """
    s_lines = hunk.get_search_lines()
    r_lines = hunk.get_replace_lines()
    n_orig = len(orig_lines)
    win = len(s_lines)

    if win == 0:
        if hunk.old_start_hint is not None and 0 <= hunk.old_start_hint <= n_orig:
            pos = hunk.old_start_hint
            return (pos, pos, r_lines, "exact"), ""
        if (not strict_exact) and hunk.source_format == "search_replace" and r_lines:
            rescued = _try_empty_search_ast_def_rescue(orig_lines, r_lines)
            if rescued is not None:
                return rescued, ""
        return None, "empty_search_block"

    if win > n_orig:
        return None, "search_longer_than_file"

    # Tier 1: Exact line-sequence match
    exact_matches = [i for i in range(n_orig - win + 1) if orig_lines[i : i + win] == list(s_lines)]
    idx, amb = _disambiguate_matches(exact_matches, hunk.old_start_hint)
    if idx is not None:
        return (idx, idx + win, r_lines, "exact"), ""
    if amb:
        return None, f"ambiguous_exact({len(exact_matches)}_matches)"

    if strict_exact:
        return None, "exact_not_found"

    # Tier 2: Trailing whitespace normalization only
    s_rstrip = [ln.rstrip() for ln in s_lines]
    tws_matches = [
        i
        for i in range(n_orig - win + 1)
        if [ln.rstrip() for ln in orig_lines[i : i + win]] == s_rstrip
    ]
    idx, amb = _disambiguate_matches(tws_matches, hunk.old_start_hint)
    if idx is not None:
        return (idx, idx + win, r_lines, "trailing_ws"), ""
    if amb:
        return None, f"ambiguous_trailing_ws({len(tws_matches)}_matches)"

    non_empty_s = [ln for ln in s_lines if ln.strip()]
    non_empty_chars = sum(len(ln.strip()) for ln in non_empty_s)

    # Tier 3: Constant indentation shift across the whole block
    if win >= 2 or non_empty_chars >= 8:
        s_strip = [ln.strip() for ln in s_lines]
        shift_matches: list[tuple[int, int, str]] = []
        for i in range(n_orig - win + 1):
            window = orig_lines[i : i + win]
            if [ln.strip() for ln in window] != s_strip:
                continue
            deltas: set[int] = set()
            indent_chars: set[str] = set()
            consistent = True
            for o_ln, s_ln in zip(window, s_lines):
                if not s_ln.strip():
                    continue
                o_ws = _leading_ws(o_ln)
                s_ws = _leading_ws(s_ln)
                if ("\t" in o_ws) != ("\t" in s_ws) and (o_ws and s_ws):
                    consistent = False
                    break
                deltas.add(len(o_ws) - len(s_ws))
                if o_ws:
                    indent_chars.add(o_ws[0])
            if consistent and len(deltas) == 1:
                delta_val = next(iter(deltas))
                ich = next(iter(indent_chars)) if indent_chars else " "
                shift_matches.append((i, delta_val, ich))
        idx_list = [m[0] for m in shift_matches]
        idx, amb = _disambiguate_matches(idx_list, hunk.old_start_hint)
        if idx is not None:
            _, delta_val, ich = next(m for m in shift_matches if m[0] == idx)
            adj_r = _reindent_by_delta(r_lines, delta_val, ich)
            return (idx, idx + win, adj_r, "indent_shift"), ""
        if amb:
            return None, f"ambiguous_indent_shift({len(shift_matches)}_matches)"

    # Tier 4: Whitespace-normalized unique match (non-trivial distinctive anchors only)
    if len(non_empty_s) >= 2 or non_empty_chars >= 24:
        s_norm = [_norm_ws_line(ln) for ln in s_lines]
        norm_matches = [
            i
            for i in range(n_orig - win + 1)
            if [_norm_ws_line(ln) for ln in orig_lines[i : i + win]] == s_norm
        ]
        idx, amb = _disambiguate_matches(norm_matches, hunk.old_start_hint)
        if idx is not None:
            adj_r = _reindent_replace_against_orig(r_lines, s_lines, orig_lines[idx : idx + win])
            return (idx, idx + win, adj_r, "stripped_unique"), ""
        if amb:
            return None, f"ambiguous_stripped({len(norm_matches)}_matches)"

    # Tier 5: Single-line exact unique substring match (expanded safely to full enclosing line)
    if win == 1 and len(s_lines[0].strip()) >= 8:
        needle = s_lines[0]
        repl_sub = r_lines[0] if len(r_lines) == 1 else ("\n".join(r_lines) if r_lines else "")
        sub_hits = [i for i, ln in enumerate(orig_lines) if needle in ln]
        if len(sub_hits) == 1 and orig_lines[sub_hits[0]].count(needle) == 1:
            line_i = sub_hits[0]
            new_line = orig_lines[line_i].replace(needle, repl_sub, 1)
            return (line_i, line_i + 1, tuple(new_line.split("\n")), "inline_substring"), ""
        if len(sub_hits) > 1 or (len(sub_hits) == 1 and orig_lines[sub_hits[0]].count(needle) > 1):
            return None, f"ambiguous_inline_substring({len(sub_hits)}_lines)"

    return None, "anchor_not_found"


def _resolve_target_file(
    hunk: PatchHunk,
    sources: dict[str, EmbeddedSource],
    *,
    strict_exact: bool = False,
) -> tuple[str | None, str]:
    """Resolve which file in `sources` a hunk targets, rejecting cross-file ambiguity."""
    if not sources:
        return None, "no_base_sources"

    req = _normalize_path(hunk.file_path)
    if req:
        if req in sources:
            return req, ""
        base_matches = [p for p in sources if Path(p).name == Path(req).name]
        if len(base_matches) == 1:
            return base_matches[0], ""
        if len(base_matches) > 1:
            return None, f"ambiguous_file_path:{req}"
        if len(sources) == 1:
            only_src = next(iter(sources.values()))
            if not only_src.explicit_path:
                return only_src.path, ""
        return None, f"unknown_file_path:{req}"

    if len(sources) == 1:
        return next(iter(sources.keys())), ""

    matched_files: list[str] = []
    for path, src in sources.items():
        loc, _ = _locate_hunk_in_lines(src.content.split("\n"), hunk, strict_exact=strict_exact)
        if loc is not None:
            matched_files.append(path)
    if len(matched_files) == 1:
        return matched_files[0], ""
    if len(matched_files) > 1:
        return None, f"ambiguous_across_files:{','.join(matched_files)}"
    return None, "file_not_matched"


def repair_patch_anchors(
    base_sources: dict[str, EmbeddedSource] | dict[str, str],
    hunks: list[PatchHunk],
    *,
    strict_exact: bool = False,
) -> tuple[list[ResolvedHunk], list[str], dict[str, int]]:
    """Resolve and conservatively repair hunk anchors against untouched base_sources.

    Returns (resolved_hunks, failure_reasons, stats_dict).
    """
    sources = _coerce_sources(base_sources)
    resolved: list[ResolvedHunk] = []
    failures: list[str] = []
    stats = {"applied": 0, "failed": 0, "repaired": 0, "ambiguous": 0, "noop": 0}

    for hunk in hunks:
        target_path, ferr = _resolve_target_file(hunk, sources, strict_exact=strict_exact)
        if target_path is None:
            stats["failed"] += 1
            if "ambiguous" in ferr:
                stats["ambiguous"] += 1
            failures.append(f"hunk[{hunk.hunk_index}]: {ferr}")
            continue

        orig_lines = sources[target_path].content.split("\n")
        loc, lerr = _locate_hunk_in_lines(orig_lines, hunk, strict_exact=strict_exact)
        if loc is None:
            stats["failed"] += 1
            if "ambiguous" in lerr:
                stats["ambiguous"] += 1
            failures.append(f"hunk[{hunk.hunk_index}] ({target_path}): {lerr}")
            continue

        start_l, end_l, adj_r_lines, mode = loc
        v_search = "\n".join(orig_lines[start_l:end_l])
        v_replace = "\n".join(adj_r_lines)
        is_noop = tuple(orig_lines[start_l:end_l]) == adj_r_lines
        if mode != "exact":
            stats["repaired"] += 1
        if is_noop:
            stats["noop"] += 1
        stats["applied"] += 1
        resolved.append(
            ResolvedHunk(
                file_path=target_path,
                start_line=start_l,
                end_line=end_l,
                verbatim_search=v_search,
                verbatim_replace=v_replace,
                repair_mode=mode,
                is_noop=is_noop,
                replace_lines=adj_r_lines,
            )
        )

    return resolved, failures, stats


def _spans_overlap(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    if a_start == a_end and b_start == b_end:
        return a_start == b_start
    if a_start == a_end:
        return b_start < a_start < b_end
    if b_start == b_end:
        return a_start < b_start < a_end
    return a_start < b_end and b_start < a_end


def _splice_disjoint_hunks_on_file(orig_text: str, hunks: list[ResolvedHunk]) -> str:
    """Apply non-overlapping original-file-anchored hunks in reverse line order."""
    lines = orig_text.split("\n")
    for h in sorted(hunks, key=lambda x: (x.start_line, x.end_line), reverse=True):
        lines[h.start_line : h.end_line] = list(h.replace_lines)
    return "\n".join(lines)


def apply_patch_candidate(
    base_sources: dict[str, EmbeddedSource] | dict[str, str],
    patch_text: str,
    *,
    strict_exact: bool = False,
    preferred_format: str = "auto",
    node_bin: str | None = None,
    check_hygiene: bool = True,
) -> PatchApplicationResult:
    """Parse, repair (conservatively), apply, and syntax/hygiene-check a candidate patch."""
    sources = _coerce_sources(base_sources)
    patched = {p: s.content for p, s in sources.items()}
    sr_hunks, sr_malformed = parse_search_replace_blocks_with_diagnostics(patch_text)
    ud_hunks = parse_unified_diff(patch_text)
    if preferred_format == "unified_diff":
        hunks = ud_hunks if ud_hunks else sr_hunks
        malformed_markers = 0 if ud_hunks else sr_malformed
    elif preferred_format == "search_replace":
        hunks = sr_hunks if sr_hunks else ud_hunks
        malformed_markers = sr_malformed if (sr_hunks or not ud_hunks) else 0
    else:
        if sr_hunks and not ud_hunks:
            hunks, malformed_markers = sr_hunks, sr_malformed
        elif ud_hunks and not sr_hunks:
            hunks, malformed_markers = ud_hunks, 0
        elif len(sr_hunks) >= len(ud_hunks):
            hunks, malformed_markers = sr_hunks, sr_malformed
        else:
            hunks, malformed_markers = ud_hunks, 0

    if not hunks:
        return PatchApplicationResult(
            raw_patch=patch_text,
            patched_sources=patched,
            failed_hunks=1,
            malformed_markers=malformed_markers,
            failed_reasons=["no_patch_hunks_found"],
            syntax_ok=False,
            is_noop_patch=True,
        )

    resolved, failures, stats = repair_patch_anchors(sources, hunks, strict_exact=strict_exact)

    by_file: dict[str, list[ResolvedHunk]] = {}
    for rh in resolved:
        by_file.setdefault(rh.file_path, []).append(rh)

    has_internal_overlap = False
    for path, f_hunks in by_file.items():
        ordered = sorted(f_hunks, key=lambda x: (x.start_line, x.end_line))
        for a, b in zip(ordered, ordered[1:]):
            if _spans_overlap(a.start_line, a.end_line, b.start_line, b.end_line):
                if not (a.start_line == b.start_line and a.end_line == b.end_line and a.replace_lines == b.replace_lines):
                    has_internal_overlap = True
                    break

    if not has_internal_overlap and stats["failed"] == 0:
        for path, f_hunks in by_file.items():
            dedup: list[ResolvedHunk] = []
            seen_keys: set[tuple[int, int, tuple[str, ...]]] = set()
            for fh in f_hunks:
                k = (fh.start_line, fh.end_line, fh.replace_lines)
                if k not in seen_keys:
                    seen_keys.add(k)
                    dedup.append(fh)
            patched[path] = _splice_disjoint_hunks_on_file(sources[path].content, dedup)
    else:
        working = {p: s.content.split("\n") for p, s in sources.items()}
        seq_resolved: list[ResolvedHunk] = []
        seq_failures: list[str] = []
        seq_stats = {"applied": 0, "failed": 0, "repaired": 0, "ambiguous": 0, "noop": 0}
        for hunk in hunks:
            cur_sources = {
                p: EmbeddedSource(p, "\n".join(wlines), sources[p].language, sources[p].explicit_path)
                for p, wlines in working.items()
            }
            target_path, ferr = _resolve_target_file(hunk, cur_sources, strict_exact=strict_exact)
            if target_path is None:
                seq_stats["failed"] += 1
                if "ambiguous" in ferr:
                    seq_stats["ambiguous"] += 1
                seq_failures.append(f"hunk[{hunk.hunk_index}]: {ferr}")
                continue
            wlines = working[target_path]
            loc, lerr = _locate_hunk_in_lines(wlines, hunk, strict_exact=strict_exact)
            if loc is None:
                seq_stats["failed"] += 1
                if "ambiguous" in lerr:
                    seq_stats["ambiguous"] += 1
                seq_failures.append(f"hunk[{hunk.hunk_index}] ({target_path}): {lerr}")
                continue
            s_i, e_i, adj_r, mode = loc
            v_search = "\n".join(wlines[s_i:e_i])
            v_replace = "\n".join(adj_r)
            is_noop = tuple(wlines[s_i:e_i]) == adj_r
            wlines[s_i:e_i] = list(adj_r)
            if mode != "exact":
                seq_stats["repaired"] += 1
            if is_noop:
                seq_stats["noop"] += 1
            seq_stats["applied"] += 1
            seq_resolved.append(
                ResolvedHunk(
                    file_path=target_path,
                    start_line=s_i,
                    end_line=e_i,
                    verbatim_search=v_search,
                    verbatim_replace=v_replace,
                    repair_mode=mode,
                    is_noop=is_noop,
                    replace_lines=adj_r,
                )
            )
        patched = {p: "\n".join(wlines) for p, wlines in working.items()}
        resolved, failures, stats = seq_resolved, seq_failures, seq_stats

    changed_files = [p for p in sources if patched[p] != sources[p].content]
    is_noop_patch = len(changed_files) == 0

    syntax_ok = True
    syntax_errors: list[str] = []
    hygiene_issues: list[str] = []
    has_fatal_hygiene = False

    for path in changed_files:
        lang = sources[path].language
        new_src = patched[path]
        if lang == "python":
            ok_py, err_py = _check_python_syntax_strict(new_src)
            if not ok_py:
                syntax_ok = False
                syntax_errors.append(f"{path}: {err_py}")
            elif check_hygiene and _verify_guards is not None:
                iss = _verify_guards.check_python_hygiene(new_src)
                if iss:
                    hygiene_issues.extend(f"{path}: {x}" for x in iss)
                    if _verify_guards.has_fatal_python_hygiene(iss):
                        has_fatal_hygiene = True
        elif lang == "js":
            ok_js, err_js = _check_js_syntax(new_src, node_bin=node_bin)
            if not ok_js:
                syntax_ok = False
                syntax_errors.append(f"{path}: {err_js}")
        elif lang == "json":
            try:
                json.loads(new_src)
            except Exception as exc:
                syntax_ok = False
                syntax_errors.append(f"{path}: JSONError: {exc}")

    return PatchApplicationResult(
        raw_patch=patch_text,
        patched_sources=patched,
        resolved_hunks=resolved,
        applied_hunks=stats["applied"],
        failed_hunks=stats["failed"],
        repaired_hunks=stats["repaired"],
        ambiguous_hunks=stats["ambiguous"],
        noop_hunks=stats["noop"],
        malformed_markers=malformed_markers,
        failed_reasons=failures,
        syntax_ok=syntax_ok,
        syntax_errors=syntax_errors,
        hygiene_issues=hygiene_issues,
        has_fatal_hygiene=has_fatal_hygiene,
        changed_files=changed_files,
        is_noop_patch=is_noop_patch,
    )


# ---------------------------------------------------------------------------
# 4. Single-File & Multi-File Sandbox Harness Builder
# ---------------------------------------------------------------------------

def _module_name_from_path(path: str) -> str:
    norm = _normalize_path(path)
    if norm.endswith(".py"):
        norm = norm[:-3]
    parts = [re.sub(r"[^A-Za-z0-9_]", "_", seg) for seg in norm.split("/") if seg]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) or "module"


def _build_multifile_python_harness(
    sources: dict[str, EmbeddedSource],
    test_suite: str,
    sentinel: str,
) -> str:
    """Build a self-contained single-script virtual-module loader safe under macOS Seatbelt (-I -B -S)."""
    py_items = [(p, s.content) for p, s in sources.items() if s.language == "python"]
    mod_map: dict[str, tuple[str, str]] = {}
    stem_counts: Counter[str] = Counter()
    ordered_names: list[str] = []

    for path, content in py_items:
        mname = _module_name_from_path(path)
        mod_map[mname] = (path, content)
        ordered_names.append(mname)
        stem_counts[mname.rsplit(".", 1)[-1]] += 1

    aliases: dict[str, str] = {}
    for mname in ordered_names:
        leaf = mname.rsplit(".", 1)[-1]
        if "." in mname and stem_counts[leaf] == 1 and leaf not in mod_map:
            aliases[leaf] = mname

    packages: set[str] = set()
    for mname in ordered_names:
        parts = mname.split(".")
        for k in range(1, len(parts)):
            pkg = ".".join(parts[:k])
            if pkg not in mod_map:
                packages.add(pkg)

    payload_json = json.dumps(
        {
            "modules": {k: [v[0], v[1]] for k, v in mod_map.items()},
            "aliases": aliases,
            "packages": sorted(packages),
            "order": ordered_names,
        },
        ensure_ascii=False,
    )

    bootstrap = f"""import importlib.abc, importlib.machinery, json, sys, types

_APEX_PAYLOAD = json.loads({payload_json!r})
_APEX_MODS = _APEX_PAYLOAD["modules"]
_APEX_ALIASES = _APEX_PAYLOAD["aliases"]
_APEX_PKGS = set(_APEX_PAYLOAD["packages"])
_APEX_ORDER = _APEX_PAYLOAD["order"]
_APEX_LOADED = {{}}

class _ApexVirtLoader(importlib.abc.Loader):
    def __init__(self, canonical, is_pkg=False):
        self.canonical = canonical
        self.is_pkg = is_pkg

    def create_module(self, spec):
        if self.canonical in _APEX_LOADED:
            return _APEX_LOADED[self.canonical]
        mod = types.ModuleType(self.canonical)
        mod.__package__ = self.canonical if self.is_pkg else self.canonical.rpartition(".")[0]
        if self.is_pkg:
            mod.__path__ = []
        else:
            mod.__file__ = _APEX_MODS[self.canonical][0]
        _APEX_LOADED[self.canonical] = mod
        return mod

    def exec_module(self, module):
        sys.modules[self.canonical] = module
        for alias_k, alias_v in _APEX_ALIASES.items():
            if alias_v == self.canonical:
                sys.modules[alias_k] = module
        if self.is_pkg or getattr(module, "_apex_exec_done", False):
            return
        module._apex_exec_done = True
        fname, code_str = _APEX_MODS[self.canonical]
        exec(compile(code_str, fname, "exec"), module.__dict__)

class _ApexVirtFinder(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        canonical = _APEX_ALIASES.get(fullname, fullname)
        if canonical in _APEX_MODS:
            return importlib.machinery.ModuleSpec(fullname, _ApexVirtLoader(canonical, False))
        if canonical in _APEX_PKGS:
            return importlib.machinery.ModuleSpec(fullname, _ApexVirtLoader(canonical, True), is_package=True)
        return None

sys.meta_path.insert(0, _ApexVirtFinder())

import importlib
_apex_loaded_objs = []
for _m in _APEX_ORDER:
    _mod = importlib.import_module(_m)
    _apex_loaded_objs.append(_mod)

for _mod in _apex_loaded_objs:
    for _k, _v in _mod.__dict__.items():
        if not _k.startswith("__") and _k not in ("importlib", "json", "sys", "types"):
            globals()[_k] = _v
"""
    tail = (test_suite + "\n" if test_suite.strip() else "") + f"print({sentinel!r})\n"
    return bootstrap + "\n" + tail


def _build_multifile_js_harness(
    sources: dict[str, EmbeddedSource],
    test_suite: str,
    sentinel: str,
) -> str:
    js_items = {p: s.content for p, s in sources.items() if s.language == "js"}
    payload_json = json.dumps(js_items, ensure_ascii=False)
    bootstrap = f"""const _apexFiles = JSON.parse({payload_json!r});
const _apexCache = Object.create(null);
const _nodeRequire = require;
function _resolveVirt(id) {{
  const cleaned = String(id).replace(/^\\.\\//, '');
  const cands = [id, cleaned, cleaned + '.js', cleaned + '.cjs', cleaned + '.mjs'];
  for (const c of cands) {{
    if (Object.prototype.hasOwnProperty.call(_apexFiles, c)) return c;
  }}
  const base = cleaned.split('/').pop();
  const baseMatches = Object.keys(_apexFiles).filter(k => k.split('/').pop() === base || k.split('/').pop() === base + '.js');
  if (baseMatches.length === 1) return baseMatches[0];
  return null;
}}
function _apexRequire(id) {{
  const target = _resolveVirt(id);
  if (!target) return _nodeRequire(id);
  if (_apexCache[target]) return _apexCache[target].exports;
  const mod = {{ exports: {{}} }};
  _apexCache[target] = mod;
  const fn = new Function('exports', 'require', 'module', '__filename', '__dirname', _apexFiles[target]);
  fn(mod.exports, _apexRequire, mod, target, '.');
  return mod.exports;
}}
for (const fname of Object.keys(_apexFiles)) {{
  const ex = _apexRequire(fname);
  if (ex && typeof ex === 'object') {{
    for (const [k, v] of Object.entries(ex)) {{
      if (!(k in globalThis)) globalThis[k] = v;
    }}
  }}
}}
const require = _apexRequire;
"""
    return bootstrap + "\n" + (test_suite + "\n" if test_suite.strip() else "") + f"console.log({sentinel!r});\n"


def build_sandbox_harness_source(
    sources: dict[str, EmbeddedSource] | dict[str, str],
    test_suite: str,
    *,
    language: str = "python",
    sentinel: str = "APEX_PATCH_TEST_OK",
) -> str:
    """Build executable single-file or multi-file sandbox source for `apex_sandbox.execute`."""
    coerced = _coerce_sources(sources)
    if language == "js":
        js_sources = {p: s for p, s in coerced.items() if s.language == "js"}
        if len(js_sources) <= 1:
            only_src = next(iter(js_sources.values())).content if js_sources else ""
            return only_src + "\n\n" + test_suite + f"\nconsole.log({sentinel!r});\n"
        return _build_multifile_js_harness(js_sources, test_suite, sentinel)

    py_sources = {p: s for p, s in coerced.items() if s.language == "python"}
    if len(py_sources) <= 1:
        only_src = next(iter(py_sources.values())).content if py_sources else ""
        return only_src + "\n\n" + test_suite + f"\nprint({sentinel!r})\n"
    return _build_multifile_python_harness(py_sources, test_suite, sentinel)


# ---------------------------------------------------------------------------
# 5. Executable Differential Scoring & Disjoint Hunk Composition
# ---------------------------------------------------------------------------

def _split_python_patch_suite_safe(suite: str) -> list[str]:
    """Split a Python test suite safely without breaking stateful OOP assert sequences.

    - If the suite defines multiple top-level `def test_*():` functions, split into one
      independent executable snippet per test function (preserving shared imports/helpers).
    - Otherwise delegate to `split_python_test_suite` ONLY when earlier `assert` statements
      do not invoke object methods (like `assert obj.deposit(25) == 25`) that mutate state
      read by subsequent asserts.
    """
    if not suite or not suite.strip():
        return []
    try:
        tree = ast.parse(suite)
    except SyntaxError:
        return []

    test_defs = [
        nd for nd in tree.body
        if isinstance(nd, ast.FunctionDef) and nd.name.startswith("test_") and not nd.args.args
    ]
    if len(test_defs) >= 2:
        shared_parts: list[str] = []
        for nd in tree.body:
            if nd in test_defs:
                continue
            if isinstance(nd, (ast.Import, ast.ImportFrom, ast.FunctionDef, ast.ClassDef, ast.Assign, ast.AnnAssign)):
                seg = ast.get_source_segment(suite, nd)
                if seg:
                    shared_parts.append(seg)
        prefix = "\n".join(shared_parts)
        pieces: list[str] = []
        for td in test_defs:
            seg = ast.get_source_segment(suite, td)
            if seg:
                body_code = (prefix + "\n\n" + seg + f"\n{td.name}()") if prefix else (seg + f"\n{td.name}()")
                pieces.append(body_code)
        if pieces:
            return pieces

    assert_nodes = [nd for nd in tree.body if isinstance(nd, ast.Assert)]
    if len(assert_nodes) >= 2:
        # Guard against splitting stateful method calls inside earlier asserts (e.g. `assert obj.mut() == ...`)
        for a_nd in assert_nodes[:-1]:
            for sub in ast.walk(a_nd.test):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    return [suite]
        return split_python_test_suite(suite)
    return [suite]


def _expand_test_suites(
    raw_suites: list[str],
    *,
    language: str,
    suite_families: list[str] | None = None,
    trusted_suites: set[str] | None = None,
    max_suites: int = 24,
) -> tuple[list[str], list[bool], list[str]]:
    """Normalize, safely split Python suites, syntax-filter, and deduplicate."""
    trusted = trusted_suites or set()
    expanded: list[str] = []
    is_trusted: list[bool] = []
    out_fams: list[str] = []
    seen: set[str] = set()

    for idx, raw in enumerate(raw_suites):
        if not raw or not raw.strip():
            continue
        txt = extract_code_block(raw, "js" if language == "js" else "python").strip()
        if not txt:
            continue
        src_is_trusted = raw in trusted or txt in trusted
        fam = suite_families[idx] if (suite_families and idx < len(suite_families)) else "primary"
        if language == "python":
            ok_py, _ = _check_python_syntax_strict(txt)
            if not ok_py:
                continue
            pieces = _split_python_patch_suite_safe(txt)
        else:
            pieces = [txt]
        for piece in pieces:
            p_clean = piece.strip()
            if not p_clean or p_clean in seen:
                continue
            seen.add(p_clean)
            expanded.append(p_clean)
            is_trusted.append(src_is_trusted)
            out_fams.append(fam)
            if len(expanded) >= max_suites:
                return expanded, is_trusted, out_fams
    return expanded, is_trusted, out_fams


async def _default_sandbox_run(
    source_code: str,
    *,
    node: str | None,
    timeout: float,
    sentinel: str,
) -> tuple[bool, str]:
    proc = await asyncio.to_thread(apex_sandbox.execute, source_code, node=node, timeout=timeout)
    ok = proc.returncode == 0 and proc.stdout.rstrip().endswith(sentinel)
    err = proc.stderr if not ok else ""
    return ok, err


def _compute_candidate_score(
    candidate_index: int,
    label: str,
    family: str,
    app: PatchApplicationResult,
    loads_ok: bool,
    load_err: str,
    vec: tuple[bool, ...],
    errs: tuple[str, ...],
    bug_catcher_flags: list[bool],
    suite_weights: list[float] | None = None,
    composed_from: tuple[int, ...] = (),
) -> ExecutablePatchScore:
    weights = suite_weights if (suite_weights and len(suite_weights) == len(vec)) else [1.0] * len(vec)
    bug_kills = 0
    reg_passes = 0
    regressions = 0
    weighted = 0.0

    for ok, is_bc, w in zip(vec, bug_catcher_flags, weights):
        if is_bc:
            if ok:
                bug_kills += 1
                weighted += 3.0 * w
        else:
            if ok:
                reg_passes += 1
                weighted += 1.0 * w
            else:
                regressions += 1
                weighted -= 4.0 * w

    weighted -= 2.0 * app.failed_hunks
    weighted -= 1.5 * app.malformed_markers
    if app.is_noop_patch:
        weighted -= 1.5
    if app.ambiguous_hunks > 0:
        weighted -= 0.25 * app.ambiguous_hunks

    clean_apply = app.failed_hunks == 0 and app.malformed_markers == 0 and app.applied_hunks > 0
    total_passes = bug_kills + reg_passes
    # Rank executable differential score & bug-kills BEFORE clean_apply so a 5-bug fix with 1 dead hunk
    # beats a 1-hunk partial patch (and zero-mangle output formatting emits 0 dead hunks!).
    rank_tuple = (
        bool(app.syntax_ok),
        bool(loads_ok),
        not bool(app.is_noop_patch),
        not bool(app.has_fatal_hygiene),
        round(weighted, 4),
        bug_kills,
        -regressions,
        bool(clean_apply),
        total_passes,
        -app.failed_hunks,
        -app.malformed_markers,
        min(app.applied_hunks, 8),
        -app.repaired_hunks,
    )
    return ExecutablePatchScore(
        candidate_index=candidate_index,
        label=label,
        family=family,
        application=app,
        module_loads_ok=loads_ok,
        module_load_error=load_err,
        suite_vector=vec,
        suite_errors=errs,
        bug_kills=bug_kills,
        regression_passes=reg_passes,
        regressions=regressions,
        total_passes=total_passes,
        weighted_score=round(weighted, 4),
        rank_tuple=rank_tuple,
        composed_from=composed_from,
    )


async def _eval_sources_on_suites(
    sources: dict[str, EmbeddedSource],
    suites: list[str],
    *,
    language: str,
    node: str | None,
    timeout: float,
    sentinel: str,
    gate: asyncio.Semaphore,
    runner: Callable[..., Awaitable[tuple[bool, str]]],
) -> tuple[bool, str, tuple[bool, ...], tuple[str, ...]]:
    exec_node = node if language == "js" else None

    async def _run_one(suite: str) -> tuple[bool, str]:
        harness = build_sandbox_harness_source(sources, suite, language=language, sentinel=sentinel)
        async with gate:
            return await runner(harness, node=exec_node, timeout=timeout, sentinel=sentinel)

    all_res = await asyncio.gather(*(_run_one(s) for s in ["", *suites]))
    loads_ok, load_err = all_res[0]
    vec = tuple(ok for ok, _ in all_res[1:])
    errs = tuple(_summarize_sandbox_error(err) for _, err in all_res[1:])
    return loads_ok, _summarize_sandbox_error(load_err), vec, errs


async def score_patch_candidates_executable(
    base_sources: dict[str, EmbeddedSource] | dict[str, str],
    raw_patches: list[str],
    test_suites: list[str],
    *,
    candidate_labels: list[str] | None = None,
    candidate_families: list[str] | None = None,
    suite_families: list[str] | None = None,
    trusted_suites: set[str] | None = None,
    preferred_format: str = "auto",
    node_bin: str | None = None,
    timeout: float = 5.0,
    max_suites: int = 24,
    enable_composition: bool = True,
    spec: PatchRequestSpec | None = None,
    sandbox_runner: Callable[..., Awaitable[tuple[bool, str]]] | None = None,
) -> PatchSwarmEvaluation:
    """Apply, syntax-check, differentially sandbox-score, and compose surgical patch candidates."""
    sources = _coerce_sources(base_sources)
    primary_lang = (
        "js"
        if sources and all(s.language == "js" for s in sources.values())
        else "python"
    )
    nb = (node_bin if node_bin is not None else resolve_node_bin()) if primary_lang == "js" else None
    runner = sandbox_runner or _default_sandbox_run
    sentinel = "APEX_PATCH_TEST_OK"
    gate = asyncio.Semaphore(4)

    apps = [
        apply_patch_candidate(
            sources,
            ptxt,
            preferred_format=preferred_format,
            node_bin=nb,
            check_hygiene=(primary_lang == "python"),
        )
        for ptxt in raw_patches
    ]

    labels = [
        candidate_labels[i] if (candidate_labels and i < len(candidate_labels)) else f"cand_{i}"
        for i in range(len(raw_patches))
    ]
    families = [
        (
            candidate_families[i]
            if (candidate_families and i < len(candidate_families))
            else "primary"
        )
        for i in range(len(raw_patches))
    ]

    expanded_suites, expanded_trusted, expanded_fams = _expand_test_suites(
        test_suites,
        language=primary_lang,
        suite_families=suite_families,
        trusted_suites=trusted_suites,
        max_suites=max_suites,
    )

    can_exec = bool(sources) and (primary_lang == "python" or nb is not None)
    if can_exec and expanded_suites:
        _, _, raw_base_vec, raw_base_errs = await _eval_sources_on_suites(
            sources,
            expanded_suites,
            language=primary_lang,
            node=nb,
            timeout=timeout,
            sentinel=sentinel,
            gate=gate,
            runner=runner,
        )
        valid_s_idx = [
            j
            for j in range(len(expanded_suites))
            if "SyntaxError" not in (raw_base_errs[j] or "")
        ]
        suites_pre = [expanded_suites[j] for j in valid_s_idx]
        trusted_pre = [expanded_trusted[j] for j in valid_s_idx]
        fams_pre = [expanded_fams[j] for j in valid_s_idx]
        base_vec_pre = tuple(raw_base_vec[j] for j in valid_s_idx)
    else:
        suites_pre = []
        trusted_pre = []
        fams_pre = []
        base_vec_pre = ()

    cand_evals: list[tuple[bool, str, tuple[bool, ...], tuple[str, ...]]] = []

    async def _eval_cand(app: PatchApplicationResult) -> tuple[bool, str, tuple[bool, ...], tuple[str, ...]]:
        if not can_exec or not app.syntax_ok or app.applied_hunks == 0:
            return (
                False,
                (app.syntax_errors[0] if app.syntax_errors else "not_applied"),
                tuple(False for _ in suites_pre),
                tuple("" for _ in suites_pre),
            )
        cand_sources = {
            p: EmbeddedSource(p, app.patched_sources[p], sources[p].language, sources[p].explicit_path)
            for p in sources
        }
        return await _eval_sources_on_suites(
            cand_sources,
            suites_pre,
            language=primary_lang,
            node=nb,
            timeout=timeout,
            sentinel=sentinel,
            gate=gate,
            runner=runner,
        )

    if apps:
        cand_evals = list(await asyncio.gather(*(_eval_cand(a) for a in apps)))

    loading_vecs = [ev[2] for a, ev in zip(apps, cand_evals) if a.syntax_ok and ev[0]]
    if suites_pre and loading_vecs:
        keep_idx = [
            j
            for j in range(len(suites_pre))
            if trusted_pre[j] or base_vec_pre[j] or any(v[j] for v in loading_vecs)
        ]
    else:
        keep_idx = list(range(len(suites_pre)))

    kept_suites = [suites_pre[j] for j in keep_idx]
    kept_suite_fams = [fams_pre[j] for j in keep_idx] if fams_pre else []
    base_vec = tuple(base_vec_pre[j] for j in keep_idx)
    bug_catcher_flags = [not b for b in base_vec]

    suite_weights: list[float] | None = None
    if (
        _verify_guards is not None
        and kept_suites
        and suite_families
        and len(kept_suite_fams) == len(kept_suites)
        and len(set(families)) >= 2
        and len(set(kept_suite_fams)) >= 2
    ):
        pass_mat = [
            tuple(ev[2][j] for j in keep_idx)
            for a, ev in zip(apps, cand_evals)
            if a.syntax_ok and ev[0]
        ]
        c_fams = [fam for a, ev, fam in zip(apps, cand_evals, families) if a.syntax_ok and ev[0]]
        if pass_mat and len(set(c_fams)) >= 2:
            w_arr, _ = _verify_guards.v4v_suite_weights(pass_mat, c_fams, kept_suite_fams)
            if len(w_arr) == len(kept_suites):
                suite_weights = list(w_arr)

    scores: list[ExecutablePatchScore] = []
    for i, (app, ev) in enumerate(zip(apps, cand_evals)):
        loads_ok, load_err, full_vec, full_errs = ev
        vec = tuple(full_vec[j] for j in keep_idx)
        errs = tuple(full_errs[j] for j in keep_idx)
        scores.append(
            _compute_candidate_score(
                candidate_index=i,
                label=labels[i],
                family=families[i],
                app=app,
                loads_ok=loads_ok,
                load_err=load_err,
                vec=vec,
                errs=errs,
                bug_catcher_flags=bug_catcher_flags,
                suite_weights=suite_weights,
            )
        )

    scores.sort(key=lambda s: s.rank_tuple, reverse=True)

    composed_winner = False
    if enable_composition and can_exec and kept_suites and len(scores) >= 2:
        composed_list = await compose_disjoint_verified_patches(
            sources,
            scores,
            kept_suites,
            bug_catcher_flags,
            base_vector=base_vec,
            suite_weights=suite_weights,
            node_bin=nb,
            timeout=timeout,
            sandbox_runner=runner,
        )
        if composed_list:
            best_before = scores[0].rank_tuple if scores else ()
            scores.extend(composed_list)
            scores.sort(key=lambda s: s.rank_tuple, reverse=True)
            if scores and scores[0].composed_from and scores[0].rank_tuple > best_before:
                composed_winner = True

    best = scores[0] if scores else None

    tied_indices: list[int] = []
    if best is not None:
        tie_key = best.rank_tuple[:8]
        tied_indices = [s.candidate_index for s in scores if s.rank_tuple[:8] == tie_key]

    out_fmt_eff = (
        spec.output_format
        if (spec and spec.output_format in ("search_replace", "unified_diff"))
        else (preferred_format if preferred_format in ("search_replace", "unified_diff") else "search_replace")
    )
    formatted_output = ""
    if best is not None and best.application.applied_hunks > 0 and best.application.syntax_ok and not best.application.is_noop_patch:
        preserved = _maybe_preserve_verbatim_clean_patch(sources, best, out_fmt_eff)
        if preserved is not None:
            formatted_output = preserved
        else:
            formatted_output = format_verified_patch_output(
                sources,
                best.application.patched_sources,
                spec=spec,
                output_format=out_fmt_eff,
                strict_verify=True,
            )
    elif best is not None:
        raw_fb = strip_thinking_tags(best.application.raw_patch).strip()
        formatted_output = "" if _is_prompt_echo_or_garbage(raw_fb) else raw_fb

    return PatchSwarmEvaluation(
        scores=scores,
        best=best,
        formatted_output=formatted_output,
        kept_suites=kept_suites,
        bug_catcher_flags=bug_catcher_flags,
        base_vector=base_vec,
        composed_winner=composed_winner,
        tied_indices=tied_indices,
        diagnostics={
            "num_candidates": len(raw_patches),
            "num_valid_syntax": sum(1 for a in apps if a.syntax_ok and a.applied_hunks > 0),
            "num_kept_suites": len(kept_suites),
            "num_bug_catchers": sum(1 for f in bug_catcher_flags if f),
            "composed_winner": composed_winner,
        },
    )


# ---------------------------------------------------------------------------
# 6. Disjoint Hunk Extraction & Verified Cross-Lane Composition
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _FileEditOp:
    file_path: str
    start_line: int  # 0-based inclusive in original base file
    end_line: int  # 0-based exclusive in original base file
    new_lines: tuple[str, ...]


def _extract_minimal_file_ops(
    base_sources: dict[str, EmbeddedSource],
    patched_sources: dict[str, str],
) -> list[_FileEditOp]:
    """Extract exact non-overlapping edit spans (n=0 opcodes) against untouched base_sources."""
    ops: list[_FileEditOp] = []
    for path, src in base_sources.items():
        new_text = patched_sources.get(path, src.content)
        if new_text == src.content:
            continue
        orig_lines = src.content.split("\n")
        new_lines = new_text.split("\n")
        sm = difflib.SequenceMatcher(None, orig_lines, new_lines, autojunk=False)
        for tag, i1, i2, j1, j2 in sm.get_opcodes():
            if tag == "equal":
                continue
            ops.append(
                _FileEditOp(
                    file_path=path,
                    start_line=i1,
                    end_line=i2,
                    new_lines=tuple(new_lines[j1:j2]),
                )
            )
    return ops


def _ops_conflict(a: _FileEditOp, b: _FileEditOp) -> bool:
    if a.file_path != b.file_path:
        return False
    if a == b:
        return False
    return _spans_overlap(a.start_line, a.end_line, b.start_line, b.end_line)


def _merge_ops_safe(
    ops_a: list[_FileEditOp],
    ops_b: list[_FileEditOp],
    *,
    allow_disjoint_harvest_on_conflict: bool = True,
) -> tuple[list[_FileEditOp], int, int]:
    """Combine ops_a with non-conflicting ops from ops_b.

    Returns (merged_ops, added_from_b, conflicts_skipped).
    Conflicting/overlapping non-identical ops are NEVER blindly merged!
    """
    merged = list(ops_a)
    seen = set(ops_a)
    added = 0
    conflicts = 0
    for ob in ops_b:
        if ob in seen:
            continue
        if any(_ops_conflict(oa, ob) for oa in merged):
            conflicts += 1
            if not allow_disjoint_harvest_on_conflict:
                return [], 0, conflicts
            continue
        merged.append(ob)
        seen.add(ob)
        added += 1
    return merged, added, conflicts


def _materialize_ops(
    base_sources: dict[str, EmbeddedSource],
    ops: list[_FileEditOp],
    *,
    node_bin: str | None = None,
    check_hygiene: bool = True,
) -> PatchApplicationResult | None:
    """Apply a verified non-overlapping list of _FileEditOps onto base_sources and validate syntax."""
    by_file: dict[str, list[_FileEditOp]] = {}
    for op in ops:
        by_file.setdefault(op.file_path, []).append(op)

    patched = {p: s.content for p, s in base_sources.items()}
    resolved_hunks: list[ResolvedHunk] = []
    for path, f_ops in by_file.items():
        ordered = sorted(f_ops, key=lambda o: (o.start_line, o.end_line))
        for x, y in zip(ordered, ordered[1:]):
            if _ops_conflict(x, y):
                return None
        lines = base_sources[path].content.split("\n")
        for op in sorted(ordered, key=lambda o: (o.start_line, o.end_line), reverse=True):
            orig_seg = "\n".join(lines[op.start_line : op.end_line])
            lines[op.start_line : op.end_line] = list(op.new_lines)
            resolved_hunks.append(
                ResolvedHunk(
                    file_path=path,
                    start_line=op.start_line,
                    end_line=op.end_line,
                    verbatim_search=orig_seg,
                    verbatim_replace="\n".join(op.new_lines),
                    repair_mode="composed",
                    is_noop=False,
                    replace_lines=op.new_lines,
                )
            )
        patched[path] = "\n".join(lines)

    changed_files = [p for p in base_sources if patched[p] != base_sources[p].content]
    if not changed_files:
        return None

    syntax_ok = True
    syntax_errors: list[str] = []
    hygiene_issues: list[str] = []
    has_fatal_hygiene = False
    for path in changed_files:
        lang = base_sources[path].language
        if lang == "python":
            ok_py, err_py = _check_python_syntax_strict(patched[path])
            if not ok_py:
                syntax_ok = False
                syntax_errors.append(f"{path}: {err_py}")
            elif check_hygiene and _verify_guards is not None:
                iss = _verify_guards.check_python_hygiene(patched[path])
                if iss:
                    hygiene_issues.extend(f"{path}: {x}" for x in iss)
                    if _verify_guards.has_fatal_python_hygiene(iss):
                        has_fatal_hygiene = True
        elif lang == "js":
            ok_js, err_js = _check_js_syntax(patched[path], node_bin=node_bin)
            if not ok_js:
                syntax_ok = False
                syntax_errors.append(f"{path}: {err_js}")
        elif lang == "json":
            try:
                json.loads(patched[path])
            except Exception as exc:
                syntax_ok = False
                syntax_errors.append(f"{path}: JSONError: {exc}")

    return PatchApplicationResult(
        raw_patch="",
        patched_sources=patched,
        resolved_hunks=resolved_hunks,
        applied_hunks=len(resolved_hunks),
        failed_hunks=0,
        repaired_hunks=0,
        ambiguous_hunks=0,
        noop_hunks=0,
        syntax_ok=syntax_ok,
        syntax_errors=syntax_errors,
        hygiene_issues=hygiene_issues,
        has_fatal_hygiene=has_fatal_hygiene,
        changed_files=changed_files,
        is_noop_patch=False,
    )


async def compose_disjoint_verified_patches(
    base_sources: dict[str, EmbeddedSource] | dict[str, str],
    scores: list[ExecutablePatchScore],
    kept_suites: list[str],
    bug_catcher_flags: list[bool],
    *,
    base_vector: tuple[bool, ...] | None = None,
    suite_weights: list[float] | None = None,
    node_bin: str | None = None,
    timeout: float = 5.0,
    max_parents: int = 6,
    sandbox_runner: Callable[..., Awaitable[tuple[bool, str]]] | None = None,
) -> list[ExecutablePatchScore]:
    """Synthesize and sandbox-verify cross-lane / cross-family disjoint hunk unions.

    Strict invariants:
      - Conflicting/overlapping non-identical hunks are NEVER blindly merged.
      - Every candidate union must apply cleanly, pass syntax/AST checks, and pass
        the executable sandbox suite.
      - A union is accepted ONLY if it causes zero regressions relative to its base
        parent AND strictly beats ALL its contributing parents on weighted_score
        (and bug_kills/total_passes).
    """
    if not kept_suites or len(scores) < 2:
        return []

    sources = _coerce_sources(base_sources)
    primary_lang = (
        "js"
        if sources and all(s.language == "js" for s in sources.values())
        else "python"
    )
    nb = (node_bin if node_bin is not None else resolve_node_bin()) if primary_lang == "js" else None
    runner = sandbox_runner or _default_sandbox_run
    sentinel = "APEX_PATCH_TEST_OK"
    gate = asyncio.Semaphore(4)

    eligible = [
        s
        for s in scores
        if s.application.syntax_ok and s.module_loads_ok and not s.application.is_noop_patch
    ]
    if len(eligible) < 2:
        return []

    leader = eligible[0]
    if leader.suite_vector and all(leader.suite_vector):
        return []

    peers_all = eligible[1:]
    complementary = [
        p
        for p in peers_all
        if any(p_ok and not l_ok for p_ok, l_ok in zip(p.suite_vector, leader.suite_vector))
    ]
    selected_peers = complementary[: max_parents - 1]
    if not selected_peers:
        return []

    ops_cache: dict[int, list[_FileEditOp]] = {
        s.candidate_index: _extract_minimal_file_ops(sources, s.application.patched_sources)
        for s in [leader, *selected_peers]
    }
    seen_states: set[tuple[tuple[str, str], ...]] = {
        tuple(sorted(s.application.patched_sources.items())) for s in eligible
    }

    async def _evaluate_union_ops(
        ops: list[_FileEditOp],
        parent_scores: list[ExecutablePatchScore],
        label: str,
        next_idx: int,
    ) -> ExecutablePatchScore | None:
        app = _materialize_ops(sources, ops, node_bin=nb, check_hygiene=(primary_lang == "python"))
        if app is None or not app.syntax_ok or app.has_fatal_hygiene:
            return None
        state_key = tuple(sorted(app.patched_sources.items()))
        if state_key in seen_states:
            return None
        seen_states.add(state_key)

        cand_sources = {
            p: EmbeddedSource(p, app.patched_sources[p], sources[p].language, sources[p].explicit_path)
            for p in sources
        }
        loads_ok, load_err, vec, errs = await _eval_sources_on_suites(
            cand_sources,
            kept_suites,
            language=primary_lang,
            node=nb,
            timeout=timeout,
            sentinel=sentinel,
            gate=gate,
            runner=runner,
        )
        if not loads_ok:
            return None

        fam_set = sorted({p.family for p in parent_scores})
        comp_score = _compute_candidate_score(
            candidate_index=next_idx,
            label=label,
            family="+".join(fam_set),
            app=app,
            loads_ok=loads_ok,
            load_err=load_err,
            vec=vec,
            errs=errs,
            bug_catcher_flags=bug_catcher_flags,
            suite_weights=suite_weights,
            composed_from=tuple(
                dict.fromkeys(
                    idx
                    for p in parent_scores
                    for idx in (p.composed_from if p.composed_from else (p.candidate_index,))
                )
            ),
        )

        base_parent = parent_scores[0]
        if any(bp_ok and not u_ok for bp_ok, u_ok in zip(base_parent.suite_vector, vec)):
            return None
        if any(all(p.suite_vector[j] for p in parent_scores) and not vec[j] for j in range(len(vec))):
            return None
        max_parent_w = max(p.weighted_score for p in parent_scores)
        max_parent_bk = max(p.bug_kills for p in parent_scores)
        max_parent_tot = max(p.total_passes for p in parent_scores)
        if comp_score.weighted_score <= max_parent_w:
            return None
        if comp_score.bug_kills < max_parent_bk:
            return None
        if comp_score.bug_kills == max_parent_bk and comp_score.total_passes <= max_parent_tot:
            return None
        if comp_score.regressions > min(p.regressions for p in parent_scores):
            return None
        return comp_score

    accepted: list[ExecutablePatchScore] = []
    next_cand_idx = max(s.candidate_index for s in scores) + 1

    current_best = leader
    current_ops = list(ops_cache[leader.candidate_index])

    for peer in selected_peers:
        peer_ops = ops_cache[peer.candidate_index]
        merged_ab, added_b, conflicts_ab = _merge_ops_safe(
            current_ops, peer_ops, allow_disjoint_harvest_on_conflict=True
        )
        pair_winner: ExecutablePatchScore | None = None

        if added_b > 0:
            cand_ab = await _evaluate_union_ops(
                merged_ab,
                [current_best, peer],
                f"composed({current_best.label}+{peer.label})",
                next_cand_idx,
            )
            if cand_ab is not None:
                next_cand_idx += 1
                pair_winner = cand_ab

        if conflicts_ab > 0:
            merged_ba, added_a, _ = _merge_ops_safe(
                peer_ops, current_ops, allow_disjoint_harvest_on_conflict=True
            )
            if added_a > 0:
                cand_ba = await _evaluate_union_ops(
                    merged_ba,
                    [peer, current_best],
                    f"composed({peer.label}+{current_best.label})",
                    next_cand_idx,
                )
                if cand_ba is not None:
                    next_cand_idx += 1
                    if pair_winner is None or cand_ba.rank_tuple > pair_winner.rank_tuple:
                        pair_winner = cand_ba

        if pair_winner is None and added_b > 1:
            disjoint_only = [
                ob for ob in peer_ops if ob not in set(current_ops) and not any(_ops_conflict(oa, ob) for oa in current_ops)
            ]
            for single_op in disjoint_only[:6]:
                cand_single = await _evaluate_union_ops(
                    [*current_ops, single_op],
                    [current_best, peer],
                    f"composed_hunk({current_best.label}+{peer.label})",
                    next_cand_idx,
                )
                if cand_single is not None:
                    next_cand_idx += 1
                    accepted.append(cand_single)
                    current_best = cand_single
                    current_ops = _extract_minimal_file_ops(sources, cand_single.application.patched_sources)
                    if all(current_best.suite_vector):
                        return accepted

        if pair_winner is not None:
            accepted.append(pair_winner)
            current_best = pair_winner
            current_ops = _extract_minimal_file_ops(sources, pair_winner.application.patched_sources)
            if all(current_best.suite_vector):
                break

    return accepted


# ---------------------------------------------------------------------------
# 7. Zero-Mangle Verified Output Formatting
# ---------------------------------------------------------------------------

def _format_file_header(path: str, style: str) -> str:
    if style == "comment_file":
        return f"# File: {path}"
    if style == "markdown_path":
        return f"### {path}"
    return f"# === FILE: {path} ==="


def _build_unique_search_replace_blocks_for_file(
    orig_text: str,
    new_text: str,
    *,
    max_expand: int = 12,
) -> list[tuple[str, str]]:
    """Build minimal verbatim (search, replace) blocks guaranteed to match uniquely in `orig_text`."""
    orig_lines = orig_text.split("\n")
    new_lines = new_text.split("\n")
    sm = difflib.SequenceMatcher(None, orig_lines, new_lines, autojunk=False)
    groups = list(sm.get_grouped_opcodes(n=1))
    if not groups:
        return []

    spans: list[list[int]] = []
    for grp in groups:
        i1 = grp[0][1]
        i2 = grp[-1][2]
        j1 = grp[0][3]
        j2 = grp[-1][4]
        for _ in range(max_expand):
            s_str = "\n".join(orig_lines[i1:i2])
            if s_str and orig_text.count(s_str) == 1:
                break
            expanded = False
            if i1 > 0 and j1 > 0:
                i1 -= 1
                j1 -= 1
                expanded = True
            s_str = "\n".join(orig_lines[i1:i2])
            if s_str and orig_text.count(s_str) == 1:
                break
            if i2 < len(orig_lines) and j2 < len(new_lines):
                i2 += 1
                j2 += 1
                expanded = True
            if not expanded:
                break
        spans.append([i1, i2, j1, j2])

    merged_spans: list[list[int]] = []
    for sp in spans:
        if merged_spans and sp[0] <= merged_spans[-1][1]:
            merged_spans[-1][1] = max(merged_spans[-1][1], sp[1])
            merged_spans[-1][3] = max(merged_spans[-1][3], sp[3])
        else:
            merged_spans.append(sp)

    blocks: list[tuple[str, str]] = []
    for i1, i2, j1, j2 in merged_spans:
        blocks.append(("\n".join(orig_lines[i1:i2]), "\n".join(new_lines[j1:j2])))
    return blocks


def _maybe_preserve_verbatim_clean_patch(
    sources: dict[str, EmbeddedSource],
    score_entry: ExecutablePatchScore,
    output_format: str,
) -> str | None:
    """Preserve a non-composed winner's exact patch text when it is already spotless and verbatim."""
    if score_entry.composed_from:
        return None
    app = score_entry.application
    if (
        app.failed_hunks != 0
        or app.repaired_hunks != 0
        or app.malformed_markers != 0
        or app.ambiguous_hunks != 0
        or app.applied_hunks <= 0
        or not app.syntax_ok
        or app.is_noop_patch
    ):
        return None
    clean_raw = strip_thinking_tags(app.raw_patch or "").strip()
    if not clean_raw or "```" in clean_raw:
        return None
    if output_format == "search_replace":
        if re.search(r"<{6,}\s*SEARCH\s+SEARCH|>{6,}\s*REPLACE\s+REPLACE", clean_raw, re.I):
            return None
        first_ln = clean_raw.splitlines()[0].strip()
        last_ln = clean_raw.splitlines()[-1].strip()
        starts_ok = bool(
            re.match(r"^<{7}\s*SEARCH(?:\s*[: ]\s*\S+)?$", first_ln)
            or _match_file_header(first_ln) is not None
        )
        ends_ok = bool(re.match(r"^>{7}\s*REPLACE$", last_ln))
        if not (starts_ok and ends_ok):
            return None
        state = "OUTSIDE"
        for ln in clean_raw.splitlines():
            if state == "OUTSIDE":
                if not ln.strip() or _match_file_header(ln) is not None:
                    continue
                if re.match(r"^<{7}\s*SEARCH(?:\s*[: ]\s*\S+)?$", ln.strip()):
                    state = "IN_SEARCH"
                    continue
                return None
            elif state == "IN_SEARCH":
                if re.match(r"^={7}$", ln.strip()):
                    state = "IN_REPLACE"
            elif state == "IN_REPLACE":
                if re.match(r"^>{7}\s*REPLACE$", ln.strip()):
                    state = "OUTSIDE"
        if state != "OUTSIDE":
            return None
    elif output_format == "unified_diff":
        if not (clean_raw.startswith(("--- ", "diff --git ")) and "@@ " in clean_raw):
            return None
    else:
        return None

    rt = apply_patch_candidate(
        sources,
        clean_raw,
        strict_exact=True,
        preferred_format=output_format,
        check_hygiene=False,
    )
    if (
        rt.failed_hunks == 0
        and rt.repaired_hunks == 0
        and rt.malformed_markers == 0
        and rt.patched_sources == app.patched_sources
    ):
        return clean_raw
    return None


def format_verified_patch_output(
    base_sources: dict[str, EmbeddedSource] | dict[str, str],
    patched_sources: dict[str, str],
    *,
    spec: PatchRequestSpec | None = None,
    output_format: str | None = None,
    strict_verify: bool = True,
) -> str:
    """Emit exact, zero-mangle SEARCH/REPLACE blocks or canonical unified diff verified to apply 100% cleanly."""
    sources = _coerce_sources(base_sources)
    fmt = output_format or (spec.output_format if spec and spec.output_format != "unknown" else "search_replace")
    is_multi = len(sources) >= 2 or bool(spec and spec.multi_file)
    header_style = spec.file_header_style if (spec and spec.file_header_style != "none") else "equals_file"

    changed_paths = [p for p in sources if patched_sources.get(p, sources[p].content) != sources[p].content]
    if not changed_paths:
        return ""

    if fmt == "unified_diff":
        diff_chunks: list[str] = []
        for path in changed_paths:
            orig_lines = sources[path].content.split("\n")
            new_lines = patched_sources[path].split("\n")
            ud = list(
                difflib.unified_diff(
                    orig_lines,
                    new_lines,
                    fromfile=f"a/{path}",
                    tofile=f"b/{path}",
                    lineterm="",
                    n=3,
                )
            )
            if ud:
                diff_chunks.append("\n".join(ud))
        out = "\n".join(diff_chunks)
    else:
        parts: list[str] = []
        for path in changed_paths:
            blocks = _build_unique_search_replace_blocks_for_file(
                sources[path].content,
                patched_sources[path],
            )
            if not blocks:
                continue
            if is_multi:
                parts.append(_format_file_header(path, header_style))
            for s_txt, r_txt in blocks:
                parts.append(f"<<<<<<< SEARCH\n{s_txt}\n=======\n{r_txt}\n>>>>>>> REPLACE")
        out = "\n\n".join(parts)

    if strict_verify and out:
        rt = apply_patch_candidate(
            sources,
            out,
            strict_exact=True,
            preferred_format=fmt,
            check_hygiene=False,
        )
        if rt.failed_hunks != 0 or any(rt.patched_sources.get(p) != patched_sources.get(p, sources[p].content) for p in sources):
            if fmt == "unified_diff":
                return out
            fb_parts: list[str] = []
            for path in changed_paths:
                if is_multi:
                    fb_parts.append(_format_file_header(path, header_style))
                fb_parts.append(
                    f"<<<<<<< SEARCH\n{sources[path].content}\n=======\n{patched_sources[path]}\n>>>>>>> REPLACE"
                )
            return "\n\n".join(fb_parts)

    return out


# ---------------------------------------------------------------------------
# 8. High-Level Swarm Orchestrator (Hook for Swarm.patch)
# ---------------------------------------------------------------------------

def _is_prompt_echo_or_garbage(text: str) -> bool:
    """Detect prompt-echo artifacts (`<problem>...</problem>`) or empty responses."""
    if not text or not text.strip():
        return True
    low = text.lower()
    if "<problem>" in low or "</problem>" in low:
        return True
    clean = strip_thinking_tags(text).strip()
    return not clean


async def run_surgical_patch_swarm(
    swarm: Any,
    plans: list[str],
) -> str:
    """Drop-in executable surgical patch swarm orchestrator called from `Swarm.patch()`."""
    prompt = getattr(swarm.p, "prompt", "") or ""
    contract = getattr(swarm.p, "contract", "") or ""
    spec = detect_patch_request(prompt, contract)
    sources = extract_embedded_sources(prompt)

    out_fmt = spec.output_format if spec.output_format in ("search_replace", "unified_diff") else "search_replace"
    is_multi = len(sources) >= 2
    primary_lang = (
        "js"
        if sources and all(s.language == "js" for s in sources.values())
        else "python"
    )
    lang_name = "JavaScript" if primary_lang == "js" else "Python"

    # When unified_diff is requested AND we extracted the base source(s), instruct internal lanes to
    # emit exact SEARCH/REPLACE blocks (avoiding LLM line-number hand-counting token burn!) while still
    # parsing either SEARCH/REPLACE or unified_diff (`internal_parse_fmt="auto"`), then deterministically
    # emit the verified canonical unified diff via `difflib.unified_diff`!
    use_internal_sr_for_udiff = bool(out_fmt == "unified_diff" and sources)
    internal_parse_fmt = "auto" if use_internal_sr_for_udiff else out_fmt

    if use_internal_sr_for_udiff:
        if is_multi:
            fmt_instr = (
                "IMPORTANT: Even if <problem> asks for a unified diff, output ONLY exact verbatim SEARCH/REPLACE "
                "blocks preceded by `# === FILE: <path> ===` using `<<<<<<< SEARCH`, `=======`, and `>>>>>>> REPLACE` "
                "(do NOT hand-count @@ line numbers — the runtime deterministically converts your verified edits to an "
                "exact unified diff). No prose."
            )
        else:
            fmt_instr = (
                "IMPORTANT: Even if <problem> asks for a unified diff, output ONLY exact verbatim SEARCH/REPLACE "
                "blocks using `<<<<<<< SEARCH`, `=======`, and `>>>>>>> REPLACE` (do NOT hand-count @@ line numbers — "
                "the runtime deterministically converts your verified edits to an exact unified diff). No prose and no fences."
            )
    elif out_fmt == "unified_diff":
        fmt_instr = "Return ONLY a valid unified diff (`--- a/<file>`, `+++ b/<file>`, `@@ ... @@`). No prose."
    elif is_multi:
        fmt_instr = (
            "Return ONLY exact SEARCH/REPLACE blocks preceded by `# === FILE: <path> ===` for each modified file "
            "using `<<<<<<< SEARCH`, `=======`, and `>>>>>>> REPLACE`. No prose."
        )
    else:
        fmt_instr = (
            "Return ONLY exact verbatim SEARCH/REPLACE blocks using `<<<<<<< SEARCH`, `=======`, and `>>>>>>> REPLACE`. "
            "No prose and no markdown fences."
        )

    lanes = int(getattr(swarm, "lanes", 8) or 8)
    _eco48_patch = bool(getattr(swarm, "eco_4slot_cascade", False) and lanes < 8)
    _excl_swap = bool(getattr(swarm, "exclusive_swap", False))
    if _eco48_patch:
        n_patch = 3
        n_tests = 3 if sources else 0
    else:
        n_patch = min(8, max(4, lanes // 2))
        n_tests = min(8, max(5, lanes // 2)) if sources else 0
    ladder = (256, 512, 1024, 1536)
    safe_plans = plans or list(ANGLES)

    patch_jobs = [
        swarm.ask(
            "patch",
            f"Audit EVERY line of the code in <problem> thoroughly and fix ALL bugs (including complexity/performance "
            f"fast-forwarding if mentioned). {fmt_instr}\n"
            f"Plan: {safe_plans[i % len(safe_plans)]}\n"
            f"Check: {ANGLES[i % len(ANGLES)]}",
            6144,
            ladder[i % len(ladder)],
        )
        for i in range(n_patch)
    ]

    if is_multi:
        mod_list = ", ".join(sources.keys())
        test_target_desc = (
            f"The fixed files ({mod_list}) are already importable via standard imports and their public symbols are in scope."
        )
    else:
        test_target_desc = "The fixed module from <problem> is already loaded directly above your test snippet."

    assert_hint = "require('node:assert/strict')" if primary_lang == "js" else "independent top-level assert statements"
    test_foci = (
        "requirement #1 and exact inclusive/exclusive boundary conditions",
        "requirement #2 and atomicity / rollback / normalization / partial-mutation prevention",
        "requirement #3 and state transitions / boolean combinators / deletion / sentinel / ordering invariants",
        "requirement #4 and cleanup / long-horizon / multi-year / leap-day / performance & fast-termination edge cases",
        "requirement #5+ and lifecycle / retention / garbage-collection / boundary preservation",
        "cross-method or cross-file coupled invariants and adversarial edge inputs",
        "regression checks ensuring already-working normal paths stay intact",
        "corner cases: empty inputs, zero/negative values, repeated operations, ties",
    )
    prim_fam = _verify_guards.model_family_key(getattr(swarm, "model", "")) if _verify_guards else "primary"
    test_jobs = [
        swarm.ask(
            "blind_test",
            f"Write concise executable {lang_name} behavioral tests (under 45 lines) targeting {test_foci[i % len(test_foci)]} "
            f"from <problem>. {test_target_desc} Prefer assertions that FAIL on the buggy base code and PASS on a correct fix. "
            f"Use {assert_hint}. Extra angle: {ANGLES[(2 * i + 1) % len(ANGLES)]}. Output code only.",
            3072,
            256,
            effort="minimal",
        )
        for i in range(n_tests)
    ]
    test_fams: list[str] = [prim_fam] * n_tests

    extra_patch_jobs = []
    extra_labels: list[str] = []
    extra_families: list[str] = []

    if (not _excl_swap) and getattr(swarm, "specialist_endpoint", None) and getattr(swarm, "specialist_model", None):
        spec_model = str(swarm.specialist_model)
        spec_fam = _verify_guards.model_family_key(spec_model) if _verify_guards else "specialist"
        # Do NOT force effort="none" on non-tool surgical patches: let the specialist reason carefully!
        extra_patch_jobs.append(
            swarm.ask(
                "patch",
                f"Carefully audit EVERY numbered requirement, boundary condition, state invariant, and performance/horizon "
                f"requirement in <problem> and produce complete minimal fixes. {fmt_instr}",
                6144,
                768,
                effort="medium",
                use_specialist=True,
            )
        )
        extra_labels.append("specialist")
        extra_families.append(spec_fam)
        # Add 2 cross-family specialist blind tests covering tail requirements & performance/edge cases (V4V!)
        if sources:
            for sp_focus in (test_foci[3], test_foci[4]):
                test_jobs.append(
                    swarm.ask(
                        "blind_test",
                        f"Write concise executable {lang_name} behavioral tests (under 45 lines) targeting {sp_focus} "
                        f"from <problem>. {test_target_desc} Prefer assertions that FAIL on the buggy base code and PASS on a correct fix. "
                        f"Use {assert_hint}. Output code only.",
                        3072,
                        256,
                        effort="low",
                        use_specialist=True,
                    )
                )
                test_fams.append(spec_fam)

    if getattr(swarm, "accent_endpoint", None) and getattr(swarm, "accent_model", None):
        acc_model = str(swarm.accent_model)
        extra_patch_jobs.append(
            swarm.ask(
                "patch",
                f"Audit every state transition and edge case in <problem> and produce minimal exact fixes. {fmt_instr}",
                6144,
                512,
                effort="medium",
                use_accent=True,
            )
        )
        extra_labels.append("accent")
        extra_families.append(_verify_guards.model_family_key(acc_model) if _verify_guards else "accent")

    if hasattr(swarm, "_progress"):
        await swarm._progress(
            f"[ApexSwarm · PatchSwarm] Generating {n_patch + len(extra_patch_jobs)} candidate patches + "
            f"{n_tests} differential tests ({len(sources)} file(s), fmt={out_fmt})...\n"
        )

    if _eco48_patch and not extra_patch_jobs:
        # Keep each wave <= 4 concurrent requests to avoid queueing on 4-slot 48GB Splash servers
        _p_res = await asyncio.gather(*patch_jobs)
        _t_res = await asyncio.gather(*test_jobs) if test_jobs else []
        results = [*_p_res, *_t_res]
    else:
        results = await asyncio.gather(*patch_jobs, *extra_patch_jobs, *test_jobs)
    n_total_patch = n_patch + len(extra_patch_jobs)

    raw_patches: list[str] = []
    cand_labels: list[str] = []
    cand_families: list[str] = []
    seen_raw: set[str] = set()
    for idx in range(n_total_patch):
        txt = results[idx]
        if _is_prompt_echo_or_garbage(txt) or txt in seen_raw:
            continue
        seen_raw.add(txt)
        raw_patches.append(txt)
        if idx < n_patch:
            cand_labels.append(f"lane_{idx}")
            cand_families.append(prim_fam)
        else:
            e_i = idx - n_patch
            cand_labels.append(extra_labels[e_i])
            cand_families.append(extra_families[e_i])

    # If every Wave 1 lane echoed `<problem>` or returned empty, run a clean fallback rescue before giving up!
    if not raw_patches:
        rescue_txt = await swarm.ask(
            "patch",
            f"Fix all bugs in <problem>. {fmt_instr}",
            6144,
            512,
            effort="medium",
            use_specialist=bool(getattr(swarm, "specialist_endpoint", None) and getattr(swarm, "specialist_model", None)),
        )
        if not _is_prompt_echo_or_garbage(rescue_txt):
            raw_patches.append(rescue_txt)
            cand_labels.append("echo_rescue")
            cand_families.append(prim_fam)

    if not raw_patches:
        raise RuntimeError("All patch responses were empty or prompt echoes")

    prompt_tests = extract_prompt_inline_tests(prompt, sources)
    raw_test_outputs = results[n_total_patch:]
    llm_suites: list[str] = []
    all_suite_fams: list[str] = ["prompt"] * len(prompt_tests)
    for t_i, x in enumerate(raw_test_outputs):
        if not _is_prompt_echo_or_garbage(x):
            llm_suites.append(x)
            all_suite_fams.append(test_fams[t_i] if t_i < len(test_fams) else prim_fam)
    all_suites = [*prompt_tests, *llm_suites]

    if not sources:
        return await swarm.tournament(raw_patches[:4])

    eval_res = await score_patch_candidates_executable(
        sources,
        raw_patches,
        all_suites,
        candidate_labels=cand_labels,
        candidate_families=cand_families,
        suite_families=all_suite_fams,
        trusted_suites=set(prompt_tests),
        preferred_format=internal_parse_fmt,
        node_bin=(getattr(swarm, "node", None) if primary_lang == "js" else None),
        spec=spec,
        enable_composition=True,
    )

    best = eval_res.best
    need_repair = (
        best is None
        or not best.application.syntax_ok
        or not best.module_loads_ok
        or best.application.failed_hunks > 0
        or (
            eval_res.bug_catcher_flags
            and best.bug_kills < sum(1 for f in eval_res.bug_catcher_flags if f)
        )
    )
    if need_repair and best is not None:
        diag_lines: list[str] = []
        if best.application.failed_reasons:
            diag_lines.append("Anchor failures: " + "; ".join(best.application.failed_reasons[:3]))
        if best.application.syntax_errors:
            diag_lines.append("Syntax errors: " + "; ".join(best.application.syntax_errors[:2]))
        if best.module_load_error:
            diag_lines.append(f"Module load error: {best.module_load_error}")
        failing_bcs = [
            f"Test #{j + 1} failed: {best.suite_errors[j] or 'AssertionError'}"
            for j, (ok, is_bc) in enumerate(zip(best.suite_vector, eval_res.bug_catcher_flags))
            if is_bc and not ok
        ]
        if failing_bcs:
            diag_lines.append("Remaining failing checks: " + " | ".join(failing_bcs[:3]))

        if diag_lines:
            repair_prompt = (
                f"Produce a COMPLETE, clean surgical patch fixing ALL bugs in <problem>. {fmt_instr}\n"
                "Deterministic sandbox diagnostics from Wave 1 (verify every detail against <problem>):\n- "
                + "\n- ".join(diag_lines)
            )
            rep_jobs = [swarm.ask("patch", repair_prompt, 6144, 1024)]
            rep_labels = ["repair_primary"]
            rep_fams = [prim_fam]
            if (not _excl_swap) and getattr(swarm, "specialist_endpoint", None) and getattr(swarm, "specialist_model", None):
                spec_model = str(swarm.specialist_model)
                rep_jobs.append(
                    swarm.ask(
                        "patch",
                        repair_prompt,
                        6144,
                        768,
                        effort="medium",
                        use_specialist=True,
                    )
                )
                rep_labels.append("repair_specialist")
                rep_fams.append(_verify_guards.model_family_key(spec_model) if _verify_guards else "specialist")

            if _excl_swap and len(rep_jobs) >= 2:
                # Run primary repair first, then specialist repair cleanly under exclusive Metal swap
                rep_raws = [await rep_jobs[0], await rep_jobs[1]]
            else:
                rep_raws = await asyncio.gather(*rep_jobs)
            added_any = False
            for rtxt, rlbl, rfam in zip(rep_raws, rep_labels, rep_fams):
                if (not _is_prompt_echo_or_garbage(rtxt)) and rtxt not in seen_raw:
                    seen_raw.add(rtxt)
                    raw_patches.append(rtxt)
                    cand_labels.append(rlbl)
                    cand_families.append(rfam)
                    added_any = True
            if added_any:
                eval_res = await score_patch_candidates_executable(
                    sources,
                    raw_patches,
                    all_suites,
                    candidate_labels=cand_labels,
                    candidate_families=cand_families,
                    suite_families=all_suite_fams,
                    trusted_suites=set(prompt_tests),
                    preferred_format=internal_parse_fmt,
                    node_bin=(getattr(swarm, "node", None) if primary_lang == "js" else None),
                    spec=spec,
                    enable_composition=True,
                )

    if hasattr(swarm, "matrix"):
        swarm.matrix.append(
            dict(
                stage="patch_sandbox",
                engine="patch_swarm_v2",
                output_format=out_fmt,
                files=list(sources.keys()),
                suites=eval_res.kept_suites,
                bug_catchers=eval_res.bug_catcher_flags,
                composed_winner=eval_res.composed_winner,
                ranking=[
                    {
                        "label": s.label,
                        "family": s.family,
                        "applied": s.application.applied_hunks,
                        "failed": s.application.failed_hunks,
                        "repaired": s.application.repaired_hunks,
                        "syntax_ok": s.application.syntax_ok,
                        "loads_ok": s.module_loads_ok,
                        "bug_kills": s.bug_kills,
                        "regressions": s.regressions,
                        "weighted": s.weighted_score,
                        "composed_from": list(s.composed_from),
                    }
                    for s in eval_res.scores[:8]
                ],
            )
        )

    best = eval_res.best
    if best is None:
        return await swarm.tournament(raw_patches[:4])

    if len(eval_res.tied_indices) > 1 and not eval_res.composed_winner:
        tied_formatted: list[str] = []
        seen_fmt: set[str] = set()
        for s in eval_res.scores:
            if s.candidate_index in eval_res.tied_indices and s.application.syntax_ok and not s.application.is_noop_patch:
                ftxt = _maybe_preserve_verbatim_clean_patch(sources, s, out_fmt) or format_verified_patch_output(
                    sources,
                    s.application.patched_sources,
                    spec=spec,
                    output_format=out_fmt,
                    strict_verify=True,
                )
                if ftxt and ftxt not in seen_fmt:
                    seen_fmt.add(ftxt)
                    tied_formatted.append(ftxt)
                if len(tied_formatted) >= 4:
                    break
        if len(tied_formatted) == 1:
            return tied_formatted[0]
        if len(tied_formatted) > 1:
            return await swarm.tournament(tied_formatted)

    if eval_res.formatted_output:
        return eval_res.formatted_output
    for s in eval_res.scores:
        if s.application.applied_hunks > 0 and s.application.syntax_ok and not s.application.is_noop_patch:
            fb = format_verified_patch_output(
                sources,
                s.application.patched_sources,
                spec=spec,
                output_format=out_fmt,
                strict_verify=True,
            )
            if fb:
                return fb
    non_echo = [p for p in raw_patches if not _is_prompt_echo_or_garbage(p)]
    return non_echo[0] if non_echo else ""


# ---------------------------------------------------------------------------
# 9. Lightweight Tool-Call Surgical Edit Validation (for Tool-Swarm / Routing)
# ---------------------------------------------------------------------------

def _extract_known_files_from_messages(messages: list[dict[str, Any]]) -> dict[str, str]:
    """Extract recently read file contents from OpenAI-format tool-call conversation history."""
    call_to_path: dict[str, str] = {}
    known: dict[str, str] = {}

    for msg in messages or []:
        role = msg.get("role")
        if role == "assistant":
            for tc in msg.get("tool_calls") or []:
                tc_id = str(tc.get("id") or "")
                fn = tc.get("function") if isinstance(tc, dict) else None
                if not isinstance(fn, dict):
                    continue
                name = str(fn.get("name") or "").lower()
                if not any(k in name for k in ("read", "view", "get_file", "open", "cat")):
                    continue
                raw_args = fn.get("arguments", "{}")
                try:
                    args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    args = {}
                if isinstance(args, dict):
                    p = _normalize_path(
                        str(args.get("path") or args.get("file_path") or args.get("filePath") or args.get("filename") or "")
                    )
                    if tc_id and p:
                        call_to_path[tc_id] = p
        elif role == "tool":
            tc_id = str(msg.get("tool_call_id") or "")
            p = call_to_path.get(tc_id, "")
            content = msg.get("content")
            if isinstance(content, list):
                content = "\n".join(str(x.get("text") or "") for x in content if isinstance(x, dict))
            if p and isinstance(content, str) and content.strip():
                known[p] = content.replace("\r\n", "\n")

    return known


def validate_tool_patch_calls(
    tool_calls: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    *,
    node_bin: str | None = None,
) -> tuple[bool, list[str], float]:
    """Deterministically verify edit/patch tool calls against recently read file contents in `messages`."""
    if not tool_calls:
        return True, [], 0.0

    known_files = _extract_known_files_from_messages(messages)
    if not known_files:
        return True, [], 0.0

    errors: list[str] = []
    bonus = 0.0
    working = dict(known_files)

    for idx, tc in enumerate(tool_calls):
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "")
        name_l = name.lower()
        if not any(tok in name_l for tok in ("edit", "patch", "replace", "diff")):
            continue
        raw_args = fn.get("arguments", "{}")
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        except Exception:
            continue
        if not isinstance(args, dict):
            continue

        path = _normalize_path(
            str(args.get("path") or args.get("file_path") or args.get("filePath") or args.get("target_file") or args.get("filename") or "")
        )
        target_key = None
        if path in working:
            target_key = path
        elif path:
            bmatches = [k for k in working if Path(k).name == Path(path).name]
            if len(bmatches) == 1:
                target_key = bmatches[0]
        if target_key is None:
            continue

        orig_src = working[target_key]
        lang = _infer_language(target_key, content=orig_src)
        hunks: list[PatchHunk] = []

        old_val = None
        for ok_k in ("old_text", "old_str", "old_string", "search", "target", "Target"):
            if isinstance(args.get(ok_k), str):
                old_val = args[ok_k]
                break
        new_val = None
        for nk_k in ("new_text", "new_str", "new_string", "replace", "replacement", "Replacement"):
            if isinstance(args.get(nk_k), str):
                new_val = args[nk_k]
                break

        if old_val is not None and new_val is not None:
            hunks.append(PatchHunk(file_path=target_key, search=old_val, replace=new_val, hunk_index=0))
        elif isinstance(args.get("edits"), list):
            for e_i, ed in enumerate(args["edits"]):
                if not isinstance(ed, dict):
                    continue
                ov = ed.get("old_text") or ed.get("old_str") or ed.get("search") or ed.get("Target")
                nv = ed.get("new_text") if "new_text" in ed else (ed.get("new_str") if "new_str" in ed else (ed.get("replace") if "replace" in ed else ed.get("Replacement")))
                if isinstance(ov, str) and isinstance(nv, str):
                    hunks.append(PatchHunk(file_path=target_key, search=ov, replace=nv, hunk_index=e_i))
        elif isinstance(args.get("patch"), str) or isinstance(args.get("diff"), str):
            raw_p = str(args.get("patch") or args.get("diff") or "")
            hunks = parse_patch_hunks(raw_p)

        if not hunks:
            continue

        src_obj = {target_key: EmbeddedSource(target_key, orig_src, lang, True)}
        synth_patch = "\n\n".join(
            f"<<<<<<< SEARCH\n{h.search}\n=======\n{h.replace}\n>>>>>>> REPLACE"
            for h in hunks
        )
        app = apply_patch_candidate(src_obj, synth_patch, strict_exact=False, node_bin=node_bin, check_hygiene=(lang == "python"))
        if app.failed_hunks > 0:
            errors.append(
                f"tc[{idx}] ({name}): edit anchor failed on '{target_key}' ({'; '.join(app.failed_reasons[:2])})"
            )
            continue
        if app.is_noop_patch:
            errors.append(f"tc[{idx}] ({name}): no-op edit on '{target_key}'")
            continue
        if not app.syntax_ok:
            errors.append(f"tc[{idx}] ({name}): syntax error after editing '{target_key}': {'; '.join(app.syntax_errors[:2])}")
            continue

        working[target_key] = app.patched_sources[target_key]
        bonus += 0.6 if app.repaired_hunks == 0 else 0.35

    return len(errors) == 0, errors, bonus


def should_elevate_tool_patch_turn(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> bool:
    """Return True when a read-file tool continuation is about to perform a multi-bug code edit."""
    if not messages or not tools:
        return False
    tool_names = [
        str(((t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t) or {}).get("name", "")).lower()
        for t in tools
        if isinstance(t, dict)
    ]
    has_edit_tool = any(any(k in nm for k in ("edit", "patch", "replace", "write")) for nm in tool_names)
    if not has_edit_tool:
        return False

    known_files = _extract_known_files_from_messages(messages)
    if not known_files:
        return False

    last_msg = messages[-1]
    if last_msg.get("role") != "tool":
        return False
    last_name = str(last_msg.get("name") or "").lower()
    if last_name and not any(k in last_name for k in ("read", "view", "get_file", "open", "cat")):
        return False

    user_texts = [
        str(m.get("content") or "")
        for m in messages
        if m.get("role") == "user" and isinstance(m.get("content"), str)
    ]
    if not user_texts:
        return False
    last_user = user_texts[-1]
    bug_signals = re.findall(
        r"(?:\b(?:bug|fix|fail|failed|failing|pytest|error|exception|invariant|race|leak|evict|edge\s+case)\b|^\s*\d+\))",
        last_user,
        re.I | re.M,
    )
    return len(bug_signals) >= 2
