#!/usr/bin/env python3
"""Pure-Code Combinatorial Organelle Swarm (`ComponentSwarm`).

Decomposes complex multi-subsystem Python engineering problems (250-500+ lines,
3-4 coupled components) into verified micro-contract organelle slots:

  - **Wave 0 (Interface & Micro-Contract Architect, 1 lane)**:
    Emits a syntactically validated Python Contract Skeleton (`skeleton_code`)
    containing frozen shared dataclasses/types/exceptions, exact public entrypoints,
    `M` (`3 <= M <= 4`) `# === BEGIN_COMPONENT:<COMP_ID> ===` slots with exact
    signatures + invariants, isolated per-component `unit_tests`, and end-to-end
    `integration_tests` (or `decomposable=False` for small single-unit tasks).
  - **Wave 1 (`N` Parallel Lanes with 100% Zero-Copy Prefix KV Sharing)**:
    Shares `[System + Problem Spec + Frozen skeleton_code]` identically across all
    `M * K` lanes (`K = max(2, lanes // M)`), varying ONLY the final 5-line
    component assignment suffix across temperatures `(0.3, 0.6, ...)`.
  - **Wave 2 (`0` LLM Tokens — Isolated Sandbox Verification + K^M Assembly)**:
    Scores every component variant standalone in `apex_sandbox` (`timeout=2.5s`),
    ranks top variants per slot, and searches top `K^M` (up to 16) deterministic
    assemblies against `integration_tests` + extracted prompt assertions.
  - **Wave 3 (Optional Surgical 1-Component Repair)**:
    If the best `K^M` combination fails an integration assertion, pinpoints the
    responsible `COMP_ID` from traceback line spans / call symbols and executes
    a single `1,000`-token surgical repair on THAT component alone.
"""

from __future__ import annotations

import argparse
import ast
import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
import itertools
import json
import os
from pathlib import Path
import re
import sys
import textwrap
import time
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

try:
    from scripts import apex_sandbox
    from scripts.swarm_code_utils import (
        _summarize_sandbox_error,
        extract_code_block,
        extract_json_object,
        is_valid_python_syntax,
    )
except ImportError:
    import apex_sandbox  # type: ignore[no-redef]
    from swarm_code_utils import (  # type: ignore[no-redef]
        _summarize_sandbox_error,
        extract_code_block,
        extract_json_object,
        is_valid_python_syntax,
    )

BackendChatFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]

_BEGIN_MARKER_RE = re.compile(
    r"^(?P<indent>[ \t]*)#\s*===\s*BEGIN_COMPONENT\s*:\s*(?P<comp_id>[A-Za-z0-9_.-]+)\s*===\s*$"
)
_END_MARKER_RE = re.compile(
    r"^(?P<indent>[ \t]*)#\s*===\s*END_COMPONENT\s*:\s*(?P<comp_id>[A-Za-z0-9_.-]+)\s*===\s*$"
)
_ANY_MARKER_LINE_RE = re.compile(
    r"^[ \t]*#\s*===\s*(?:BEGIN|END)_COMPONENT\s*:\s*[A-Za-z0-9_.-]+\s*===\s*$"
)
_TRACEBACK_FRAME_RE = re.compile(
    r'File\s+"[^"]+",\s+line\s+(?P<lineno>\d+),\s+in\s+(?P<func>[A-Za-z0-9_<>]+)'
)
_TEST_RESULT_SENTINEL = "__APEX_COMP_TEST_JSON__:"

ARCHITECT_SYSTEM_PROMPT = (
    "You are a Principal Python Systems Architect designing strict, zero-ambiguity "
    "modular interfaces for parallel component synthesis.\n"
    "Given <problem>, decide whether it decomposes cleanly into 3 or 4 coupled subsystems "
    "(e.g. lexer + parser + evaluator + executor, or broadphase + narrowphase + solver, "
    "or compiler + VM + garbage collector). Return decomposable=false ONLY for small "
    "single-function or trivial tasks (<80 lines).\n\n"
    "When decomposable=true, emit EXACTLY TWO fenced blocks in this order:\n"
    "1. One ```python ... ``` block containing a complete, syntactically valid Contract Skeleton (`skeleton_code`):\n"
    "   - Standard library imports + ALL shared frozen/mutable `@dataclass`, `TypedDict`, `Enum`, "
    "exception classes, and constants at the TOP of the file with exact field names and types.\n"
    "   - 3 or 4 component slots wrapped in EXACT markers at top-level:\n"
    "     `# === BEGIN_COMPONENT:COMP_ID ===`\n"
    "     ... exact `def` / `class` signatures, type annotations, concise 1-2 line docstring invariants, "
    "and `raise NotImplementedError` ...\n"
    "     `# === END_COMPONENT:COMP_ID ===`\n"
    "   - Exact public entrypoint classes/functions required by <problem> (either inside the final component "
    "slot or as thin top-level glue wiring the components together).\n"
    "2. One ```json ... ``` metadata object:\n"
    "   {\n"
    '     "decomposable": true,\n'
    '     "components": ["COMP_1", "COMP_2", "COMP_3"],\n'
    '     "unit_tests": {\n'
    '       "COMP_1": "standalone Python `assert` statements testing COMP_1 directly using ONLY shared top-level types/mocks without calling other unimplemented components"\n'
    "     },\n"
    '     "integration_tests": "end-to-end Python `assert` statements exercising the public API and cross-component edge cases"\n'
    "   }\n"
    "Keep `skeleton_code` + JSON compact, self-contained (Python 3.12 stdlib only), and 100% faithful to every signature and rule in <problem>."
)

COMPONENT_SYSTEM_PROMPT = (
    "You are an elite Python 3.12 systems engineer implementing one isolated organelle component "
    "inside a frozen multi-component architecture. Follow every type signature, dataclass attribute, "
    "exception rule, and edge-case invariant in <problem> and <frozen_skeleton> literally. "
    "Keep internal reasoning strictly scoped ONLY to your assigned component (<=8 concise bullets); "
    "do NOT analyze or design the other components."
)

REPAIR_SYSTEM_PROMPT = (
    "You are an elite Python 3.12 debugging engineer performing a surgical single-component fix. "
    "Fix ONLY the specified failing component so it satisfies <problem>, <frozen_skeleton>, and "
    "the failing integration test traceback. Output a single ```python ... ``` block containing "
    "ONLY the complete corrected implementation of that component."
)


@dataclass(frozen=True)
class ComponentSlot:
    comp_id: str
    start_line: int
    end_line: int
    indent: str
    stub_code: str
    required_symbols: tuple[str, ...]


@dataclass
class ArchitectureSpec:
    decomposable: bool
    skeleton_code: str = ""
    shared_header: str = ""
    slots: list[ComponentSlot] = field(default_factory=list)
    unit_tests: dict[str, str] = field(default_factory=dict)
    integration_tests: str = ""
    reason: str = ""


@dataclass
class CandidateVariant:
    comp_id: str
    variant_idx: int
    temperature: float
    code: str
    ast_ok: bool = False
    symbols_ok: bool = False
    missing_symbols: tuple[str, ...] = ()
    defined_symbols: tuple[str, ...] = ()
    unit_passed: int = 0
    unit_total: int = 0
    no_stderr: bool = False
    clean_stop: bool = False
    runtime_ms: float = 0.0
    stderr: str = ""

    @property
    def valid(self) -> bool:
        return bool(self.ast_ok and self.symbols_ok and self.code.strip())

    @property
    def unit_all_passed(self) -> bool:
        return bool(self.valid and self.unit_total > 0 and self.unit_passed >= self.unit_total and self.no_stderr)

    def score_key(self) -> tuple[int, int, int, int, int, int, int]:
        speed_bucket = 2 if self.runtime_ms <= 500.0 else (1 if self.runtime_ms <= 1500.0 else 0)
        return (
            int(self.valid),
            int(self.unit_all_passed),
            int(self.unit_passed),
            int(self.no_stderr),
            int(self.clean_stop),
            speed_bucket,
            -int(self.variant_idx),
        )


@dataclass
class IntegrationAttempt:
    combo_indices: dict[str, int]
    assembled_code: str
    slot_line_spans: dict[str, tuple[int, int]]
    passed: int
    total: int
    perfect: bool
    no_stderr: bool
    stderr: str = ""
    failing_expr: str = ""
    failing_comp_id: str | None = None
    runtime_ms: float = 0.0

    def score_key(self) -> tuple[int, int, int, float]:
        return (
            int(self.perfect),
            int(self.passed),
            int(self.no_stderr),
            -round(self.runtime_ms, 2),
        )


@dataclass
class ComponentSwarmResult:
    code: str
    decomposable: bool
    components: list[str]
    selected_variants: dict[str, int]
    repaired_component: str | None
    integration_passed: int
    integration_total: int
    integration_perfect: bool
    combinations_tested: int
    usage: dict[str, int]
    wall_sec: float
    wave_stats: dict[str, Any] = field(default_factory=dict)


def _new_usage() -> dict[str, int]:
    return {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}


def _add_usage(dst: dict[str, int], src: Mapping[str, Any] | None) -> None:
    if not isinstance(src, Mapping):
        return
    p = int(src.get("prompt_tokens") or 0)
    c = int(src.get("completion_tokens") or 0)
    t = int(src.get("total_tokens") or (p + c))
    dst["prompt_tokens"] = dst.get("prompt_tokens", 0) + p
    dst["completion_tokens"] = dst.get("completion_tokens", 0) + c
    dst["total_tokens"] = dst.get("total_tokens", 0) + t


def _extract_choice_content(resp: Mapping[str, Any] | None) -> tuple[str, str]:
    if not isinstance(resp, Mapping):
        return "", "error"
    choices = resp.get("choices")
    if not isinstance(choices, list) or not choices:
        return "", "error"
    c0 = choices[0] if isinstance(choices[0], Mapping) else {}
    msg = c0.get("message") if isinstance(c0.get("message"), Mapping) else {}
    content = str(msg.get("content") or "").strip()
    finish_reason = str(c0.get("finish_reason") or "stop")
    return content, finish_reason


def _extract_top_level_symbols(code: str) -> tuple[str, ...]:
    """Return ordered unique top-level function and class names defined in `code`."""
    dedented = textwrap.dedent(code).strip()
    if not dedented:
        return ()
    tree = ast.parse("from __future__ import annotations\n" + dedented)
    names: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name not in names:
                names.append(node.name)
    return tuple(names)


def _extract_all_defined_callable_or_class_names(code: str) -> tuple[str, ...]:
    """Return all function, method, and class names inside `code` for traceback attribution."""
    dedented = textwrap.dedent(code).strip()
    if not dedented:
        return ()
    try:
        tree = ast.parse("from __future__ import annotations\n" + dedented)
    except SyntaxError:
        return ()
    names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name not in names:
                names.append(node.name)
    return tuple(names)


def parse_skeleton_slots(skeleton_code: str) -> list[ComponentSlot]:
    """Validate `skeleton_code` via `ast.parse` and extract all marked `ComponentSlot`s."""
    if not skeleton_code or not skeleton_code.strip():
        raise ValueError("skeleton_code is empty")
    try:
        ast.parse(skeleton_code)
    except SyntaxError as exc:
        raise ValueError(f"skeleton_code failed ast.parse: {exc}") from exc

    lines = skeleton_code.splitlines()
    slots: list[ComponentSlot] = []
    seen_ids: set[str] = set()
    active_id: str | None = None
    active_indent = ""
    active_start = 0
    buf: list[str] = []

    for lineno, line in enumerate(lines, start=1):
        m_begin = _BEGIN_MARKER_RE.match(line)
        if m_begin:
            if active_id is not None:
                raise ValueError(
                    f"Nested BEGIN_COMPONENT:{m_begin.group('comp_id')} inside unclosed {active_id} at line {lineno}"
                )
            cid = m_begin.group("comp_id")
            if cid in seen_ids:
                raise ValueError(f"Duplicate component slot ID: {cid}")
            active_id = cid
            active_indent = m_begin.group("indent")
            active_start = lineno
            buf = []
            continue

        m_end = _END_MARKER_RE.match(line)
        if m_end:
            cid = m_end.group("comp_id")
            if active_id is None:
                raise ValueError(f"Unexpected END_COMPONENT:{cid} at line {lineno}")
            if cid != active_id:
                raise ValueError(
                    f"Mismatched END_COMPONENT:{cid} for BEGIN_COMPONENT:{active_id} at line {lineno}"
                )
            stub_src = "\n".join(buf)
            req_syms = _extract_top_level_symbols(stub_src)
            slots.append(
                ComponentSlot(
                    comp_id=cid,
                    start_line=active_start,
                    end_line=lineno,
                    indent=active_indent,
                    stub_code=stub_src,
                    required_symbols=req_syms,
                )
            )
            seen_ids.add(cid)
            active_id = None
            buf = []
            continue

        if active_id is not None:
            buf.append(line)

    if active_id is not None:
        raise ValueError(f"Unclosed BEGIN_COMPONENT:{active_id} starting at line {active_start}")
    if not slots:
        raise ValueError("skeleton_code contains zero `# === BEGIN_COMPONENT:<ID> ===` slots")
    return slots


def extract_shared_header(skeleton_code: str) -> str:
    """Return shared imports/dataclasses/constants appearing before the first component slot."""
    lines = skeleton_code.splitlines()
    header_lines: list[str] = []
    for line in lines:
        if _BEGIN_MARKER_RE.match(line):
            break
        header_lines.append(line)
    return "\n".join(header_lines).rstrip() + "\n"


def _extract_shared_class_names(skeleton_code: str, slots: Sequence[ComponentSlot]) -> frozenset[str]:
    """Identify shared top-level classes defined outside component slots (e.g. frozen dataclasses)."""
    slot_ranges = [(s.start_line, s.end_line) for s in slots]
    slot_req = {sym for s in slots for sym in s.required_symbols}
    try:
        tree = ast.parse(skeleton_code)
    except SyntaxError:
        return frozenset()
    shared: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            lineno = getattr(node, "lineno", 0)
            in_slot = any(lo <= lineno <= hi for lo, hi in slot_ranges)
            if not in_slot and node.name not in slot_req:
                shared.add(node.name)
    return frozenset(shared)


def sanitize_component_candidate(
    raw_code: str,
    *,
    shared_class_names: frozenset[str] = frozenset(),
    required_symbols: Sequence[str] = (),
) -> str:
    """Clean marker wrappers and accidental duplicate shared dataclass redefinitions from a lane's block."""
    if not raw_code or not raw_code.strip():
        return ""
    lines = [ln for ln in raw_code.splitlines() if not _ANY_MARKER_LINE_RE.match(ln) and not ln.strip().startswith("from __future__ import")]
    cleaned = textwrap.dedent("\n".join(lines)).strip()
    if not cleaned:
        return cleaned
    try:
        _t0 = ast.parse(cleaned)
        _self_imp = [
            (n.lineno, getattr(n, "end_lineno", n.lineno))
            for n in _t0.body
            if (isinstance(n, ast.ImportFrom) and n.module in ("skeleton_code", "frozen_skeleton", "skeleton"))
        ]
        if _self_imp:
            cleaned = "\n".join(
                ln for idx, ln in enumerate(cleaned.splitlines(), 1)
                if not any(lo <= idx <= hi for lo, hi in _self_imp)
            ).strip()
    except SyntaxError:
        pass
    if not cleaned or not shared_class_names:
        return cleaned

    try:
        tree = ast.parse(cleaned)
    except SyntaxError:
        return cleaned

    req_set = set(required_symbols)
    drop_spans: list[tuple[int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name in shared_class_names and node.name not in req_set:
            start = min([node.lineno, *(d.lineno for d in node.decorator_list)])
            end = getattr(node, "end_lineno", node.lineno)
            drop_spans.append((start, end))
        elif isinstance(node, ast.ImportFrom) and node.module in ("skeleton_code", "frozen_skeleton", "skeleton"):
            drop_spans.append((node.lineno, getattr(node, "end_lineno", node.lineno)))

    if not drop_spans:
        return cleaned

    src_lines = cleaned.splitlines()
    kept_lines: list[str] = []
    for idx, ln in enumerate(src_lines, start=1):
        if any(lo <= idx <= hi for lo, hi in drop_spans):
            continue
        kept_lines.append(ln)
    candidate_stripped = "\n".join(kept_lines).strip()
    if candidate_stripped and is_valid_python_syntax(candidate_stripped):
        return candidate_stripped
    return cleaned


def splice_components(
    skeleton_code: str,
    replacements: Mapping[str, str],
    *,
    keep_markers: bool = True,
) -> tuple[str, dict[str, tuple[int, int]]]:
    """Deterministically splice component implementations into `skeleton_code`.

    Returns `(assembled_code, slot_line_spans)` where `slot_line_spans[comp_id]`
    gives the 1-indexed inclusive `(start_line, end_line)` of each component inside
    `assembled_code` for exact traceback attribution.
    """
    lines = skeleton_code.splitlines()
    out_lines: list[str] = []
    spans: dict[str, tuple[int, int]] = {}

    active_id: str | None = None
    active_indent = ""
    slot_buf: list[str] = []
    slot_out_start = 0

    for lineno, line in enumerate(lines, start=1):
        m_begin = _BEGIN_MARKER_RE.match(line)
        if m_begin:
            if active_id is not None:
                raise ValueError(f"Nested BEGIN_COMPONENT at line {lineno}")
            active_id = m_begin.group("comp_id")
            active_indent = m_begin.group("indent")
            slot_buf = []
            if keep_markers:
                out_lines.append(line)
            slot_out_start = len(out_lines) + 1
            continue

        m_end = _END_MARKER_RE.match(line)
        if m_end:
            cid = m_end.group("comp_id")
            if active_id != cid:
                raise ValueError(f"Mismatched END_COMPONENT:{cid} at line {lineno}")
            if cid in replacements:
                rep_clean = textwrap.dedent(replacements[cid]).strip("\r\n")
                if rep_clean:
                    indented = [
                        (active_indent + r_ln) if r_ln.strip() else ""
                        for r_ln in rep_clean.splitlines()
                    ]
                    out_lines.extend(indented)
                else:
                    out_lines.append(active_indent + "pass")
            else:
                out_lines.extend(slot_buf)
            slot_out_end = max(slot_out_start, len(out_lines))
            if keep_markers:
                out_lines.append(line)
            spans[cid] = (slot_out_start, slot_out_end)
            active_id = None
            slot_buf = []
            continue

        if active_id is not None:
            slot_buf.append(line)
        else:
            out_lines.append(line)

    if active_id is not None:
        raise ValueError(f"Unclosed BEGIN_COMPONENT:{active_id}")

    future_lines = [ln.strip() for ln in out_lines if ln.strip().startswith("from __future__ import")]
    body_lines = [ln for ln in out_lines if not ln.strip().startswith("from __future__ import")]
    if future_lines:
        seen_f: list[str] = []
        for fl in future_lines:
            if fl not in seen_f:
                seen_f.append(fl)
        out_lines = seen_f + [""] + body_lines
    assembled = "\n".join(out_lines) + "\n"
    return assembled, spans


def strip_main_guard(code: str) -> str:
    """Remove trailing `if __name__ == '__main__':` blocks so appended sandbox tests control execution."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    src_lines = code.splitlines()
    drop_ranges: list[tuple[int, int]] = []
    for node in tree.body:
        if isinstance(node, ast.If) and isinstance(node.test, ast.Compare):
            left = node.test.left
            if (
                isinstance(left, ast.Name)
                and left.id == "__name__"
                and len(node.test.ops) == 1
                and isinstance(node.test.ops[0], ast.Eq)
                and len(node.test.comparators) == 1
                and isinstance(node.test.comparators[0], ast.Constant)
                and node.test.comparators[0].value == "__main__"
            ):
                drop_ranges.append((node.lineno, getattr(node, "end_lineno", len(src_lines))))
    if not drop_ranges:
        return code
    kept = [
        ln
        for idx, ln in enumerate(src_lines, start=1)
        if not any(lo <= idx <= hi for lo, hi in drop_ranges)
    ]
    return "\n".join(kept).rstrip() + "\n"


def extract_prompt_assertions(prompt: str) -> str:
    """Extract syntactically valid Python doctests (`>>>`) or explicit `assert` lines from `prompt`."""
    if not prompt:
        return ""
    extracted: list[str] = []
    lines = prompt.splitlines()
    idx = 0
    while idx < len(lines):
        stripped = lines[idx].strip()
        if stripped.startswith(">>> "):
            expr = stripped[4:].strip()
            if idx + 1 < len(lines):
                nxt = lines[idx + 1].strip()
                if nxt and not nxt.startswith(">>>") and not nxt.startswith("...") and not nxt.startswith("```"):
                    cand = f"assert ({expr}) == ({nxt})"
                    if is_valid_python_syntax(cand):
                        extracted.append(cand)
                        idx += 2
                        continue
        elif stripped.startswith("assert ") and is_valid_python_syntax(stripped):
            extracted.append(stripped)
        idx += 1
    return "\n".join(dict.fromkeys(extracted))


def build_shared_prefix_component_messages(
    prompt: str,
    skeleton_code: str,
    slot: ComponentSlot,
) -> list[dict[str, str]]:
    """Construct Wave 1 messages sharing an exact Zero-Copy KV prefix across all `M * K` lanes.

    Only the final 5-line `[COMPONENT ASSIGNMENT: ...]` suffix varies per component!
    """
    shared_user_prefix = (
        f"<problem>\n{prompt.strip()}\n</problem>\n\n"
        f"<frozen_skeleton>\n```python\n{skeleton_code.strip()}\n```\n</frozen_skeleton>"
    )
    req_syms = ", ".join(slot.required_symbols) if slot.required_symbols else slot.comp_id
    five_line_suffix = (
        f"[COMPONENT ASSIGNMENT: {slot.comp_id}]\n"
        f"Implement ONLY component {slot.comp_id} matching its exact signature(s) ({req_syms}) and invariants in skeleton_code.\n"
        f"Reuse the frozen dataclasses, types, exceptions, and constants from skeleton_code directly without redefining them.\n"
        f"Include complete production logic (private helpers inside {slot.comp_id} are allowed; zero placeholders or NotImplementedError).\n"
        f"Output a single ```python ... ``` block containing ONLY {slot.comp_id}'s implementation."
    )
    return [
        {"role": "system", "content": COMPONENT_SYSTEM_PROMPT},
        {"role": "user", "content": f"{shared_user_prefix}\n\n{five_line_suffix}"},
    ]


def _build_counted_test_harness(module_code: str, test_code: str) -> str:
    """Append an AST-instrumented assertion runner after `module_code` without shifting its line numbers."""
    clean_test = textwrap.dedent(test_code or "").strip()
    if not clean_test:
        return (
            module_code
            + "\nimport json as __apex_json\n"
            + f'print("{_TEST_RESULT_SENTINEL}" + __apex_json.dumps({{"passed": 1, "total": 1, "failing_expr": ""}}))\n'
        )

    try:
        tree = ast.parse(clean_test)
    except SyntaxError:
        # Let Python raise the syntax error normally in the sandbox if test_code itself is malformed
        return module_code + "\n\n" + clean_test + "\n"

    static_asserts = sum(1 for n in ast.walk(tree) if isinstance(n, ast.Assert))
    top_test_funcs: list[str] = []
    called_names = {
        n.func.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
    }
    for node in tree.body:
        if (
            isinstance(node, ast.FunctionDef)
            and (node.name.startswith("test_") or node.name.startswith("check_"))
            and len(node.args.args) == 0
            and node.name not in called_names
        ):
            top_test_funcs.append(node.name)

    instrumented_parts: list[str] = [
        "import json as __apex_json, sys as __apex_sys, traceback as __apex_tb",
        "__apex_t_passed = 0",
        "__apex_t_total = 0",
        '__apex_t_err = ""',
        '__apex_t_expr = ""',
        "try:",
    ]

    has_top_assert = any(isinstance(n, ast.Assert) for n in tree.body)
    if has_top_assert and not top_test_funcs:
        for node in tree.body:
            seg = ast.get_source_segment(clean_test, node)
            if seg is None:
                continue
            if isinstance(node, ast.Assert):
                instrumented_parts.append("    __apex_t_total += 1")
                instrumented_parts.append("    try:")
                for s_ln in seg.splitlines():
                    instrumented_parts.append("        " + s_ln)
                instrumented_parts.append("        __apex_t_passed += 1")
                instrumented_parts.append("    except BaseException:")
                instrumented_parts.append("        if not __apex_t_err:")
                instrumented_parts.append("            __apex_t_err = __apex_tb.format_exc()")
                instrumented_parts.append(f"            __apex_t_expr = {seg.strip()!r}")
            else:
                for s_ln in seg.splitlines():
                    instrumented_parts.append("    " + s_ln)
    else:
        for s_ln in clean_test.splitlines():
            instrumented_parts.append("    " + s_ln)
        if top_test_funcs:
            for fn_name in top_test_funcs:
                instrumented_parts.append("    __apex_t_total += 1")
                instrumented_parts.append("    try:")
                instrumented_parts.append(f"        {fn_name}()")
                instrumented_parts.append("        __apex_t_passed += 1")
                instrumented_parts.append("    except BaseException:")
                instrumented_parts.append("        if not __apex_t_err:")
                instrumented_parts.append("            __apex_t_err = __apex_tb.format_exc()")
                instrumented_parts.append(f"            __apex_t_expr = {fn_name + '()'!r}")
        else:
            expected_n = max(1, static_asserts)
            instrumented_parts.append(f"    __apex_t_total = {expected_n}")
            instrumented_parts.append(f"    __apex_t_passed = {expected_n}")

    fallback_total = max(1, len(top_test_funcs) or static_asserts)
    instrumented_parts.extend(
        [
            "except BaseException:",
            "    if not __apex_t_err:",
            "        __apex_t_err = __apex_tb.format_exc()",
            f"    __apex_t_total = max(__apex_t_total, {fallback_total})",
            "if __apex_t_total == 0:",
            "    __apex_t_total = 1",
            "    if not __apex_t_err:",
            "        __apex_t_passed = 1",
            "if __apex_t_err:",
            "    __apex_sys.stderr.write(__apex_t_err)",
            f'print("{_TEST_RESULT_SENTINEL}" + __apex_json.dumps({{"passed": __apex_t_passed, "total": __apex_t_total, "failing_expr": __apex_t_expr}}))',
            "if __apex_t_err or __apex_t_passed < __apex_t_total:",
            "    __apex_sys.exit(1)",
        ]
    )
    if not module_code.endswith("\n"):
        module_code += "\n"
    return module_code + "\n" + "\n".join(instrumented_parts) + "\n"


def run_sandbox_test_harness(
    module_code: str,
    test_code: str,
    *,
    timeout: float = 2.5,
) -> tuple[int, int, bool, str, str, float]:
    """Execute `module_code + test_code` in `apex_sandbox`.

    Returns `(passed, total, no_stderr, stderr, failing_expr, runtime_ms)`.
    """
    harness_src = _build_counted_test_harness(module_code, test_code)
    t0 = time.perf_counter()
    proc = apex_sandbox.execute(harness_src, timeout=timeout)
    dt_ms = (time.perf_counter() - t0) * 1000.0

    stdout_txt = proc.stdout or ""
    stderr_txt = (proc.stderr or "").strip()
    passed = 0
    total = 1
    failing_expr = ""
    parsed_marker = False

    for ln in reversed(stdout_txt.splitlines()):
        if ln.startswith(_TEST_RESULT_SENTINEL):
            raw_json = ln[len(_TEST_RESULT_SENTINEL) :].strip()
            try:
                payload = json.loads(raw_json)
                passed = int(payload.get("passed") or 0)
                total = max(1, int(payload.get("total") or 1))
                failing_expr = str(payload.get("failing_expr") or "")
                parsed_marker = True
            except Exception:
                pass
            break

    if not parsed_marker:
        if proc.returncode == 0 and not stderr_txt:
            passed, total = 1, 1
        else:
            passed, total = 0, 1
            if not stderr_txt:
                stderr_txt = f"Sandbox exited with returncode={proc.returncode}"

    no_stderr = bool(proc.returncode == 0 and not stderr_txt)
    return passed, total, no_stderr, stderr_txt, failing_expr, dt_ms


def pinpoint_failing_component(
    *,
    assembled_code: str,
    slot_line_spans: Mapping[str, tuple[int, int]],
    slots: Sequence[ComponentSlot],
    selected_variants: Mapping[str, CandidateVariant],
    stderr: str,
    failing_expr: str = "",
) -> str | None:
    """Pinpoint which `COMP_ID` caused an integration failure from traceback spans & call symbols."""
    if not slots:
        return None
    assembled_line_limit = len(assembled_code.splitlines())

    # 1. Walk traceback frames from innermost frame inside `assembled_code` outward.
    frames = list(_TRACEBACK_FRAME_RE.finditer(stderr or ""))
    comp_symbol_map: dict[str, set[str]] = {}
    for slot in slots:
        cand = selected_variants.get(slot.comp_id)
        syms = set(slot.required_symbols)
        if cand is not None:
            syms.update(cand.defined_symbols)
        comp_symbol_map[slot.comp_id] = syms

    for m in reversed(frames):
        lineno = int(m.group("lineno"))
        func_name = m.group("func")
        if lineno <= assembled_line_limit:
            for cid, (lo, hi) in slot_line_spans.items():
                if lo <= lineno <= hi:
                    return cid
        for slot in reversed(slots):
            if func_name in comp_symbol_map[slot.comp_id]:
                return slot.comp_id

    # 2. Check if the failing assertion or error text directly names a component's symbol.
    haystack = f"{failing_expr}\n{stderr}"
    for slot in reversed(slots):
        for sym in slot.required_symbols:
            if re.search(rf"\b{re.escape(sym)}\b", haystack):
                return slot.comp_id

    # 3. Prefer any component whose selected variant did not achieve 100% isolated unit pass.
    for slot in slots:
        cand = selected_variants.get(slot.comp_id)
        if cand is not None and not cand.unit_all_passed:
            return slot.comp_id

    # 4. Run a fast (<30ms) call-trace probe on `failing_expr` in `apex_sandbox` to find the
    #    last component function executed or raising before the assertion failed.
    if failing_expr:
        traced = _trace_last_called_component_in_sandbox(
            assembled_code=assembled_code,
            slot_line_spans=slot_line_spans,
            failing_expr=failing_expr,
        )
        if traced:
            return traced

    return slots[-1].comp_id


def _trace_last_called_component_in_sandbox(
    *,
    assembled_code: str,
    slot_line_spans: Mapping[str, tuple[int, int]],
    failing_expr: str,
) -> str | None:
    """Zero-token sandbox call profiler fallback when an `assert` fails with no stack frame inside components."""
    spans_literal = repr(dict(slot_line_spans))
    probe = (
        assembled_code
        + "\nimport sys as __sys\n"
        + f"__spans = {spans_literal}\n"
        + "__last_cid = ''\n"
        + "def __prof(frame, event, arg):\n"
        + "    global __last_cid\n"
        + "    if event in ('call', 'return', 'exception'):\n"
        + "        ln = frame.f_lineno\n"
        + "        for cid, (lo, hi) in __spans.items():\n"
        + "            if lo <= ln <= hi:\n"
        + "                __last_cid = cid\n"
        + "    return __prof\n"
        + "__sys.setprofile(__prof)\n"
        + "try:\n"
        + f"    {failing_expr}\n"
        + "except BaseException:\n"
        + "    pass\n"
        + "finally:\n"
        + "    __sys.setprofile(None)\n"
        + "print('__APEX_TRACE_CID__:' + __last_cid)\n"
    )
    proc = apex_sandbox.execute(probe, timeout=1.5)
    for ln in reversed((proc.stdout or "").splitlines()):
        if ln.startswith("__APEX_TRACE_CID__:"):
            cid = ln.split(":", 1)[1].strip()
            if cid in slot_line_spans:
                return cid
    return None


def _extract_architect_json_metadata(raw_text: str) -> dict[str, Any]:
    """Extract the Architect JSON metadata dict without colliding with `skeleton_code` fences/braces."""
    clean = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.S | re.I).strip()
    if not clean:
        return {}
    arch_keys = {"decomposable", "unit_tests", "integration_tests", "skeleton_code", "components"}
    for lang, blk in reversed(re.findall(r"```([A-Za-z0-9_+-]*)\s*\n(.*?)\n```", clean, flags=re.S)):
        if lang.strip().lower() in ("", "json"):
            try:
                obj = json.loads(blk.strip())
                if isinstance(obj, dict) and (arch_keys & obj.keys()):
                    return obj
            except Exception:
                continue
    decoder = json.JSONDecoder()
    for idx in range(len(clean) - 1, -1, -1):
        if clean[idx] == "{":
            try:
                obj, _ = decoder.raw_decode(clean[idx:])
                if isinstance(obj, dict) and (arch_keys & obj.keys()):
                    return obj
            except Exception:
                continue
    fallback = extract_json_object(clean)
    return fallback if isinstance(fallback, dict) else {}


def parse_architect_response(raw_text: str) -> ArchitectureSpec:
    """Parse Wave 0 Architect response (supports fenced skeleton+JSON or all-in-JSON)."""
    meta = _extract_architect_json_metadata(raw_text or "")

    if meta.get("decomposable") is False:
        return ArchitectureSpec(
            decomposable=False,
            reason=str(meta.get("reason") or "architect marked task non-decomposable"),
        )

    skeleton_code = str(meta.get("skeleton_code") or "").strip()
    if not skeleton_code or "BEGIN_COMPONENT:" not in skeleton_code:
        # Look for fenced python block containing `# === BEGIN_COMPONENT:`
        clean_no_think = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.S | re.I)
        py_blocks = re.findall(
            r"```(?:python|py)?\s*\n(.*?)\n```",
            clean_no_think,
            flags=re.S | re.I,
        )
        for blk in py_blocks:
            if "BEGIN_COMPONENT:" in blk:
                skeleton_code = blk.strip()
                break
        if not skeleton_code:
            cand_blk = extract_code_block(raw_text or "", "python")
            if "BEGIN_COMPONENT:" in cand_blk:
                skeleton_code = cand_blk.strip()

    if not skeleton_code:
        return ArchitectureSpec(
            decomposable=False,
            reason="no valid skeleton_code with BEGIN_COMPONENT markers found",
        )

    skeleton_code = strip_main_guard(skeleton_code)
    slots = parse_skeleton_slots(skeleton_code)
    shared_header = extract_shared_header(skeleton_code)

    raw_unit = meta.get("unit_tests")
    unit_tests: dict[str, str] = {}
    if isinstance(raw_unit, Mapping):
        for slot in slots:
            u_src = raw_unit.get(slot.comp_id)
            if isinstance(u_src, list):
                unit_tests[slot.comp_id] = "\n".join(str(x) for x in u_src)
            elif isinstance(u_src, str):
                unit_tests[slot.comp_id] = u_src.strip()
            else:
                unit_tests[slot.comp_id] = ""
    else:
        for slot in slots:
            unit_tests[slot.comp_id] = ""

    raw_integ = meta.get("integration_tests")
    if isinstance(raw_integ, list):
        integration_tests = "\n".join(str(x) for x in raw_integ).strip()
    elif isinstance(raw_integ, str):
        integration_tests = raw_integ.strip()
    else:
        integration_tests = ""

    return ArchitectureSpec(
        decomposable=True,
        skeleton_code=skeleton_code,
        shared_header=shared_header,
        slots=slots,
        unit_tests=unit_tests,
        integration_tests=integration_tests,
    )


def make_http_backend_chat(
    endpoint: str,
    *,
    session: Any = None,
    timeout_sec: float = 600.0,
) -> BackendChatFn:
    """Create an OpenAI-compatible `/v1/chat/completions` async callable."""
    base_url = endpoint.rstrip("/")

    async def _chat(payload: dict[str, Any]) -> dict[str, Any]:
        import aiohttp

        async def _post_with(sess: Any) -> dict[str, Any]:
            for attempt in range(3):
                try:
                    async with sess.post(f"{base_url}/v1/chat/completions", json=payload) as resp:
                        if resp.status != 200:
                            body = (await resp.text())[:300]
                            raise RuntimeError(f"HTTP {resp.status}: {body}")
                        return await resp.json()
                except (aiohttp.ClientOSError, aiohttp.ServerDisconnectedError):
                    if attempt == 2:
                        raise
                    await asyncio.sleep(0.25 * (attempt + 1))
            raise RuntimeError("Unreachable retry loop")

        if session is not None:
            return await _post_with(session)
        timeout = aiohttp.ClientTimeout(total=timeout_sec)
        async with aiohttp.ClientSession(timeout=timeout) as temp_sess:
            return await _post_with(temp_sess)

    return _chat


class ComponentSwarm:
    """Pure-Code Combinatorial Organelle Swarm (`Wave 0 -> Wave 1 -> Wave 2 -> [Wave 3]`)."""

    def __init__(
        self,
        *,
        backend_chat: BackendChatFn | None = None,
        endpoint: str = "http://127.0.0.1:18888",
        model: str = "thinkingmachines/Inkling-2-Mini",
        session: Any = None,
        lanes: int = 8,
        reasoning_effort: str = "low",
        architect_max_tokens: int = 16384,
        component_max_tokens: int = 16384,
        repair_max_tokens: int = 16384,
        unit_timeout_sec: float = 2.5,
        integration_timeout_sec: float = 4.0,
        max_combinations: int = 16,
        enable_surgical_repair: bool = True,
        strip_markers_in_final: bool = True,
        on_progress: Callable[[str], Any] | None = None,
    ) -> None:
        if lanes < 2:
            raise ValueError("lanes must be >= 2")
        self.backend_chat: BackendChatFn = backend_chat or make_http_backend_chat(endpoint, session=session)
        self.model = model
        self.lanes = int(lanes)
        self.reasoning_effort = reasoning_effort
        self.architect_max_tokens = int(architect_max_tokens)
        self.component_max_tokens = int(component_max_tokens)
        self.repair_max_tokens = int(repair_max_tokens)
        self.unit_timeout_sec = float(unit_timeout_sec)
        self.integration_timeout_sec = float(integration_timeout_sec)
        self.max_combinations = int(max_combinations)
        self.enable_surgical_repair = bool(enable_surgical_repair)
        self.strip_markers_in_final = bool(strip_markers_in_final)
        self.on_progress = on_progress

    async def _progress(self, msg: str) -> None:
        if self.on_progress is not None:
            res = self.on_progress(msg)
            if asyncio.iscoroutine(res):
                await res

    async def _wave0_architect(
        self,
        prompt: str,
        usage: dict[str, int],
    ) -> ArchitectureSpec:
        """Wave 0: Synthesize frozen `skeleton_code` + isolated `unit_tests` + `integration_tests`."""
        await self._progress("[ComponentSwarm · Wave 0] Designing interface & micro-contract skeleton...\n")
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": ARCHITECT_SYSTEM_PROMPT},
                {"role": "user", "content": f"<problem>\n{prompt.strip()}\n</problem>"},
            ],
            "max_tokens": self.architect_max_tokens,
            "temperature": 0.2,
            "reasoning_effort": self.reasoning_effort,
            "thinking_token_budget": 384,
        }
        resp = await self.backend_chat(payload)
        _add_usage(usage, resp.get("usage") if isinstance(resp, Mapping) else None)
        raw_txt, finish_reason = _extract_choice_content(resp)

        try:
            spec = parse_architect_response(raw_txt)
            if spec.decomposable or finish_reason != "length":
                return spec
        except ValueError:
            spec = None

        # Single resilience retry with slightly tighter prose & higher output cap if Wave 0 truncated/malformed
        retry_payload = dict(payload)
        retry_payload["max_tokens"] = max(self.architect_max_tokens, 2600)
        retry_payload["thinking_token_budget"] = 256
        retry_payload["temperature"] = 0.15
        resp2 = await self.backend_chat(retry_payload)
        _add_usage(usage, resp2.get("usage") if isinstance(resp2, Mapping) else None)
        raw_txt2, _ = _extract_choice_content(resp2)
        try:
            return parse_architect_response(raw_txt2)
        except ValueError as exc:
            return ArchitectureSpec(decomposable=False, reason=f"skeleton validation failed: {exc}")

    async def _wave1_generate_variants(
        self,
        prompt: str,
        spec: ArchitectureSpec,
        usage: dict[str, int],
    ) -> dict[str, list[CandidateVariant]]:
        """Wave 1: Launch `M * K` parallel component lanes sharing 100% Prefix KV."""
        m_slots = len(spec.slots)
        k_variants = max(2, self.lanes // m_slots)
        temp_schedule = (0.3, 0.6, 0.45, 0.7)
        shared_classes = _extract_shared_class_names(spec.skeleton_code, spec.slots)

        await self._progress(
            f"[ComponentSwarm · Wave 1] Launching {m_slots} components × {k_variants} variants "
            f"({m_slots * k_variants} parallel zero-copy KV lanes)...\n"
        )

        jobs: list[tuple[ComponentSlot, int, float, dict[str, Any]]] = []
        for slot in spec.slots:
            msgs = build_shared_prefix_component_messages(prompt, spec.skeleton_code, slot)
            for v_idx in range(k_variants):
                temp = temp_schedule[v_idx % len(temp_schedule)]
                req: dict[str, Any] = {
                    "model": self.model,
                    "messages": msgs,
                    "max_tokens": self.component_max_tokens,
                    "temperature": temp,
                    "reasoning_effort": self.reasoning_effort,
                    "thinking_token_budget": 384,
                }
                jobs.append((slot, v_idx, temp, req))

        responses = await asyncio.gather(*(self.backend_chat(req) for _, _, _, req in jobs))

        by_comp: dict[str, list[CandidateVariant]] = {s.comp_id: [] for s in spec.slots}
        for (slot, v_idx, temp, _), resp in zip(jobs, responses, strict=True):
            _add_usage(usage, resp.get("usage") if isinstance(resp, Mapping) else None)
            raw_txt, fin = _extract_choice_content(resp)
            raw_code = extract_code_block(raw_txt, "python")
            clean_code = sanitize_component_candidate(
                raw_code,
                shared_class_names=shared_classes,
                required_symbols=slot.required_symbols,
            )
            ast_ok = is_valid_python_syntax(clean_code)
            defined_top: tuple[str, ...] = ()
            defined_all: tuple[str, ...] = ()
            missing: tuple[str, ...] = slot.required_symbols
            if ast_ok:
                defined_top = _extract_top_level_symbols(clean_code)
                defined_all = _extract_all_defined_callable_or_class_names(clean_code)
                top_set = set(defined_top)
                missing = tuple(sym for sym in slot.required_symbols if sym not in top_set)

            by_comp[slot.comp_id].append(
                CandidateVariant(
                    comp_id=slot.comp_id,
                    variant_idx=v_idx,
                    temperature=temp,
                    code=clean_code,
                    ast_ok=ast_ok,
                    symbols_ok=(len(missing) == 0),
                    missing_symbols=missing,
                    defined_symbols=defined_all,
                    clean_stop=(fin == "stop"),
                )
            )

        # Rescue any component slot where all initial variants failed AST/symbol extraction
        empty_slots = [s for s in spec.slots if not any(c.valid for c in by_comp[s.comp_id])]
        if empty_slots:
            rescue_jobs = []
            for slot in empty_slots:
                req_syms = ", ".join(slot.required_symbols) if slot.required_symbols else slot.comp_id
                rescue_msgs = [
                    {"role": "system", "content": COMPONENT_SYSTEM_PROMPT},
                    {
                        "role": "user",
                        "content": (
                            f"<problem>\n{prompt.strip()}\n</problem>\n\n" + f"<shared_types_and_header>\n```python\n{spec.shared_header.strip()}\n```\n</shared_types_and_header>\n\n"
                            f"<component_contract>\n```python\n{slot.stub_code.strip()}\n```\n</component_contract>\n\n"
                            f"Implement ONLY `{slot.comp_id}` ({req_syms}) concisely and completely. "
                            f"Output a single ```python ... ``` block."
                        ),
                    },
                ]
                rescue_jobs.append(
                    (
                        slot,
                        {
                            "model": self.model,
                            "messages": rescue_msgs,
                            "max_tokens": self.component_max_tokens,
                            "temperature": 0.2,
                            "reasoning_effort": self.reasoning_effort,
                        },
                    )
                )
            rescue_resps = await asyncio.gather(*(self.backend_chat(r) for _, r in rescue_jobs))
            for (slot, _), r_resp in zip(rescue_jobs, rescue_resps, strict=True):
                _add_usage(usage, r_resp.get("usage") if isinstance(r_resp, Mapping) else None)
                r_txt, r_fin = _extract_choice_content(r_resp)
                r_raw = extract_code_block(r_txt, "python")
                r_clean = sanitize_component_candidate(
                    r_raw, shared_class_names=shared_classes, required_symbols=slot.required_symbols
                )
                r_ast = is_valid_python_syntax(r_clean)
                r_top = set(_extract_top_level_symbols(r_clean)) if r_ast else set()
                r_miss = tuple(sym for sym in slot.required_symbols if sym not in r_top)
                if r_ast and len(r_miss) == 0:
                    by_comp[slot.comp_id].insert(
                        0,
                        CandidateVariant(
                            comp_id=slot.comp_id,
                            variant_idx=99,
                            temperature=0.2,
                            code=r_clean,
                            ast_ok=True,
                            symbols_ok=True,
                            missing_symbols=(),
                            defined_symbols=_extract_all_defined_callable_or_class_names(r_clean),
                            clean_stop=(r_fin == "stop"),
                        ),
                    )
        return by_comp

    async def _wave2_verify_and_assemble(
        self,
        prompt: str,
        spec: ArchitectureSpec,
        variants_by_comp: dict[str, list[CandidateVariant]],
    ) -> tuple[IntegrationAttempt, list[IntegrationAttempt], dict[str, list[CandidateVariant]]]:
        """Wave 2: Zero-token isolated unit checks in `apex_sandbox` + `K^M` combinatorial search."""
        await self._progress("[ComponentSwarm · Wave 2] Running isolated sandbox checks + K^M integration...\n")

        # Step 2a: Parallel isolated component unit verification (`timeout=2.5s`)
        unit_tasks: list[tuple[CandidateVariant, Awaitable[tuple[int, int, bool, str, str, float]]]] = []
        for slot in spec.slots:
            u_test = spec.unit_tests.get(slot.comp_id, "").strip()
            for cand in variants_by_comp[slot.comp_id]:
                if not cand.valid:
                    continue
                isolated_mod, _ = splice_components(
                    spec.skeleton_code,
                    {slot.comp_id: cand.code},
                    keep_markers=True,
                )
                coro = asyncio.to_thread(
                    run_sandbox_test_harness,
                    isolated_mod,
                    u_test,
                    timeout=self.unit_timeout_sec,
                )
                unit_tasks.append((cand, coro))

        if unit_tasks:
            unit_results = await asyncio.gather(*(coro for _, coro in unit_tasks))
            for (cand, _), (u_pass, u_tot, no_err, err_txt, _, dt_ms) in zip(
                unit_tasks, unit_results, strict=True
            ):
                cand.unit_passed = u_pass
                cand.unit_total = u_tot
                cand.no_stderr = no_err
                cand.stderr = err_txt
                cand.runtime_ms = dt_ms

        # Rank variants per component (keep top 2 distinct valid variants per component for K^M search)
        ranked_by_comp: dict[str, list[CandidateVariant]] = {}
        top_pools: list[list[CandidateVariant]] = []
        per_slot_cap = 2 if len(spec.slots) >= 4 else min(3, max(2, self.max_combinations))
        for slot in spec.slots:
            ordered = sorted(variants_by_comp[slot.comp_id], key=lambda c: c.score_key(), reverse=True)
            ranked_by_comp[slot.comp_id] = ordered
            distinct_valid: list[CandidateVariant] = []
            seen_src: set[str] = set()
            for cand in ordered:
                if cand.valid and cand.code not in seen_src:
                    distinct_valid.append(cand)
                    seen_src.add(cand.code)
                if len(distinct_valid) >= per_slot_cap:
                    break
            if not distinct_valid:
                # Fallback to best raw candidate or original slot stub so assembly never crashes with empty list
                distinct_valid = [ordered[0]] if ordered else [
                    CandidateVariant(comp_id=slot.comp_id, variant_idx=0, temperature=0.0, code=slot.stub_code)
                ]
            top_pools.append(distinct_valid)

        # Combine architect integration tests + extracted public doctests/asserts from prompt
        prompt_asserts = extract_prompt_assertions(prompt)
        combined_integ_tests = "\n".join(
            part for part in (spec.integration_tests.strip(), prompt_asserts.strip()) if part
        )

        all_combos = list(itertools.product(*top_pools))
        # Sort combinations by aggregate isolated unit score so (top1, top1, ...) is tested FIRST
        all_combos.sort(
            key=lambda combo: tuple(
                sum(x)
                for x in zip(*(c.score_key() for c in combo))
            ),
            reverse=True,
        )
        capped_combos = all_combos[: max(1, self.max_combinations)]

        def _eval_combo(combo: tuple[CandidateVariant, ...]) -> IntegrationAttempt:
            rep_map = {c.comp_id: c.code for c in combo}
            idx_map = {c.comp_id: c.variant_idx for c in combo}
            cand_map = {c.comp_id: c for c in combo}
            assembled, spans = splice_components(spec.skeleton_code, rep_map, keep_markers=True)
            if not is_valid_python_syntax(assembled):
                return IntegrationAttempt(
                    combo_indices=idx_map,
                    assembled_code=assembled,
                    slot_line_spans=spans,
                    passed=0,
                    total=1,
                    perfect=False,
                    no_stderr=False,
                    stderr="SyntaxError in assembled skeleton",
                )
            p_cnt, t_cnt, no_err, err_txt, fail_expr, dt_ms = run_sandbox_test_harness(
                assembled,
                combined_integ_tests,
                timeout=self.integration_timeout_sec,
            )
            perfect = bool(no_err and p_cnt >= t_cnt and t_cnt >= 1)
            fail_cid: str | None = None
            if not perfect:
                fail_cid = pinpoint_failing_component(
                    assembled_code=assembled,
                    slot_line_spans=spans,
                    slots=spec.slots,
                    selected_variants=cand_map,
                    stderr=err_txt,
                    failing_expr=fail_expr,
                )
            return IntegrationAttempt(
                combo_indices=idx_map,
                assembled_code=assembled,
                slot_line_spans=spans,
                passed=p_cnt,
                total=t_cnt,
                perfect=perfect,
                no_stderr=no_err,
                stderr=err_txt,
                failing_expr=fail_expr,
                failing_comp_id=fail_cid,
                runtime_ms=dt_ms,
            )

        attempts: list[IntegrationAttempt] = []
        # Fast path: test top-1 combination first (~40ms). Only expand K^M grid if top-1 isn't 100% perfect!
        first_attempt = await asyncio.to_thread(_eval_combo, capped_combos[0])
        attempts.append(first_attempt)
        if first_attempt.perfect or len(capped_combos) == 1:
            return first_attempt, attempts, ranked_by_comp

        # Evaluate remaining combinations in small parallel batches, stopping early on first 100% pass
        batch_size = 4
        for offset in range(1, len(capped_combos), batch_size):
            batch = capped_combos[offset : offset + batch_size]
            batch_attempts = await asyncio.gather(
                *(asyncio.to_thread(_eval_combo, combo) for combo in batch)
            )
            attempts.extend(batch_attempts)
            for att in batch_attempts:
                if att.perfect:
                    return att, attempts, ranked_by_comp

        best_attempt = max(attempts, key=lambda a: a.score_key())
        return best_attempt, attempts, ranked_by_comp

    async def _wave3_surgical_repair(
        self,
        prompt: str,
        spec: ArchitectureSpec,
        best_attempt: IntegrationAttempt,
        variants_by_comp: dict[str, list[CandidateVariant]],
        usage: dict[str, int],
    ) -> tuple[IntegrationAttempt, str | None]:
        """Wave 3: Surgical 1-component repair (`max_tokens=1000`) when K^M integration fails."""
        target_cid = best_attempt.failing_comp_id or (spec.slots[-1].comp_id if spec.slots else None)
        if not target_cid:
            return best_attempt, None

        slot_map = {s.comp_id: s for s in spec.slots}
        target_slot = slot_map[target_cid]
        chosen_idx = best_attempt.combo_indices.get(target_cid, 0)
        cur_cand = next(
            (c for c in variants_by_comp[target_cid] if c.variant_idx == chosen_idx),
            variants_by_comp[target_cid][0],
        )

        await self._progress(
            f"[ComponentSwarm · Wave 3] Surgical 1-component repair on `{target_cid}` "
            f"({_summarize_sandbox_error(best_attempt.stderr) or 'failed integration assert'})...\n"
        )

        shared_classes = _extract_shared_class_names(spec.skeleton_code, spec.slots)
        req_syms = ", ".join(target_slot.required_symbols) if target_slot.required_symbols else target_cid
        err_excerpt = (best_attempt.stderr or "")[-1800:]
        prompt_asserts = extract_prompt_assertions(prompt)
        combined_integ_tests = "\n".join(
            part for part in (spec.integration_tests.strip(), prompt_asserts.strip()) if part
        )

        repair_payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": REPAIR_SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": (
                        f"<problem>\n{prompt.strip()}\n</problem>\n\n"
                        f"<frozen_skeleton>\n```python\n{spec.skeleton_code.strip()}\n```\n</frozen_skeleton>\n\n"
                        f"[FAILING COMPONENT: {target_cid} ({req_syms})]\n"
                        f"Current buggy implementation of `{target_cid}`:\n"
                        f"```python\n{cur_cand.code}\n```\n\n"
                        f"Failing integration expression: `{best_attempt.failing_expr or 'integration_tests'}`\n"
                        f"Sandbox Traceback:\n```\n{err_excerpt}\n```\n\n"
                        f"Output a single ```python ... ``` block containing ONLY the fixed `{target_cid}` implementation."
                    ),
                },
            ],
            "max_tokens": self.repair_max_tokens,
            "temperature": 0.2,
            "reasoning_effort": self.reasoning_effort,
            "thinking_token_budget": 256,
        }
        resp = await self.backend_chat(repair_payload)
        _add_usage(usage, resp.get("usage") if isinstance(resp, Mapping) else None)
        raw_txt, _ = _extract_choice_content(resp)
        fixed_raw = extract_code_block(raw_txt, "python")
        fixed_clean = sanitize_component_candidate(
            fixed_raw,
            shared_class_names=shared_classes,
            required_symbols=target_slot.required_symbols,
        )
        if not is_valid_python_syntax(fixed_clean):
            return best_attempt, None

        defined_top = set(_extract_top_level_symbols(fixed_clean))
        if any(sym not in defined_top for sym in target_slot.required_symbols):
            return best_attempt, None

        rep_map: dict[str, str] = {}
        for s in spec.slots:
            if s.comp_id == target_cid:
                rep_map[s.comp_id] = fixed_clean
            else:
                v_i = best_attempt.combo_indices.get(s.comp_id, 0)
                v_cand = next(
                    (c for c in variants_by_comp[s.comp_id] if c.variant_idx == v_i),
                    variants_by_comp[s.comp_id][0],
                )
                rep_map[s.comp_id] = v_cand.code

        repaired_assembled, repaired_spans = splice_components(
            spec.skeleton_code,
            rep_map,
            keep_markers=True,
        )
        if not is_valid_python_syntax(repaired_assembled):
            return best_attempt, None

        p_cnt, t_cnt, no_err, err_txt, fail_expr, dt_ms = await asyncio.to_thread(
            run_sandbox_test_harness,
            repaired_assembled,
            combined_integ_tests,
            timeout=self.integration_timeout_sec,
        )
        repaired_attempt = IntegrationAttempt(
            combo_indices={**best_attempt.combo_indices, target_cid: -1},
            assembled_code=repaired_assembled,
            slot_line_spans=repaired_spans,
            passed=p_cnt,
            total=t_cnt,
            perfect=bool(no_err and p_cnt >= t_cnt and t_cnt >= 1),
            no_stderr=no_err,
            stderr=err_txt,
            failing_expr=fail_expr,
            failing_comp_id=None if (no_err and p_cnt >= t_cnt) else target_cid,
            runtime_ms=dt_ms,
        )
        if repaired_attempt.score_key() > best_attempt.score_key():
            # Persist repaired code under variant_idx=-1 so final marker-stripping re-splice can look it up
            variants_by_comp[target_cid].append(
                CandidateVariant(
                    comp_id=target_cid,
                    variant_idx=-1,
                    temperature=0.2,
                    code=fixed_clean,
                    ast_ok=True,
                    symbols_ok=True,
                    clean_stop=True,
                )
            )
            return repaired_attempt, target_cid
        return best_attempt, None

    async def _fallback_monolith(
        self,
        prompt: str,
        usage: dict[str, int],
        t0: float,
        reason: str,
    ) -> ComponentSwarmResult:
        """Fallback path when Wave 0 determines `decomposable=False`."""
        n_fb = min(4, self.lanes)
        temps = (0.2, 0.4, 0.6, 0.7)
        reqs = [
            {
                "model": self.model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Return a complete, self-contained Python 3.12 module inside a single ```python ... ``` block.",
                    },
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": 8192,
                "temperature": temps[i % len(temps)],
                "reasoning_effort": self.reasoning_effort,
                "thinking_token_budget": 512,
            }
            for i in range(n_fb)
        ]
        resps = await asyncio.gather(*(self.backend_chat(r) for r in reqs))
        prompt_asserts = extract_prompt_assertions(prompt)
        best_code = ""
        best_score = (-1, -1, -1)
        for resp in resps:
            _add_usage(usage, resp.get("usage") if isinstance(resp, Mapping) else None)
            txt, fin = _extract_choice_content(resp)
            cand = strip_main_guard(extract_code_block(txt, "python"))
            if not is_valid_python_syntax(cand):
                continue
            p_cnt, _, no_err, _, _, _ = await asyncio.to_thread(
                run_sandbox_test_harness, cand, prompt_asserts, timeout=self.unit_timeout_sec
            )
            sc = (int(no_err), p_cnt, int(fin == "stop"))
            if sc > best_score:
                best_score = sc
                best_code = cand
        return ComponentSwarmResult(
            code=best_code,
            decomposable=False,
            components=[],
            selected_variants={},
            repaired_component=None,
            integration_passed=max(0, best_score[1]),
            integration_total=1,
            integration_perfect=bool(best_score[0] == 1),
            combinations_tested=n_fb,
            usage=usage,
            wall_sec=round(time.perf_counter() - t0, 3),
            wave_stats={"fallback_reason": reason},
        )

    async def solve_detailed(self, prompt: str) -> ComponentSwarmResult:
        """Run full Wave 0 -> Wave 1 -> Wave 2 -> [Wave 3] pipeline and return rich diagnostics."""
        t0 = time.perf_counter()
        usage = _new_usage()

        t_w0 = time.perf_counter()
        spec = await self._wave0_architect(prompt, usage)
        w0_sec = round(time.perf_counter() - t_w0, 3)

        if not spec.decomposable or not spec.slots:
            return await self._fallback_monolith(prompt, usage, t0, spec.reason)

        t_w1 = time.perf_counter()
        variants_by_comp = await self._wave1_generate_variants(prompt, spec, usage)
        w1_sec = round(time.perf_counter() - t_w1, 3)

        t_w2 = time.perf_counter()
        best_attempt, all_attempts, ranked_by_comp = await self._wave2_verify_and_assemble(
            prompt, spec, variants_by_comp
        )
        w2_sec = round(time.perf_counter() - t_w2, 3)

        repaired_cid: str | None = None
        w3_sec = 0.0
        if not best_attempt.perfect and self.enable_surgical_repair:
            t_w3 = time.perf_counter()
            best_attempt, repaired_cid = await self._wave3_surgical_repair(
                prompt, spec, best_attempt, variants_by_comp, usage
            )
            w3_sec = round(time.perf_counter() - t_w3, 3)

        final_replacements: dict[str, str] = {}
        for slot in spec.slots:
            chosen_v = best_attempt.combo_indices.get(slot.comp_id, 0)
            chosen_cand = next(
                (c for c in variants_by_comp[slot.comp_id] if c.variant_idx == chosen_v),
                ranked_by_comp[slot.comp_id][0],
            )
            final_replacements[slot.comp_id] = chosen_cand.code

        final_code, _ = splice_components(
            spec.skeleton_code,
            final_replacements,
            keep_markers=not self.strip_markers_in_final,
        )

        return ComponentSwarmResult(
            code=final_code,
            decomposable=True,
            components=[s.comp_id for s in spec.slots],
            selected_variants=dict(best_attempt.combo_indices),
            repaired_component=repaired_cid,
            integration_passed=best_attempt.passed,
            integration_total=best_attempt.total,
            integration_perfect=best_attempt.perfect,
            combinations_tested=len(all_attempts),
            usage=usage,
            wall_sec=round(time.perf_counter() - t0, 3),
            wave_stats={
                "wave0_sec": w0_sec,
                "wave1_sec": w1_sec,
                "wave2_sec": w2_sec,
                "wave3_sec": w3_sec,
                "per_component_unit_scores": {
                    cid: [
                        {
                            "variant_idx": c.variant_idx,
                            "ast_ok": c.ast_ok,
                            "symbols_ok": c.symbols_ok,
                            "unit_passed": c.unit_passed,
                            "unit_total": c.unit_total,
                            "no_stderr": c.no_stderr,
                            "clean_stop": c.clean_stop,
                        }
                        for c in cands
                    ]
                    for cid, cands in ranked_by_comp.items()
                },
            },
        )

    async def solve(self, prompt: str) -> str:
        """Solve `prompt` and return final assembled Python module code."""
        res = await self.solve_detailed(prompt)
        return res.code


async def _cli_main(args: argparse.Namespace) -> int:
    prompt = args.file.read_text(encoding="utf-8") if args.file else sys.stdin.read()
    if not prompt.strip():
        raise SystemExit("Provide a non-empty Python problem specification.")
    swarm = ComponentSwarm(
        endpoint=args.endpoint,
        model=args.model,
        lanes=args.lanes,
        reasoning_effort=args.reasoning_effort,
        on_progress=lambda m: sys.stderr.write(m),
    )
    res = await swarm.solve_detailed(prompt)
    if args.summary_json:
        args.summary_json.write_text(
            json.dumps(
                {
                    "decomposable": res.decomposable,
                    "components": res.components,
                    "selected_variants": res.selected_variants,
                    "repaired_component": res.repaired_component,
                    "integration_passed": res.integration_passed,
                    "integration_total": res.integration_total,
                    "integration_perfect": res.integration_perfect,
                    "combinations_tested": res.combinations_tested,
                    "usage": res.usage,
                    "wall_sec": res.wall_sec,
                    "wave_stats": res.wave_stats,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
    print(res.code, end="" if res.code.endswith("\n") else "\n")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", nargs="?", type=Path, help="Problem prompt file (defaults to stdin)")
    parser.add_argument(
        "--endpoint",
        default=os.environ.get("APEX_BACKEND_URL", "http://127.0.0.1:18888"),
    )
    parser.add_argument(
        "--model",
        default=os.environ.get("APEX_BACKEND_MODEL", "thinkingmachines/Inkling-2-Mini"),
    )
    parser.add_argument("--lanes", type=int, default=8)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument("--summary-json", type=Path, default=None)
    args = parser.parse_args(argv)
    return asyncio.run(_cli_main(args))


if __name__ == "__main__":
    raise SystemExit(main())
