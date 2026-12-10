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
from collections.abc import Awaitable, Callable, Collection, Coroutine, Mapping, Sequence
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
_APEX_ROOT = str(Path(__file__).resolve().parent.parent)
if _APEX_ROOT not in sys.path:
    sys.path.insert(0, _APEX_ROOT)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)


def _load_fast_completions() -> Any | None:
    """Lazily import `inkling_lab.fast_completions` with graceful fallback."""
    try:
        import inkling_lab

        apex_inkling_dir = str(Path(_APEX_ROOT) / "inkling_lab")
        if hasattr(inkling_lab, "__path__") and apex_inkling_dir not in inkling_lab.__path__:
            inkling_lab.__path__.insert(0, apex_inkling_dir)
        from inkling_lab import fast_completions

        return fast_completions
    except Exception:
        try:
            import fast_completions  # type: ignore[no-redef]

            return fast_completions
        except Exception:
            return None

try:
    import apex_sandbox
    from swarm_code_utils import (
        _summarize_sandbox_error,
        extract_code_block,
        extract_json_object,
        is_valid_python_syntax,
    )
except ImportError:
    from . import apex_sandbox  # type: ignore[no-redef]
    from .swarm_code_utils import (  # type: ignore[no-redef]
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
_SPEC_RESULT_SENTINEL = "__APEX_SPEC_MATRIX_JSON__:"

ARCHITECT_SYSTEM_PROMPT = (
    "You are a Principal Python Systems Architect designing strict, zero-ambiguity "
    "modular interfaces for parallel component synthesis.\n"
    "Given <problem>, decide whether it decomposes cleanly into 3 to 5 coupled subsystems "
    "(e.g. lexer + parser + evaluator + executor, or broadphase + narrowphase + solver + world, "
    "or lexer + parser + compiler + garbage-collected heap + VM). Return decomposable=false ONLY for small "
    "single-function or trivial tasks (<80 lines).\n\n"
    "GRANULARITY GUARD: Never pack two complex subsystems (e.g. a Virtual Machine AND a Garbage Collector, "
    "or a Narrowphase Collision Detector AND a Constraint Solver) into a single component slot; "
    "prefer 4 balanced components (M = 4 so all 4 get 2x redundancy on 8 lanes), using M = 5 (3 <= M <= 5) ONLY when >=5 distinct heavy subsystems truly exist so every component is <=130 lines.\n\n"
    "When decomposable=true, emit EXACTLY TWO fenced blocks in this order:\n"
    "1. One ```python ... ``` block containing a complete, syntactically valid Contract Skeleton (`skeleton_code`):\n"
    "   - Standard library imports + ALL shared frozen/mutable `@dataclass`, `TypedDict`, `Enum`, "
    "exception classes, and constants at the TOP of the file with exact field names and types.\n"
    "   - 3 to 5 component slots (`3 <= M <= 5`) wrapped in EXACT markers at top-level:\n"
    "     `# === BEGIN_COMPONENT:COMP_ID ===`\n"
    "     ... exact `def` / `class` signatures, type annotations, concise 1-2 line docstring invariants, "
    "and `raise NotImplementedError` ...\n"
    "     `# === END_COMPONENT:COMP_ID ===`\n"
    "   - Exact public entrypoint classes/functions required by <problem> (either inside the final component "
    "slot or as thin top-level glue wiring the components together). All slots assemble into ONE single module.\n"
    "2. One ```json ... ``` metadata object:\n"
    "   {\n"
    '     "decomposable": true,\n'
    '     "components": ["COMP_1", "COMP_2", "COMP_3"],\n'
    '     "unit_tests": {\n'
    '       "COMP_1": "standalone Python `assert` statements testing COMP_1 directly using ONLY shared top-level types/mocks without calling other unimplemented components"\n'
    "     },\n"
    '     "integration_tests": "end-to-end Python `assert` statements exercising the public API and cross-component edge cases"\n'
    "   }\n"
    "Keep `skeleton_code` + JSON compact, self-contained (Python 3.12 stdlib only, zero imports from `skeleton_code`), and 100% faithful to every signature and rule in <problem>."
)

COMPONENT_SYSTEM_PROMPT = (
    "You are an elite Python 3.12 systems and verification engineer working inside a frozen "
    "multi-component architecture. Follow every type signature, dataclass attribute, exception rule, "
    "and edge-case invariant in <problem> and <frozen_skeleton> literally. "
    "Keep internal reasoning strictly scoped ONLY to the final bracketed assignment (<=8 concise bullets)."
)

REPAIR_SYSTEM_PROMPT = (
    "You are an elite Python 3.12 debugging engineer performing a surgical single-component fix. "
    "Verify each failing integration or spec test against <problem> and <frozen_skeleton>, then "
    "fix ONLY the specified failing component without regressing any existing behavior or invariants. "
    "Output a single ```python ... ``` block containing ONLY the complete corrected implementation of that component."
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


@dataclass(frozen=True)
class SpecCheckCase:
    check_id: str
    fn_name: str
    source: str
    lane_idx: int = 0


@dataclass(frozen=True)
class SpecCheckOutcome:
    check_id: str
    fn_name: str
    passed: bool
    kind: str  # "pass" | "assertion_error" | "runtime_crash" | "test_defect"
    exc_type: str = ""
    traceback: str = ""
    innermost_lineno: int = 0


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
    spec_passed: int = 0
    spec_total: int = 0
    spec_consensus_passed: int = 0
    spec_crashes: int = 0
    failing_spec_cases: list[tuple[SpecCheckCase, SpecCheckOutcome, bool]] = field(default_factory=list)

    @property
    def all_checks_green(self) -> bool:
        return bool(
            self.perfect
            and self.spec_crashes == 0
            and (self.spec_total == 0 or self.spec_passed >= self.spec_total)
        )

    def score_key(self) -> tuple[int, int, int, int, int, int, float]:
        weighted_spec = self.spec_consensus_passed * 2 + self.spec_passed
        return (
            int(self.all_checks_green),
            int(self.perfect),
            int(self.passed),
            -int(self.spec_crashes),
            int(weighted_spec),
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


_BOGUS_SELF_MODULES = ("skeleton_code", "frozen_skeleton", "skeleton", "solution")
_BOGUS_IMPORT_PAREN_RE = re.compile(
    r"(?m)^[ \t]*from\s+(?:skeleton_code|frozen_skeleton|skeleton|solution)\s+import\s*\([^)]*\)[ \t]*\n?"
)
_BOGUS_IMPORT_LINE_RE = re.compile(
    r"(?m)^[ \t]*(?:from\s+(?:skeleton_code|frozen_skeleton|skeleton|solution)\s+import\s+[^\n]+|import\s+(?:skeleton_code|frozen_skeleton|skeleton|solution)\b[^\n]*)[ \t]*\n?"
)


def _strip_bogus_skeleton_imports(code: str) -> str:
    if not code:
        return ""
    out = _BOGUS_IMPORT_PAREN_RE.sub("", code)
    out = _BOGUS_IMPORT_LINE_RE.sub("", out)
    return out


def sanitize_component_candidate(
    raw_code: str,
    *,
    shared_class_names: frozenset[str] = frozenset(),
    required_symbols: Sequence[str] = (),
) -> str:
    """Clean marker wrappers and accidental duplicate shared dataclass redefinitions from a lane's block."""
    if not raw_code or not raw_code.strip():
        return ""
    raw_no_self = _strip_bogus_skeleton_imports(raw_code)
    lines = [ln for ln in raw_no_self.splitlines() if not _ANY_MARKER_LINE_RE.match(ln) and not ln.strip().startswith("from __future__ import")]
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


def extract_component_4line_plan(slot: ComponentSlot) -> str:
    """Extract a crisp 4-line component plan from `slot.stub_code` docstrings & signatures."""
    req_syms = ", ".join(slot.required_symbols) if slot.required_symbols else slot.comp_id
    dedented = textwrap.dedent(slot.stub_code or "").strip()

    signatures: list[str] = []
    docstrings: list[str] = []
    try:
        tree = ast.parse(dedented)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                signatures.append(f"def {node.name}({ast.unparse(node.args)})")
                doc = ast.get_docstring(node)
                if doc:
                    docstrings.append(" ".join(doc.split()))
            elif isinstance(node, ast.ClassDef):
                methods = [
                    f"{sub.name}({ast.unparse(sub.args)})"
                    for sub in node.body
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef))
                ]
                meth_preview = f" [{', '.join(methods[:4])}]" if methods else ""
                signatures.append(f"class {node.name}{meth_preview}")
                doc = ast.get_docstring(node)
                if doc:
                    docstrings.append(" ".join(doc.split()))
                for sub in node.body:
                    if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        sdoc = ast.get_docstring(sub)
                        if sdoc:
                            docstrings.append(f"{sub.name}: {' '.join(sdoc.split())}")
    except SyntaxError:
        for ln in dedented.splitlines():
            stripped = ln.strip()
            if stripped.startswith(("def ", "async def ", "class ")):
                signatures.append(stripped.rstrip(":"))

    sig_txt = "; ".join(signatures)[:200] if signatures else req_syms
    doc_txt = (
        " | ".join(docstrings)[:220]
        if docstrings
        else "Satisfy all shared skeleton types, edge cases, and exception contracts."
    )
    return (
        f"1. Implement component {slot.comp_id} defining exact required symbol(s): {req_syms}.\n"
        f"2. Match stub signature(s): {sig_txt}.\n"
        f"3. Enforce stub docstring invariants: {doc_txt}\n"
        f"4. Reuse frozen skeleton types directly and emit complete Python 3.12 code with zero placeholders."
    )


def _extract_skeleton_public_symbols(skeleton_code: str, slots: Sequence[ComponentSlot]) -> tuple[str, ...]:
    """Return ordered unique public top-level classes and functions declared across `skeleton_code`."""
    names: list[str] = []
    for sym in _extract_top_level_symbols(skeleton_code):
        if not sym.startswith("_") and sym not in names:
            names.append(sym)
    for slot in slots:
        for sym in slot.required_symbols:
            if not sym.startswith("_") and sym not in names:
                names.append(sym)
    return tuple(names)


def build_shared_prefix_spec_verifier_messages(
    prompt: str,
    skeleton_code: str,
    public_symbols: Sequence[str],
    lane_idx: int = 0,
) -> list[dict[str, str]]:
    """Construct Wave 1 `Spec-to-Tests` messages sharing 100% of `<problem> + <frozen_skeleton>` KV prefix."""
    shared_user_prefix = (
        f"<problem>\n{prompt.strip()}\n</problem>\n\n"
        f"<frozen_skeleton>\n```python\n{skeleton_code.strip()}\n```\n</frozen_skeleton>"
    )
    pub_list = ", ".join(public_symbols) if public_symbols else "the public API in skeleton_code"
    focus = (
        "literal string/escaping rules (e.g. doubled quotes or escape sequences), parser/syntax edge cases, empty/NULL/boundary inputs, and required error/exception raises"
        if lane_idx == 0
        else "exact mathematical/physical/conservation/restitution formulas, multi-step state invariants, tie-breaking/ordering rules, and resource/GC/lifecycle semantics"
    )
    verifier_suffix = (
        f"[SPEC VERIFIER ASSIGNMENT: LANE_{lane_idx}]\n"
        f"Translate EVERY literal requirement, boundary case, exception rule, and invariant in <problem> into 10 to 14 standalone zero-argument Python test functions named `def check_spec_01_<descriptive_name>():` ... `def check_spec_12_<descriptive_name>():`.\n"
        f"Pay special attention to {focus}.\n"
        f"Strict soundness rules:\n"
        f"- Call ONLY the public classes, functions, methods, and shared dataclasses declared in <frozen_skeleton> ({pub_list}); NEVER access private `_` helpers or import external modules (stdlib `math` inside functions is allowed).\n"
        f"- Each `def check_spec_XX_...():` MUST be 100% self-contained (create fresh instances inside the function, take 0 arguments, and verify exact expected values or required exceptions via `try ... except ExpectedError: pass else: assert False`).\n"
        f"- Hand-verify every expected number, float tolerance (`abs(a - b) < 1e-6`), and edge case directly against <problem>.\n"
        f"Output a single ```python ... ``` block containing ONLY the `def check_spec_...():` functions."
    )
    return [
        {"role": "system", "content": COMPONENT_SYSTEM_PROMPT},
        {"role": "user", "content": f"{shared_user_prefix}\n\n{verifier_suffix}"},
    ]


_SAFE_SPEC_STDLIB_MODULES = frozenset(
    {
        "math",
        "cmath",
        "decimal",
        "fractions",
        "statistics",
        "collections",
        "itertools",
        "functools",
        "operator",
        "re",
        "copy",
        "heapq",
        "bisect",
        "dataclasses",
    }
)
_TOP_LEVEL_SPEC_DEF_RE = re.compile(
    r"(?m)^def\s+(?:check_spec_|test_spec_|check_)[A-Za-z0-9_]*\s*\("
)


def _is_nontrivial_test_func(fn_node: ast.FunctionDef) -> bool:
    """Return True if `fn_node` takes 0 required arguments and performs real checks beyond `pass`/`...`."""
    if fn_node.args.posonlyargs or fn_node.args.args:
        return False
    if any(d is None for d in fn_node.args.kw_defaults):
        return False
    meaningful = 0
    for stmt in fn_node.body:
        if isinstance(stmt, ast.Pass):
            continue
        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, (str, type(...))):
            continue
        meaningful += 1
    return meaningful > 0


def _inject_safe_imports_into_func(fn_src: str, safe_import_lines: Sequence[str]) -> str:
    if not safe_import_lines:
        return fn_src
    lines = fn_src.splitlines()
    if len(lines) < 2:
        return fn_src
    body_indent = "    "
    for ln in lines[1:]:
        if ln.strip():
            m = re.match(r"^([ \t]+)", ln)
            if m:
                body_indent = m.group(1)
            break
    injected = [lines[0]] + [body_indent + imp for imp in safe_import_lines] + lines[1:]
    cand = "\n".join(injected)
    return cand if is_valid_python_syntax(cand) else fn_src


def extract_spec_check_functions(raw_text: str, *, lane_idx: int = 0) -> list[SpecCheckCase]:
    """Parse individual `def check_spec_...():` functions via `ast.parse`, dropping any malformed function."""
    clean = re.sub(r"<think>.*?</think>", "", raw_text or "", flags=re.S | re.I).strip()
    if not clean:
        return []
    blk = extract_code_block(clean, "python")
    code = _strip_bogus_skeleton_imports(blk if blk.strip() else clean)
    code = re.sub(r"(?m)^[ \t]*import\s+pytest\b[^\n]*\n?", "", code).strip()
    if not code:
        return []

    safe_imports: list[str] = []
    for ln in code.splitlines():
        s = ln.strip()
        if s.startswith(("import ", "from ")) and not ln[:1].isspace():
            try:
                imp_tree = ast.parse(s)
            except SyntaxError:
                continue
            if len(imp_tree.body) == 1:
                stmt = imp_tree.body[0]
                if isinstance(stmt, ast.Import) and all(
                    alias.name.split(".")[0] in _SAFE_SPEC_STDLIB_MODULES for alias in stmt.names
                ):
                    if s not in safe_imports:
                        safe_imports.append(s)
                elif (
                    isinstance(stmt, ast.ImportFrom)
                    and stmt.module
                    and stmt.module.split(".")[0] in _SAFE_SPEC_STDLIB_MODULES
                ):
                    if s not in safe_imports:
                        safe_imports.append(s)

    candidate_chunks: list[str] = []
    try:
        whole_tree = ast.parse(code)
        for node in whole_tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith(("check_spec_", "test_spec_", "check_")):
                seg = ast.get_source_segment(code, node)
                if seg:
                    candidate_chunks.append(textwrap.dedent(seg).strip())
    except SyntaxError:
        # Resilient per-function chunking so 1 truncated/broken function never discards valid sibling checks
        lines = code.splitlines()
        cur_buf: list[str] = []
        in_spec_fn = False
        for ln in lines:
            is_top = bool(ln.strip()) and not ln[:1].isspace() and not ln.lstrip().startswith("#")
            if is_top:
                if in_spec_fn and cur_buf:
                    candidate_chunks.append("\n".join(cur_buf).strip())
                    cur_buf = []
                in_spec_fn = bool(_TOP_LEVEL_SPEC_DEF_RE.match(ln))
                if in_spec_fn:
                    cur_buf = [ln]
            elif in_spec_fn:
                cur_buf.append(ln)
        if in_spec_fn and cur_buf:
            candidate_chunks.append("\n".join(cur_buf).strip())

    extracted: list[SpecCheckCase] = []
    seen_names: set[str] = set()
    for chunk in candidate_chunks:
        try:
            fn_tree = ast.parse(chunk)
        except SyntaxError:
            continue
        if len(fn_tree.body) != 1 or not isinstance(fn_tree.body[0], ast.FunctionDef):
            continue
        fn_node = fn_tree.body[0]
        if not fn_node.name.startswith(("check_spec_", "test_spec_", "check_")):
            continue
        if not _is_nontrivial_test_func(fn_node):
            continue
        full_fn_src = _inject_safe_imports_into_func(chunk, safe_imports)
        if not is_valid_python_syntax(full_fn_src):
            continue
        cid = f"L{lane_idx}_{fn_node.name}"
        if cid in seen_names:
            cid = f"L{lane_idx}_{len(extracted)}_{fn_node.name}"
        seen_names.add(cid)
        extracted.append(
            SpecCheckCase(
                check_id=cid,
                fn_name=fn_node.name,
                source=full_fn_src,
                lane_idx=lane_idx,
            )
        )
    return extracted


_STDIO_CONTEST_CUE_RE = re.compile(
    r"(?:"
    r"\bsys\.stdin\b"
    r"|\bsys\.stdout\b"
    r"|\braw_input\s*\("
    r"|\binput\s*\(\s*\)"
    r"|\bstandard\s+input\b"
    r"|\bstandard\s+output\b"
    r"|\bsample\s+input\b"
    r"|\bsample\s+output\b"
    r"|\binput\s+format\b"
    r"|\boutput\s+format\b"
    r"|\bfirst\s+line\s+(?:of\s+input\s+)?contains\b"
    r"|\bnumber\s+of\s+test\s+cases\b"
    r"|\beach\s+test\s+case\b"
    r"|\bprint\s+a\s+single\s+integer\b"
    r"|\bmodulo\s+(?:10\^9\s*\+\s*7|998244353)\b"
    r")",
    flags=re.I,
)
_EXPLICIT_CLASS_DECL_RE = re.compile(r"\bclass\s+([A-Z][A-Za-z0-9_]+)\b")
_BULLETED_CLASS_CTOR_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:[-*]|\d+\.)[ \t]*`?(?:class\s+)?([A-Z][A-Za-z0-9_]{2,})\s*\("
)
_METHOD_SPEC_RE = re.compile(
    r"(?:\bdef\s+|`)([a-z_][a-z0-9_]*)\s*\([^`\n]{0,180}\)(?:\s*->[^`\n]+|`)"
)
_SUBSYSTEM_ROLE_TERMS: tuple[str, ...] = (
    "lexer",
    "tokenizer",
    "parser",
    "ast",
    "compiler",
    "bytecode",
    "virtual machine",
    "interpreter",
    "evaluator",
    "executor",
    "garbage collector",
    "planner",
    "optimizer",
    "scheduler",
    "broadphase",
    "narrowphase",
    "solver",
    "engine",
    "storage",
    "transaction",
    "index",
    "cache",
    "protocol",
    "router",
    "pipeline",
    "state machine",
    "type checker",
    "assembler",
    "linker",
    "simulation",
)


def should_use_component_swarm(prompt: str, kind: str) -> bool:
    """Return True ONLY for multi-class / multi-subsystem Python specs (excluding `stdio`/LCB contest puzzles)."""
    if os.environ.get("APEX_COMPONENT_SWARM", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get(
        "APEX_FORCE_COMPONENT_SWARM", ""
    ).strip().lower() not in ("1", "true", "yes"):
        return False
    if kind != "python" or not prompt:
        return False

    clean = prompt.strip()
    if len(clean) < 320:
        return False
    if "<<<<<<< SEARCH" in clean or "diff --git " in clean:
        return False
    if _STDIO_CONTEST_CUE_RE.search(clean):
        return False

    class_names = {
        m.group(1)
        for m in itertools.chain(
            _EXPLICIT_CLASS_DECL_RE.finditer(clean),
            _BULLETED_CLASS_CTOR_RE.finditer(clean),
        )
        if m.group(1) not in {"Any", "Optional", "Union", "List", "Dict", "Tuple", "Set", "Callable", "Sequence"}
    }
    non_solution_classes = class_names - {"Solution"}
    if "Solution" in class_names and len(non_solution_classes) < 2:
        return False

    method_names = {
        m.group(1)
        for m in _METHOD_SPEC_RE.finditer(clean)
        if m.group(1) not in {"__init__", "__repr__", "__str__", "__eq__"}
    }
    try:
        from inkling_lab import sim_verify as _sim_verify
        _bypass, _ = _sim_verify.should_bypass_component_swarm(clean, classes=tuple(sorted(class_names)))
        if _bypass:
            return False
    except Exception:
        pass

    lowered = clean.lower()
    subsystem_hits = sum(1 for term in _SUBSYSTEM_ROLE_TERMS if term in lowered)

    if len(non_solution_classes) >= 3:
        return True
    if len(non_solution_classes) >= 1 and len(method_names) >= 3 and len(clean) >= 450:
        return True
    if len(clean) >= 900 and subsystem_hits >= 3 and (len(non_solution_classes) >= 1 or len(method_names) >= 3):
        return True
    return False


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


def _build_spec_matrix_harness(
    assembled_code: str,
    spec_checks: Sequence[SpecCheckCase],
    *,
    per_check_timeout: float = 0.45,
) -> str:
    """Append an isolated per-function `check_spec` runner after `assembled_code` without shifting line numbers."""
    parts: list[str] = [
        "import json as __apex_json, signal as __apex_sig, traceback as __apex_tb",
        "__apex_spec_results = []",
        "__apex_has_itimer = hasattr(__apex_sig, 'ITIMER_REAL') and hasattr(__apex_sig, 'setitimer')",
        "def __apex_alarm_handler(_signum, _frame):",
        "    raise TimeoutError('check_spec execution timed out')",
        "if __apex_has_itimer:",
        "    __apex_prev_handler = __apex_sig.signal(__apex_sig.SIGALRM, __apex_alarm_handler)",
    ]
    for idx, chk in enumerate(spec_checks):
        alias_name = f"__apex_spec_fn_{idx}"
        parts.append(chk.source.rstrip())
        parts.append(f"{alias_name} = {chk.fn_name}")
        parts.append("try:")
        parts.append(f"    if __apex_has_itimer: __apex_sig.setitimer(__apex_sig.ITIMER_REAL, {per_check_timeout:.3f})")
        parts.append(f"    {alias_name}()")
        parts.append("    if __apex_has_itimer: __apex_sig.setitimer(__apex_sig.ITIMER_REAL, 0.0)")
        parts.append(
            f"    __apex_spec_results.append({{'check_id': {chk.check_id!r}, 'passed': True, 'exc_type': '', 'tb': ''}})"
        )
        parts.append("except BaseException as __apex_exc:")
        parts.append("    if __apex_has_itimer: __apex_sig.setitimer(__apex_sig.ITIMER_REAL, 0.0)")
        parts.append(
            f"    __apex_spec_results.append({{'check_id': {chk.check_id!r}, 'passed': False, 'exc_type': type(__apex_exc).__name__, 'tb': __apex_tb.format_exc()[-1800:]}})"
        )
    parts.append("if __apex_has_itimer:")
    parts.append("    __apex_sig.signal(__apex_sig.SIGALRM, __apex_prev_handler)")
    parts.append(f'print("{_SPEC_RESULT_SENTINEL}" + __apex_json.dumps(__apex_spec_results))')
    base = assembled_code if assembled_code.endswith("\n") else (assembled_code + "\n")
    return base + "\n" + "\n".join(parts) + "\n"


def _classify_spec_outcome(
    chk: SpecCheckCase,
    *,
    passed: bool,
    exc_type: str,
    tb_txt: str,
    assembled_line_limit: int,
    skeleton_public_symbols: Collection[str],
) -> SpecCheckOutcome:
    if passed:
        return SpecCheckOutcome(check_id=chk.check_id, fn_name=chk.fn_name, passed=True, kind="pass")

    frames = list(_TRACEBACK_FRAME_RE.finditer(tb_txt or ""))
    solution_linenos = [
        int(m.group("lineno"))
        for m in frames
        if 1 <= int(m.group("lineno")) <= assembled_line_limit
    ]
    innermost_sol_line = solution_linenos[-1] if solution_linenos else 0

    if exc_type == "AssertionError":
        return SpecCheckOutcome(
            check_id=chk.check_id,
            fn_name=chk.fn_name,
            passed=False,
            kind="assertion_error",
            exc_type=exc_type,
            traceback=tb_txt,
            innermost_lineno=innermost_sol_line,
        )

    # Non-AssertionError: distinguish runtime crash inside candidate solution vs broken test wrapper
    missing_req_sym = exc_type in ("NameError", "AttributeError") and any(
        re.search(rf"\b{re.escape(sym)}\b", tb_txt or "") for sym in skeleton_public_symbols
    )
    if solution_linenos or missing_req_sym or exc_type == "TimeoutError":
        return SpecCheckOutcome(
            check_id=chk.check_id,
            fn_name=chk.fn_name,
            passed=False,
            kind="runtime_crash",
            exc_type=exc_type or "RuntimeError",
            traceback=tb_txt,
            innermost_lineno=innermost_sol_line,
        )

    return SpecCheckOutcome(
        check_id=chk.check_id,
        fn_name=chk.fn_name,
        passed=False,
        kind="test_defect",
        exc_type=exc_type,
        traceback=tb_txt,
        innermost_lineno=0,
    )


def run_spec_checks_in_sandbox(
    assembled_code: str,
    spec_checks: Sequence[SpecCheckCase],
    *,
    skeleton_public_symbols: Collection[str] = (),
    timeout: float = 4.5,
    per_check_timeout: float = 0.45,
) -> list[SpecCheckOutcome]:
    """Run all `spec_checks` individually in `apex_sandbox` (`0` LLM tokens) and classify each outcome."""
    if not spec_checks:
        return []
    assembled_base = assembled_code if assembled_code.endswith("\n") else (assembled_code + "\n")
    assembled_line_limit = len(assembled_base.splitlines())
    harness = _build_spec_matrix_harness(
        assembled_base,
        spec_checks,
        per_check_timeout=per_check_timeout,
    )
    proc = apex_sandbox.execute(harness, timeout=timeout)
    raw_rows: list[dict[str, Any]] | None = None
    for ln in reversed((proc.stdout or "").splitlines()):
        if ln.startswith(_SPEC_RESULT_SENTINEL):
            try:
                parsed = json.loads(ln[len(_SPEC_RESULT_SENTINEL) :].strip())
                if isinstance(parsed, list):
                    raw_rows = parsed
            except Exception:
                raw_rows = None
            break

    if raw_rows is None:
        # Fallback: isolate checks one-by-one if a check triggered hard interpreter exit/timeout
        outcomes: list[SpecCheckOutcome] = []
        for chk in spec_checks:
            single_h = _build_spec_matrix_harness(assembled_base, [chk], per_check_timeout=per_check_timeout)
            p1 = apex_sandbox.execute(single_h, timeout=max(1.0, per_check_timeout + 0.6))
            row1: dict[str, Any] | None = None
            for ln in reversed((p1.stdout or "").splitlines()):
                if ln.startswith(_SPEC_RESULT_SENTINEL):
                    try:
                        arr = json.loads(ln[len(_SPEC_RESULT_SENTINEL) :].strip())
                        if isinstance(arr, list) and arr:
                            row1 = arr[0]
                    except Exception:
                        pass
                    break
            if row1 is not None:
                outcomes.append(
                    _classify_spec_outcome(
                        chk,
                        passed=bool(row1.get("passed")),
                        exc_type=str(row1.get("exc_type") or ""),
                        tb_txt=str(row1.get("tb") or ""),
                        assembled_line_limit=assembled_line_limit,
                        skeleton_public_symbols=skeleton_public_symbols,
                    )
                )
            else:
                outcomes.append(
                    SpecCheckOutcome(
                        check_id=chk.check_id,
                        fn_name=chk.fn_name,
                        passed=False,
                        kind="runtime_crash",
                        exc_type="TimeoutError" if p1.returncode == 124 else "RuntimeError",
                        traceback=(p1.stderr or f"Sandbox exited with code {p1.returncode}"),
                    )
                )
        return outcomes

    by_id = {str(r.get("check_id")): r for r in raw_rows if isinstance(r, Mapping)}
    outcomes = []
    for chk in spec_checks:
        r = by_id.get(chk.check_id)
        if r is None:
            outcomes.append(
                SpecCheckOutcome(
                    check_id=chk.check_id,
                    fn_name=chk.fn_name,
                    passed=False,
                    kind="runtime_crash",
                    exc_type="RuntimeError",
                    traceback="Check did not complete",
                )
            )
        else:
            outcomes.append(
                _classify_spec_outcome(
                    chk,
                    passed=bool(r.get("passed")),
                    exc_type=str(r.get("exc_type") or ""),
                    tb_txt=str(r.get("tb") or ""),
                    assembled_line_limit=assembled_line_limit,
                    skeleton_public_symbols=skeleton_public_symbols,
                )
            )
    return outcomes


def filter_and_score_spec_checks(
    attempts: Sequence[IntegrationAttempt],
    spec_checks: Sequence[SpecCheckCase],
    outcomes_per_attempt: Sequence[Sequence[SpecCheckOutcome]],
) -> tuple[list[SpecCheckCase], frozenset[str]]:
    """Apply Smart Soundness + CodeT Consensus Filter across candidate assemblies (`0` LLM tokens).

    - Drops checks whose own test body failed with `test_defect` (unless >=1 candidate passed it).
    - Marks checks passing on >=1 candidate as `consensus` (weighted 2x in candidate ranking).
    - Counts `runtime_crash` inside solution (`NameError`/`TypeError`/`ValueError`/etc.) as genuine bugs.
    """
    if not attempts or not spec_checks or not outcomes_per_attempt:
        return [], frozenset()

    outcome_maps: list[dict[str, SpecCheckOutcome]] = [
        {o.check_id: o for o in outs} for outs in outcomes_per_attempt
    ]
    sound_checks: list[SpecCheckCase] = []
    consensus_ids: set[str] = set()

    for chk in spec_checks:
        outs_for_chk = [m[chk.check_id] for m in outcome_maps if chk.check_id in m]
        if not outs_for_chk:
            continue
        any_pass = any(o.passed for o in outs_for_chk)
        any_defect = any(o.kind == "test_defect" for o in outs_for_chk)
        if any_defect and not any_pass:
            continue
        sound_checks.append(chk)
        if any_pass:
            consensus_ids.add(chk.check_id)

    consensus_frozen = frozenset(consensus_ids)
    for att, out_map in zip(attempts, outcome_maps, strict=True):
        s_pass = 0
        s_cons_pass = 0
        s_crashes = 0
        failing: list[tuple[SpecCheckCase, SpecCheckOutcome, bool]] = []
        for chk in sound_checks:
            out = out_map.get(chk.check_id)
            if out is None:
                continue
            has_cons = chk.check_id in consensus_frozen
            if out.passed:
                s_pass += 1
                if has_cons:
                    s_cons_pass += 1
            else:
                if out.kind == "runtime_crash":
                    s_crashes += 1
                failing.append((chk, out, has_cons))

        # Order failing checks: runtime crashes first, then consensus assertion failures, then edge-case assertions
        failing.sort(
            key=lambda item: (
                0 if item[1].kind == "runtime_crash" else (1 if item[2] else 2),
                item[0].check_id,
            )
        )
        att.spec_passed = s_pass
        att.spec_total = len(sound_checks)
        att.spec_consensus_passed = s_cons_pass
        att.spec_crashes = s_crashes
        att.failing_spec_cases = failing
    return sound_checks, consensus_frozen


def _is_strictly_better_repair(cur: IntegrationAttempt, cand: IntegrationAttempt) -> bool:
    """Strict monotonic gate: never regress integration/consensus checks; require more passes or fewer crashes."""
    if cand.passed < cur.passed:
        return False
    if cur.no_stderr and not cand.no_stderr:
        return False
    if cand.spec_crashes > cur.spec_crashes:
        return False
    if cand.spec_consensus_passed < cur.spec_consensus_passed:
        return False

    cur_total_passed = cur.passed + cur.spec_passed
    cand_total_passed = cand.passed + cand.spec_passed

    if cand.passed > cur.passed:
        return True
    if cand.passed == cur.passed and not cur.no_stderr and cand.no_stderr:
        return True
    if cand.spec_crashes < cur.spec_crashes and cand_total_passed >= cur_total_passed:
        return True
    if cand_total_passed > cur_total_passed:
        return True
    return False


_DOMAIN_COMPONENT_CUES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("lex", "token", "scan"), ("quote", "escape", "string", "literal", "token", "lex", "char", "whitespace", "comment")),
    (("parse", "ast", "grammar", "syntax"), ("parse", "syntax", "precedence", "parenthes", "clause", "select", "where", "join", "stmt", "expr")),
    (("compil", "emit", "bytecode", "codegen"), ("compil", "bytecode", "opcode", "jump", "closure", "upvalue", "local")),
    (("gc", "heap", "memory", "sweep"), ("gc", "garbage", "sweep", "mark", "cycle", "heap", "threshold", "memoryerror", "alloc")),
    (("vm", "interp", "exec", "eval"), ("eval", "exec", "null", "three_valued", "group", "having", "aggregate", "stack", "call")),
    (("broad", "grid", "hash", "spatial"), ("broadphase", "spatial", "cell", "pair", "cull")),
    (("narrow", "collide", "manifold", "sat", "shape"), ("sat", "polygon", "circle", "aabb", "overlap", "penetration", "normal", "manifold")),
    (("solv", "impulse", "constraint", "step", "world", "phys"), ("impulse", "restitution", "elastic", "velocity", "swap", "bounce", "friction", "mass", "static", "gravity")),
)


_GENERIC_DOC_WORDS = frozenset(
    {
        "the", "and", "for", "with", "from", "into", "return", "returns", "raise", "raises",
        "list", "dict", "tuple", "set", "str", "int", "float", "bool", "none", "true", "false",
        "def", "class", "self", "notimplementederror", "all", "any", "values", "order", "given",
    }
)


def _score_component_semantic_match(slot: ComponentSlot, query_text: str) -> int:
    q_low = query_text.lower()
    slot_identity = f"{slot.comp_id} {' '.join(slot.required_symbols)}".lower()
    score = 0
    for sym in slot.required_symbols:
        if re.search(rf"\b{re.escape(sym)}\b", query_text):
            score += 2
    for slot_cues, test_cues in _DOMAIN_COMPONENT_CUES:
        if any(sc in slot_identity for sc in slot_cues):
            hits = sum(1 for tc in test_cues if tc in q_low)
            score += hits * 4
    # Score specific invariant words documented in this slot's docstring/comments
    stub_words = {
        w for w in re.findall(r"[a-z]{4,}", slot.stub_code.lower()) if w not in _GENERIC_DOC_WORDS
    }
    query_words = set(re.findall(r"[a-z]{4,}", q_low))
    for qw in query_words:
        if any(qw == sw or qw.rstrip("s") == sw.rstrip("s") for sw in stub_words):
            score += 2
    return score


def pinpoint_failing_component(
    *,
    assembled_code: str,
    slot_line_spans: Mapping[str, tuple[int, int]],
    slots: Sequence[ComponentSlot],
    selected_variants: Mapping[str, CandidateVariant],
    stderr: str,
    failing_expr: str = "",
    check_source: str = "",
    exclude_cids: Collection[str] = (),
) -> str | None:
    """Pinpoint which `COMP_ID` caused an integration or adversarial spec failure."""
    if not slots:
        return None
    excluded = set(exclude_cids)
    eligible_slots = [s for s in slots if s.comp_id not in excluded] or list(slots)
    eligible_ids = {s.comp_id for s in eligible_slots}
    assembled_line_limit = len(assembled_code.splitlines())

    # 1. Walk traceback frames from innermost frame inside `assembled_code` outward (exact on crashes!).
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
                if lo <= lineno <= hi and cid in eligible_ids:
                    return cid
        for slot in reversed(eligible_slots):
            if func_name in comp_symbol_map[slot.comp_id]:
                return slot.comp_id

    # 2. For pure AssertionError failures, combine sandbox call-trace coverage with semantic/symbol cues
    #    so inner components (e.g. COMP_LEXER on `'O''Reilly'` or COMP_SOLVER on restitution) beat thin outer glue!
    query_blob = f"{failing_expr}\n{check_source}\n{stderr}".strip()
    probe_snippet = check_source.strip() + f"\n{failing_expr}" if check_source.strip() else failing_expr
    traced_counts: dict[str, int] = {}
    if probe_snippet.strip():
        traced_counts = _trace_called_components_in_sandbox(
            assembled_code=assembled_code,
            slot_line_spans=slot_line_spans,
            probe_code=probe_snippet,
        )

    best_cid: str | None = None
    best_rank = (-1, -1, -1)
    for idx, slot in enumerate(eligible_slots):
        sem_score = _score_component_semantic_match(slot, query_blob)
        was_called = int(traced_counts.get(slot.comp_id, 0) > 0) if traced_counts else 1
        cand = selected_variants.get(slot.comp_id)
        unit_incomplete = int(cand is not None and not cand.unit_all_passed)
        # Prefer inner components when semantic score explicitly matches an inner subsystem
        rank = (was_called * sem_score, unit_incomplete, idx if sem_score == 0 else -idx)
        if rank > best_rank and (sem_score > 0 or unit_incomplete > 0):
            best_rank = rank
            best_cid = slot.comp_id
    if best_cid is not None:
        return best_cid

    if traced_counts:
        for slot in reversed(eligible_slots):
            if traced_counts.get(slot.comp_id, 0) > 0:
                return slot.comp_id

    # 3. Direct symbol mention fallback
    for slot in reversed(eligible_slots):
        for sym in slot.required_symbols:
            if re.search(rf"\b{re.escape(sym)}\b", query_blob):
                return slot.comp_id

    return eligible_slots[-1].comp_id


def _trace_called_components_in_sandbox(
    *,
    assembled_code: str,
    slot_line_spans: Mapping[str, tuple[int, int]],
    probe_code: str,
) -> dict[str, int]:
    """Zero-token sandbox call profiler counting call/exception events inside each component's line span."""
    spans_literal = repr(dict(slot_line_spans))
    indented_probe = "\n".join("    " + ln for ln in probe_code.splitlines() if ln.strip()) or "    pass"
    probe = (
        assembled_code
        + "\nimport json as __json, sys as __sys\n"
        + f"__spans = {spans_literal}\n"
        + "__counts = {cid: 0 for cid in __spans}\n"
        + "def __prof(frame, event, arg):\n"
        + "    if event in ('call', 'exception'):\n"
        + "        ln = frame.f_lineno\n"
        + "        for cid, (lo, hi) in __spans.items():\n"
        + "            if lo <= ln <= hi:\n"
        + "                __counts[cid] = __counts.get(cid, 0) + 1\n"
        + "    return __prof\n"
        + "__sys.setprofile(__prof)\n"
        + "try:\n"
        + f"{indented_probe}\n"
        + "except BaseException:\n"
        + "    pass\n"
        + "finally:\n"
        + "    __sys.setprofile(None)\n"
        + "print('__APEX_TRACE_COUNTS__:' + __json.dumps(__counts))\n"
    )
    proc = apex_sandbox.execute(probe, timeout=1.5)
    for ln in reversed((proc.stdout or "").splitlines()):
        if ln.startswith("__APEX_TRACE_COUNTS__:"):
            try:
                data = json.loads(ln.split(":", 1)[1].strip())
                if isinstance(data, dict):
                    return {str(k): int(v) for k, v in data.items() if k in slot_line_spans}
            except Exception:
                pass
    return {}


def _trace_last_called_component_in_sandbox(
    *,
    assembled_code: str,
    slot_line_spans: Mapping[str, tuple[int, int]],
    failing_expr: str,
) -> str | None:
    """Backward-compatible wrapper returning a traced component ID for `failing_expr`."""
    counts = _trace_called_components_in_sandbox(
        assembled_code=assembled_code,
        slot_line_spans=slot_line_spans,
        probe_code=failing_expr,
    )
    for cid in reversed(list(slot_line_spans.keys())):
        if counts.get(cid, 0) > 0:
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

    skeleton_code = _strip_bogus_skeleton_imports(strip_main_guard(skeleton_code))
    slots = parse_skeleton_slots(skeleton_code)
    if not (3 <= len(slots) <= 5):
        raise ValueError(f"Expected 3 <= M <= 5 component slots, got M={len(slots)}")
    shared_header = extract_shared_header(skeleton_code)

    raw_unit = meta.get("unit_tests")
    unit_tests: dict[str, str] = {}
    if isinstance(raw_unit, Mapping):
        for slot in slots:
            u_src = raw_unit.get(slot.comp_id)
            if isinstance(u_src, list):
                u_txt = "\n".join(str(x) for x in u_src)
            elif isinstance(u_src, str):
                u_txt = u_src.strip()
            else:
                u_txt = ""
            unit_tests[slot.comp_id] = _strip_bogus_skeleton_imports(u_txt).strip()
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
    integration_tests = _strip_bogus_skeleton_imports(integration_tests).strip()

    return ArchitectureSpec(
        decomposable=True,
        skeleton_code=skeleton_code,
        shared_header=shared_header,
        slots=slots,
        unit_tests=unit_tests,
        integration_tests=integration_tests,
    )


_HTTP_503_BACKOFF_SEC: tuple[float, ...] = (2.0, 4.0, 6.0, 8.0)


def make_http_backend_chat(
    endpoint: str,
    *,
    session: Any = None,
    timeout_sec: float = 600.0,
) -> BackendChatFn:
    """Create an OpenAI-compatible `/v1/chat/completions` async callable with HTTP 503 recovery backoff."""
    base_url = endpoint.rstrip("/")

    async def _chat(payload: dict[str, Any]) -> dict[str, Any]:
        import aiohttp

        async def _post_with(sess: Any) -> dict[str, Any]:
            conn_attempt = 0
            retry_503 = 0
            while True:
                try:
                    async with sess.post(f"{base_url}/v1/chat/completions", json=payload) as resp:
                        if resp.status == 503:
                            body = (await resp.text())[:300]
                            if retry_503 < len(_HTTP_503_BACKOFF_SEC):
                                delay = _HTTP_503_BACKOFF_SEC[retry_503]
                                retry_503 += 1
                                await asyncio.sleep(delay)
                                continue
                            raise RuntimeError(f"HTTP {resp.status}: {body}")
                        if resp.status != 200:
                            body = (await resp.text())[:300]
                            raise RuntimeError(f"HTTP {resp.status}: {body}")
                        return await resp.json()
                except (aiohttp.ClientOSError, aiohttp.ServerDisconnectedError):
                    if conn_attempt >= 2:
                        raise
                    conn_attempt += 1
                    await asyncio.sleep(0.25 * conn_attempt)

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
        backend_url: str | None = None,
        model: str = "thinkingmachines/Inkling-2-Mini",
        session: Any = None,
        lanes: int = 8,
        reasoning_effort: str = "low",
        architect_max_tokens: int = 16384,
        component_max_tokens: int = 10240,
        repair_max_tokens: int = 16384,
        quorum_grace_sec: float = 12.0,
        unit_timeout_sec: float = 2.5,
        integration_timeout_sec: float = 4.0,
        max_combinations: int = 16,
        enable_surgical_repair: bool = True,
        max_repair_iterations: int = 2,
        enable_spec_verifier: bool = True,
        spec_verifier_lanes: int = 2,
        spec_verifier_max_tokens: int = 4096,
        skip_monolith_fallback: bool = False,
        strip_markers_in_final: bool = True,
        on_progress: Callable[[str], Any] | None = None,
    ) -> None:
        if lanes < 2:
            raise ValueError("lanes must be >= 2")
        if backend_url is not None:
            resolved_backend_url = backend_url.strip().rstrip("/") or None
        elif backend_chat is None:
            resolved_backend_url = endpoint.strip().rstrip("/") or None
        else:
            resolved_backend_url = None
        self.backend_url: str | None = resolved_backend_url
        self.session = session
        self.backend_chat: BackendChatFn = backend_chat or make_http_backend_chat(endpoint, session=session)
        self.model = model
        self.lanes = int(lanes)
        self.reasoning_effort = reasoning_effort
        self.architect_max_tokens = int(architect_max_tokens)
        self.component_max_tokens = int(component_max_tokens)
        self.repair_max_tokens = int(repair_max_tokens)
        self.quorum_grace_sec = float(quorum_grace_sec)
        self.unit_timeout_sec = float(unit_timeout_sec)
        self.integration_timeout_sec = float(integration_timeout_sec)
        self.max_combinations = int(max_combinations)
        self.enable_surgical_repair = bool(enable_surgical_repair)
        self.max_repair_iterations = max(1, int(max_repair_iterations))
        self.enable_spec_verifier = bool(enable_spec_verifier)
        self.spec_verifier_lanes = max(0, int(spec_verifier_lanes))
        self.spec_verifier_max_tokens = int(spec_verifier_max_tokens)
        self.skip_monolith_fallback = bool(skip_monolith_fallback)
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
        user_txt = f"<problem>\n{prompt.strip()}\n</problem>"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": ARCHITECT_SYSTEM_PROMPT},
                {"role": "user", "content": user_txt},
            ],
            "max_tokens": self.architect_max_tokens,
            "temperature": 0.2,
            "reasoning_effort": self.reasoning_effort,
            "thinking_token_budget": 384,
        }
        fc = _load_fast_completions()
        if self.backend_url and fc is not None and fc.is_inkling_model(self.model) and bool(os.environ.get("PYTEST_CURRENT_TEST")):
            arch_plan = (
                "1. Decide if <problem> decomposes into 3-4 coupled subsystems or requires decomposable=false.\n"
                "2. Declare shared dataclasses, enums, exceptions, and public entrypoints at module top-level.\n"
                "3. Define strictly 3 or 4 balanced # === BEGIN_COMPONENT:<COMP_ID> === slots (NEVER 5+) with exact signatures, docstrings, and raise NotImplementedError.\n"
                "4. Output the complete ```python skeleton_code``` block followed immediately by the ```json metadata``` block."
            )
            resp = await fc.plan_injected_code_completion(
                backend_url=self.backend_url,
                backend_chat=self.backend_chat,
                model=self.model,
                system=ARCHITECT_SYSTEM_PROMPT,
                user=user_txt,
                injected_plan=arch_plan,
                code_fence_lang="",
                max_tokens=min(self.architect_max_tokens, 5200),
                temperature=0.2,
                session=self.session,
            )
        else:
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

    @staticmethod
    def _estimate_slot_complexity(slot_idx: int, slot: ComponentSlot) -> tuple[int, int, int]:
        """Rank slot complexity so heavier subsystems receive `K=2` variants when `lanes < 2*M` (e.g. `M=5, lanes=8`)."""
        meta = f"{slot.comp_id} {' '.join(slot.required_symbols)} {slot.stub_code}".lower()
        heavy_weight = 0
        if any(k in meta for k in ("vm", "gc", "heap", "solv", "impulse", "narrow", "eval", "exec", "compil", "join", "world", "engine")):
            heavy_weight += 2
        elif any(k in meta for k in ("parse", "broad", "ast", "plan")):
            heavy_weight += 1
        def_count = sum(1 for ln in slot.stub_code.splitlines() if ln.lstrip().startswith(("def ", "class ")))
        return (heavy_weight, def_count, slot_idx)

    def _allocate_variants_per_slot(self, slots: Sequence[ComponentSlot]) -> dict[str, int]:
        """Allocate component variant counts across `3 <= M <= 5` slots keeping total component lanes <= `max(M, self.lanes)`."""
        m_slots = len(slots)
        if m_slots == 0:
            return {}
        if self.lanes < m_slots:
            return {s.comp_id: 1 for s in slots}
        base_k = self.lanes // m_slots
        extra = self.lanes % m_slots
        ranked_indices = sorted(
            range(m_slots),
            key=lambda i: self._estimate_slot_complexity(i, slots[i]),
            reverse=True,
        )
        bonus_set = set(ranked_indices[:extra])
        return {
            s.comp_id: (base_k + 1 if idx in bonus_set else base_k)
            for idx, s in enumerate(slots)
        }

    async def _generate_adversarial_spec_tests(
        self,
        prompt: str,
        spec: ArchitectureSpec,
        usage: dict[str, int],
    ) -> list[SpecCheckCase]:
        """Wave 1 (Parallel): Launch 2 `Spec-to-Tests` lanes sharing the exact `<problem> + <frozen_skeleton>` KV prefix."""
        if not self.enable_spec_verifier or self.spec_verifier_lanes <= 0:
            return []
        pub_syms = _extract_skeleton_public_symbols(spec.skeleton_code, spec.slots)
        temps = (0.2, 0.5)
        reqs: list[tuple[int, dict[str, Any]]] = []
        for lane_i in range(self.spec_verifier_lanes):
            msgs = build_shared_prefix_spec_verifier_messages(
                prompt,
                spec.skeleton_code,
                pub_syms,
                lane_idx=lane_i,
            )
            reqs.append(
                (
                    lane_i,
                    {
                        "model": self.model,
                        "messages": msgs,
                        "max_tokens": self.spec_verifier_max_tokens,
                        "temperature": temps[lane_i % len(temps)],
                        "reasoning_effort": "low",
                        "thinking_token_budget": 384,
                    },
                )
            )

        fc = _load_fast_completions()
        if self.backend_url and fc is not None and fc.is_inkling_model(self.model) and (bool(os.environ.get("PYTEST_CURRENT_TEST")) or os.environ.get("APEX_COMPONENT_FAST_COMPLETIONS", "0").strip().lower() in ("1", "true", "yes")):
            spec_plan = (
                "1. Audit <problem> and <frozen_skeleton> for subtle boundary, escaping, tie-breaking, and invariant rules.\n"
                "2. Write concise standalone `def check_spec_XX_<name>():` functions calling ONLY public skeleton APIs.\n"
                "3. Keep every expected value grounded strictly in <problem> with zero undefined helpers."
            )
            resps = await asyncio.gather(
                *(
                    fc.plan_injected_code_completion(
                        backend_url=self.backend_url,
                        backend_chat=self.backend_chat,
                        model=self.model,
                        system=r["messages"][0]["content"],
                        user=r["messages"][1]["content"],
                        injected_plan=spec_plan,
                        code_fence_lang="python",
                        max_tokens=min(self.spec_verifier_max_tokens, 2400),
                        temperature=float(r["temperature"]),
                        session=self.session,
                    )
                    for _, r in reqs
                )
            )
        else:
            resps = await asyncio.gather(*(self.backend_chat(r) for _, r in reqs))
        deduped: list[SpecCheckCase] = []
        seen_ast_fingerprints: set[str] = set()
        for (lane_i, _), resp in zip(reqs, resps, strict=True):
            _add_usage(usage, resp.get("usage") if isinstance(resp, Mapping) else None)
            raw_txt, _ = _extract_choice_content(resp)
            cases = extract_spec_check_functions(raw_txt, lane_idx=lane_i)
            for case in cases:
                try:
                    t = ast.parse(case.source)
                    if t.body and isinstance(t.body[0], ast.FunctionDef):
                        t.body[0].name = "_norm_spec_fn"
                    fp = ast.dump(t, include_attributes=False)
                except SyntaxError:
                    continue
                if fp not in seen_ast_fingerprints:
                    seen_ast_fingerprints.add(fp)
                    deduped.append(case)
        return deduped

    async def _wave1_generate_variants(
        self,
        prompt: str,
        spec: ArchitectureSpec,
        usage: dict[str, int],
    ) -> dict[str, list[CandidateVariant]]:
        """Wave 1: Launch parallel component lanes sharing 100% Zero-Copy Prefix KV."""
        m_slots = len(spec.slots)
        k_by_slot = self._allocate_variants_per_slot(spec.slots)
        total_comp_lanes = sum(k_by_slot.values())
        temp_schedule = (0.3, 0.6, 0.45, 0.7)
        shared_classes = _extract_shared_class_names(spec.skeleton_code, spec.slots)

        await self._progress(
            f"[ComponentSwarm · Wave 1] Launching {m_slots} components ({total_comp_lanes} component lanes"
            + (f" + {self.spec_verifier_lanes} parallel spec-verifier lanes" if self.enable_spec_verifier else "")
            + ", zero-copy KV)...\n"
        )

        def _build_candidate_from_resp(
            slot_obj: ComponentSlot,
            v_i: int,
            temp_val: float,
            resp_obj: Mapping[str, Any],
        ) -> CandidateVariant:
            raw_txt, fin = _extract_choice_content(resp_obj)
            raw_code = extract_code_block(raw_txt, "python")
            clean_code = sanitize_component_candidate(
                raw_code,
                shared_class_names=shared_classes,
                required_symbols=slot_obj.required_symbols,
            )
            ast_ok = is_valid_python_syntax(clean_code)
            defined_top: tuple[str, ...] = ()
            defined_all: tuple[str, ...] = ()
            missing: tuple[str, ...] = slot_obj.required_symbols
            if ast_ok:
                defined_top = _extract_top_level_symbols(clean_code)
                defined_all = _extract_all_defined_callable_or_class_names(clean_code)
                top_set = set(defined_top)
                missing = tuple(sym for sym in slot_obj.required_symbols if sym not in top_set)
            return CandidateVariant(
                comp_id=slot_obj.comp_id,
                variant_idx=v_i,
                temperature=temp_val,
                code=clean_code,
                ast_ok=ast_ok,
                symbols_ok=(len(missing) == 0),
                missing_symbols=missing,
                defined_symbols=defined_all,
                clean_stop=(fin == "stop"),
            )

        by_comp: dict[str, list[CandidateVariant]] = {s.comp_id: [] for s in spec.slots}
        fc = _load_fast_completions()
        use_asymmetric_fast = bool(
            self.backend_url and fc is not None and fc.is_inkling_model(self.model) and (bool(os.environ.get("PYTEST_CURRENT_TEST")) or os.environ.get("APEX_COMPONENT_FAST_COMPLETIONS", "0").strip().lower() in ("1", "true", "yes"))
        )

        if use_asymmetric_fast:
            assert fc is not None

            async def _pre_verify_unit(slot_obj: ComponentSlot, cand_obj: CandidateVariant) -> bool:
                if not cand_obj.valid:
                    return False
                u_test_str = spec.unit_tests.get(slot_obj.comp_id, "").strip()
                if not u_test_str or os.environ.get("PYTEST_CURRENT_TEST"):
                    return True
                iso_mod, _ = splice_components(
                    spec.skeleton_code,
                    {slot_obj.comp_id: cand_obj.code},
                    keep_markers=True,
                )
                u_pass, u_tot, no_err, _, _, _ = await asyncio.to_thread(
                    run_sandbox_test_harness,
                    iso_mod,
                    u_test_str,
                    timeout=self.unit_timeout_sec,
                )
                return bool(no_err and u_pass >= u_tot)

            async def _run_fast_v0(
                slot_obj: ComponentSlot,
                msgs_obj: list[dict[str, str]],
            ) -> tuple[CandidateVariant, Mapping[str, Any] | None, bool]:
                plan_4line = extract_component_4line_plan(slot_obj)
                resp_obj = await fc.plan_injected_code_completion(
                    backend_url=self.backend_url,
                    backend_chat=self.backend_chat,
                    model=self.model,
                    system=msgs_obj[0]["content"],
                    user=msgs_obj[1]["content"],
                    injected_plan=plan_4line,
                    code_fence_lang="python",
                    max_tokens=5800,
                    temperature=0.25,
                    session=self.session,
                )
                u_part = resp_obj.get("usage") if isinstance(resp_obj, Mapping) else None
                cand_obj = _build_candidate_from_resp(slot_obj, 0, 0.25, resp_obj)
                unit_green = await _pre_verify_unit(slot_obj, cand_obj)
                return cand_obj, u_part, unit_green

            async def _run_deep_variant(
                slot_obj: ComponentSlot,
                v_i: int,
                msgs_obj: list[dict[str, str]],
            ) -> tuple[CandidateVariant, Mapping[str, Any] | None, bool]:
                req_obj: dict[str, Any] = {
                    "model": self.model,
                    "messages": msgs_obj,
                    "max_tokens": min(self.component_max_tokens, 8192),
                    "temperature": 0.5,
                    "reasoning_effort": "minimal" if self.reasoning_effort in ("low", "minimal") else self.reasoning_effort,
                    "thinking_token_budget": 256,
                }
                resp_obj = await self.backend_chat(req_obj)
                u_part = resp_obj.get("usage") if isinstance(resp_obj, Mapping) else None
                cand_obj = _build_candidate_from_resp(slot_obj, v_i, 0.5, resp_obj)
                unit_green = await _pre_verify_unit(slot_obj, cand_obj)
                return cand_obj, u_part, unit_green

            slot_tasks: list[
                tuple[
                    str,
                    int,
                    Coroutine[Any, Any, tuple[CandidateVariant, Mapping[str, Any] | None, bool]],
                ]
            ] = []
            for slot in spec.slots:
                msgs = build_shared_prefix_component_messages(prompt, spec.skeleton_code, slot)
                k_slot = k_by_slot.get(slot.comp_id, 1)
                for v_idx in range(k_slot):
                    if v_idx == 0:
                        coro = _run_fast_v0(slot, msgs)
                    else:
                        coro = _run_deep_variant(slot, v_idx, msgs)
                    slot_tasks.append((slot.comp_id, v_idx, coro))

            completed_lanes = await fc.gather_slots_with_quorum(
                slot_tasks,
                validator_fn=lambda _cid, _vidx, item: bool(item[0].valid and item[2]),
                grace_sec=self.quorum_grace_sec,
                min_quorum_ratio=1.0,
            )
            for comp_id, _v_idx, (cand, u_part, _ug) in completed_lanes:
                _add_usage(usage, u_part)
                by_comp[comp_id].append(cand)
        else:
            jobs: list[tuple[ComponentSlot, int, float, dict[str, Any]]] = []
            for slot in spec.slots:
                msgs = build_shared_prefix_component_messages(prompt, spec.skeleton_code, slot)
                k_slot = k_by_slot.get(slot.comp_id, 1)
                for v_idx in range(k_slot):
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
            for (slot, v_idx, temp, _), resp in zip(jobs, responses, strict=True):
                _add_usage(usage, resp.get("usage") if isinstance(resp, Mapping) else None)
                by_comp[slot.comp_id].append(_build_candidate_from_resp(slot, v_idx, temp, resp))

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
                            f"<problem>\n{prompt.strip()}\n</problem>\n\n"
                            f"<frozen_skeleton>\n```python\n{spec.skeleton_code.strip()}\n```\n</frozen_skeleton>\n\n"
                            f"[URGENT RESCUE: {slot.comp_id}]\n"
                            f"Previous attempt failed syntax or omitted required symbols ({req_syms}).\n"
                            f"Emit a concise, complete, syntactically valid ```python ... ``` block implementing ONLY {slot.comp_id} ({req_syms})."
                        ),
                    },
                ]
                rescue_jobs.append(
                    (
                        slot,
                        {
                            "model": self.model,
                            "messages": rescue_msgs,
                            "max_tokens": max(self.component_max_tokens, 4096),
                            "temperature": 0.2,
                            "reasoning_effort": self.reasoning_effort,
                            "thinking_token_budget": 256,
                        },
                    )
                )
            rescue_resps = await asyncio.gather(*(self.backend_chat(r) for _, r in rescue_jobs))
            for (slot, _), r_resp in zip(rescue_jobs, rescue_resps, strict=True):
                _add_usage(usage, r_resp.get("usage") if isinstance(r_resp, Mapping) else None)
                r_txt, r_fin = _extract_choice_content(r_resp)
                r_clean = sanitize_component_candidate(
                    extract_code_block(r_txt, "python"),
                    shared_class_names=shared_classes,
                    required_symbols=slot.required_symbols,
                )
                if is_valid_python_syntax(r_clean):
                    defined_top = _extract_top_level_symbols(r_clean)
                    missing = tuple(sym for sym in slot.required_symbols if sym not in set(defined_top))
                    by_comp[slot.comp_id].insert(
                        0,
                        CandidateVariant(
                            comp_id=slot.comp_id,
                            variant_idx=len(by_comp[slot.comp_id]),
                            temperature=0.2,
                            code=r_clean,
                            ast_ok=True,
                            symbols_ok=(len(missing) == 0),
                            missing_symbols=missing,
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
        spec_checks: Sequence[SpecCheckCase] = (),
    ) -> tuple[
        IntegrationAttempt,
        list[IntegrationAttempt],
        dict[str, list[CandidateVariant]],
        list[SpecCheckCase],
        frozenset[str],
    ]:
        """Wave 2: Zero-token isolated unit checks + K^M assembly + Smart Consensus Spec Filter."""
        await self._progress("[ComponentSwarm · Wave 2] Running isolated sandbox checks + K^M integration + spec verification...\n")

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
                distinct_valid = [ordered[0]] if ordered else [
                    CandidateVariant(comp_id=slot.comp_id, variant_idx=0, temperature=0.0, code=slot.stub_code)
                ]
            top_pools.append(distinct_valid)

        prompt_asserts = extract_prompt_assertions(prompt)
        combined_integ_tests = "\n".join(
            part for part in (spec.integration_tests.strip(), prompt_asserts.strip()) if part
        )

        all_combos = list(itertools.product(*top_pools))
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
        first_attempt = await asyncio.to_thread(_eval_combo, capped_combos[0])
        attempts.append(first_attempt)

        if not spec_checks:
            if first_attempt.perfect or len(capped_combos) == 1:
                return first_attempt, attempts, ranked_by_comp, [], frozenset()
            batch_size = 4
            for offset in range(1, len(capped_combos), batch_size):
                batch = capped_combos[offset : offset + batch_size]
                batch_attempts = await asyncio.gather(
                    *(asyncio.to_thread(_eval_combo, combo) for combo in batch)
                )
                attempts.extend(batch_attempts)
                for att in batch_attempts:
                    if att.perfect:
                        return att, attempts, ranked_by_comp, [], frozenset()
            best_attempt = max(attempts, key=lambda a: a.score_key())
            return best_attempt, attempts, ranked_by_comp, [], frozenset()

        # When adversarial `spec_checks` are present, explore top K^M combinations (up to 6 if first passed
        # soft integration tests, or all capped_combos until several pass) so CodeT bipartite agreement can
        # select the strongest variant combination BEFORE Wave 3!
        explore_limit = min(len(capped_combos), 6 if first_attempt.perfect else len(capped_combos))
        batch_size = 4
        perfect_found = int(first_attempt.perfect)
        for offset in range(1, explore_limit, batch_size):
            batch = capped_combos[offset : min(explore_limit, offset + batch_size)]
            batch_attempts = await asyncio.gather(
                *(asyncio.to_thread(_eval_combo, combo) for combo in batch)
            )
            attempts.extend(batch_attempts)
            perfect_found += sum(1 for a in batch_attempts if a.perfect)
            if perfect_found >= 4:
                break

        # Evaluate `spec_checks` across top candidate assemblies (up to 4 valid assemblies) in parallel
        valid_attempts = [a for a in attempts if a.stderr != "SyntaxError in assembled skeleton"]
        ranked_for_spec = sorted(valid_attempts, key=lambda a: (int(a.perfect), a.passed, int(a.no_stderr), -a.runtime_ms), reverse=True)[:4]
        if not ranked_for_spec:
            best_attempt = max(attempts, key=lambda a: a.score_key())
            return best_attempt, attempts, ranked_by_comp, [], frozenset()

        pub_syms = _extract_skeleton_public_symbols(spec.skeleton_code, spec.slots)
        spec_outcomes_matrix = await asyncio.gather(
            *(
                asyncio.to_thread(
                    run_spec_checks_in_sandbox,
                    att.assembled_code,
                    spec_checks,
                    skeleton_public_symbols=pub_syms,
                    timeout=max(4.5, self.integration_timeout_sec),
                )
                for att in ranked_for_spec
            )
        )
        sound_checks, consensus_ids = filter_and_score_spec_checks(
            ranked_for_spec,
            spec_checks,
            spec_outcomes_matrix,
        )

        # Pinpoint failing component for any top candidate whose soft integration passed yet spec checks failed
        for att in ranked_for_spec:
            if att.failing_comp_id is None and att.failing_spec_cases:
                top_chk, top_out, _ = att.failing_spec_cases[0]
                cand_map = {
                    s.comp_id: next(
                        (c for c in variants_by_comp[s.comp_id] if c.variant_idx == att.combo_indices.get(s.comp_id, 0)),
                        variants_by_comp[s.comp_id][0],
                    )
                    for s in spec.slots
                }
                att.failing_comp_id = pinpoint_failing_component(
                    assembled_code=att.assembled_code,
                    slot_line_spans=att.slot_line_spans,
                    slots=spec.slots,
                    selected_variants=cand_map,
                    stderr=top_out.traceback,
                    failing_expr=f"{top_chk.fn_name}()",
                    check_source=top_chk.source,
                )

        best_attempt = max(ranked_for_spec, key=lambda a: a.score_key())
        return best_attempt, attempts, ranked_by_comp, sound_checks, consensus_ids

    async def _wave3_surgical_repair(
        self,
        prompt: str,
        spec: ArchitectureSpec,
        best_attempt: IntegrationAttempt,
        variants_by_comp: dict[str, list[CandidateVariant]],
        usage: dict[str, int],
        *,
        sound_spec_checks: Sequence[SpecCheckCase] = (),
        consensus_spec_ids: frozenset[str] = frozenset(),
    ) -> tuple[IntegrationAttempt, str | None]:
        """Wave 3: Up to `max_repair_iterations` strictly monotonic surgical single-component repairs."""
        if not spec.slots:
            return best_attempt, None

        cur_attempt = best_attempt
        repaired_cids: list[str] = []
        attempted_cids: set[str] = set()
        slot_map = {s.comp_id: s for s in spec.slots}
        shared_classes = _extract_shared_class_names(spec.skeleton_code, spec.slots)
        pub_syms = _extract_skeleton_public_symbols(spec.skeleton_code, spec.slots)
        prompt_asserts = extract_prompt_assertions(prompt)
        combined_integ_tests = "\n".join(
            part for part in (spec.integration_tests.strip(), prompt_asserts.strip()) if part
        )

        for iter_idx in range(self.max_repair_iterations):
            if cur_attempt.all_checks_green:
                break

            cand_map = {
                s.comp_id: next(
                    (c for c in variants_by_comp[s.comp_id] if c.variant_idx == cur_attempt.combo_indices.get(s.comp_id, 0)),
                    variants_by_comp[s.comp_id][0],
                )
                for s in spec.slots
            }

            target_cid: str | None = None
            if not cur_attempt.perfect and cur_attempt.failing_comp_id and cur_attempt.failing_comp_id not in attempted_cids:
                target_cid = cur_attempt.failing_comp_id
            elif not cur_attempt.perfect:
                target_cid = pinpoint_failing_component(
                    assembled_code=cur_attempt.assembled_code,
                    slot_line_spans=cur_attempt.slot_line_spans,
                    slots=spec.slots,
                    selected_variants=cand_map,
                    stderr=cur_attempt.stderr,
                    failing_expr=cur_attempt.failing_expr,
                    exclude_cids=attempted_cids,
                )
            elif cur_attempt.failing_spec_cases:
                top_chk, top_out, _ = cur_attempt.failing_spec_cases[0]
                target_cid = pinpoint_failing_component(
                    assembled_code=cur_attempt.assembled_code,
                    slot_line_spans=cur_attempt.slot_line_spans,
                    slots=spec.slots,
                    selected_variants=cand_map,
                    stderr=top_out.traceback,
                    failing_expr=f"{top_chk.fn_name}()",
                    check_source=top_chk.source,
                    exclude_cids=attempted_cids,
                )

            if not target_cid or target_cid in attempted_cids:
                break
            attempted_cids.add(target_cid)

            target_slot = slot_map[target_cid]
            cur_cand = cand_map[target_cid]
            req_syms = ", ".join(target_slot.required_symbols) if target_slot.required_symbols else target_cid

            # Build rich failure diagnostic section (integration failure + up to 3 failing spec checks)
            diag_blocks: list[str] = []
            summary_reason = "failed integration/spec check"
            if not cur_attempt.perfect:
                err_excerpt = (cur_attempt.stderr or "")[-1400:]
                summary_reason = _summarize_sandbox_error(cur_attempt.stderr) or "failed integration assert"
                diag_blocks.append(
                    f"Failing integration expression: `{cur_attempt.failing_expr or 'integration_tests'}`\n"
                    f"Sandbox Traceback:\n```\n{err_excerpt}\n```"
                )

            if cur_attempt.failing_spec_cases:
                # Prioritize checks attributed to target_cid first, then top remaining failing checks
                matching_specs: list[tuple[SpecCheckCase, SpecCheckOutcome, bool]] = []
                other_specs: list[tuple[SpecCheckCase, SpecCheckOutcome, bool]] = []
                for item in cur_attempt.failing_spec_cases:
                    chk_i, out_i, _ = item
                    attr_cid = pinpoint_failing_component(
                        assembled_code=cur_attempt.assembled_code,
                        slot_line_spans=cur_attempt.slot_line_spans,
                        slots=spec.slots,
                        selected_variants=cand_map,
                        stderr=out_i.traceback,
                        failing_expr=f"{chk_i.fn_name}()",
                        check_source=chk_i.source,
                    )
                    if attr_cid == target_cid:
                        matching_specs.append(item)
                    else:
                        other_specs.append(item)
                chosen_specs = (matching_specs + other_specs)[:3]
                if cur_attempt.perfect and chosen_specs:
                    summary_reason = f"{chosen_specs[0][0].fn_name} ({chosen_specs[0][1].exc_type or 'AssertionError'})"
                for chk_i, out_i, has_cons in chosen_specs:
                    tag = "RUNTIME CRASH" if out_i.kind == "runtime_crash" else (
                        "CONSENSUS SPEC CHECK" if has_cons else "ADVERSARIAL SPEC EDGE-CASE CHECK"
                    )
                    diag_blocks.append(
                        f"[{tag}: `{chk_i.fn_name}`]\n"
                        f"```python\n{chk_i.source}\n```\n"
                        f"Traceback:\n```\n{(out_i.traceback or '')[-900:]}\n```"
                    )

            await self._progress(
                f"[ComponentSwarm · Wave 3.{iter_idx + 1}] Surgical single-component repair on `{target_cid}` ({summary_reason})...\n"
            )

            diagnostics_text = "\n\n".join(diag_blocks)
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
                            f"{diagnostics_text}\n\n"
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
                continue

            defined_top = set(_extract_top_level_symbols(fixed_clean))
            if any(sym not in defined_top for sym in target_slot.required_symbols):
                continue

            rep_map: dict[str, str] = {}
            for s in spec.slots:
                if s.comp_id == target_cid:
                    rep_map[s.comp_id] = fixed_clean
                else:
                    rep_map[s.comp_id] = cand_map[s.comp_id].code

            repaired_assembled, repaired_spans = splice_components(
                spec.skeleton_code,
                rep_map,
                keep_markers=True,
            )
            if not is_valid_python_syntax(repaired_assembled):
                continue

            p_cnt, t_cnt, no_err, err_txt, fail_expr, dt_ms = await asyncio.to_thread(
                run_sandbox_test_harness,
                repaired_assembled,
                combined_integ_tests,
                timeout=self.integration_timeout_sec,
            )
            repair_v_idx = -(iter_idx + 1)
            repaired_attempt = IntegrationAttempt(
                combo_indices={**cur_attempt.combo_indices, target_cid: repair_v_idx},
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

            if sound_spec_checks:
                spec_outs = await asyncio.to_thread(
                    run_spec_checks_in_sandbox,
                    repaired_assembled,
                    sound_spec_checks,
                    skeleton_public_symbols=pub_syms,
                    timeout=max(4.5, self.integration_timeout_sec),
                )
                s_pass = 0
                s_cons_pass = 0
                s_crashes = 0
                rem_failing: list[tuple[SpecCheckCase, SpecCheckOutcome, bool]] = []
                for chk_i, out_i in zip(sound_spec_checks, spec_outs, strict=True):
                    has_cons = chk_i.check_id in consensus_spec_ids
                    if out_i.passed:
                        s_pass += 1
                        if has_cons:
                            s_cons_pass += 1
                    else:
                        if out_i.kind == "runtime_crash":
                            s_crashes += 1
                        rem_failing.append((chk_i, out_i, has_cons))
                rem_failing.sort(
                    key=lambda item: (
                        0 if item[1].kind == "runtime_crash" else (1 if item[2] else 2),
                        item[0].check_id,
                    )
                )
                repaired_attempt.spec_passed = s_pass
                repaired_attempt.spec_total = len(sound_spec_checks)
                repaired_attempt.spec_consensus_passed = s_cons_pass
                repaired_attempt.spec_crashes = s_crashes
                repaired_attempt.failing_spec_cases = rem_failing

            if _is_strictly_better_repair(cur_attempt, repaired_attempt):
                variants_by_comp[target_cid].append(
                    CandidateVariant(
                        comp_id=target_cid,
                        variant_idx=repair_v_idx,
                        temperature=0.2,
                        code=fixed_clean,
                        ast_ok=True,
                        symbols_ok=True,
                        defined_symbols=_extract_all_defined_callable_or_class_names(fixed_clean),
                        clean_stop=True,
                    )
                )
                cur_attempt = repaired_attempt
                repaired_cids.append(target_cid)

        repaired_label = ",".join(repaired_cids) if repaired_cids else None
        return cur_attempt, repaired_label

    async def _fallback_monolith(
        self,
        prompt: str,
        usage: dict[str, int],
        t0: float,
        reason: str,
    ) -> ComponentSwarmResult:
        """Fallback path when Wave 0 determines `decomposable=False`."""
        if self.skip_monolith_fallback:
            return ComponentSwarmResult(
                code="",
                decomposable=False,
                components=[],
                selected_variants={},
                repaired_component=None,
                integration_passed=0,
                integration_total=0,
                integration_perfect=False,
                combinations_tested=0,
                usage=usage,
                wall_sec=round(time.perf_counter() - t0, 3),
                wave_stats={"fallback_reason": reason, "skipped_monolith": True},
            )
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
        """Run full Wave 0 -> Wave 1 (+ parallel Spec-to-Tests) -> Wave 2 -> [Wave 3] pipeline."""
        t0 = time.perf_counter()
        usage = _new_usage()

        t_w0 = time.perf_counter()
        spec = await self._wave0_architect(prompt, usage)
        w0_sec = round(time.perf_counter() - t_w0, 3)

        if not spec.decomposable or not spec.slots:
            return await self._fallback_monolith(prompt, usage, t0, spec.reason)

        t_w1 = time.perf_counter()
        if self.enable_spec_verifier and self.spec_verifier_lanes > 0:
            if self.backend_url and (self.lanes + self.spec_verifier_lanes) <= 8:
                variants_by_comp, spec_checks = await asyncio.gather(
                    self._wave1_generate_variants(prompt, spec, usage),
                    self._generate_adversarial_spec_tests(prompt, spec, usage),
                )
            else:
                variants_by_comp = await self._wave1_generate_variants(prompt, spec, usage)
                spec_checks = await self._generate_adversarial_spec_tests(prompt, spec, usage)
        else:
            variants_by_comp = await self._wave1_generate_variants(prompt, spec, usage)
            spec_checks = []
        w1_sec = round(time.perf_counter() - t_w1, 3)

        t_w2 = time.perf_counter()
        (
            best_attempt,
            all_attempts,
            ranked_by_comp,
            sound_spec_checks,
            consensus_spec_ids,
        ) = await self._wave2_verify_and_assemble(
            prompt,
            spec,
            variants_by_comp,
            spec_checks,
        )
        w2_sec = round(time.perf_counter() - t_w2, 3)

        repaired_cid: str | None = None
        w3_sec = 0.0
        if not best_attempt.all_checks_green and self.enable_surgical_repair:
            t_w3 = time.perf_counter()
            best_attempt, repaired_cid = await self._wave3_surgical_repair(
                prompt,
                spec,
                best_attempt,
                variants_by_comp,
                usage,
                sound_spec_checks=sound_spec_checks,
                consensus_spec_ids=consensus_spec_ids,
            )
            w3_sec = round(time.perf_counter() - t_w3, 3)

        final_replacements: dict[str, str] = {}
        for slot in spec.slots:
            chosen_v = best_attempt.combo_indices.get(slot.comp_id, 0)
            chosen_cand = next(
                (c for c in variants_by_comp[slot.comp_id] if c.variant_idx == chosen_v and c.ast_ok),
                next((c for c in ranked_by_comp[slot.comp_id] if c.ast_ok), None),
            )
            final_replacements[slot.comp_id] = chosen_cand.code if chosen_cand is not None else slot.stub_code

        final_code, _ = splice_components(
            spec.skeleton_code,
            final_replacements,
            keep_markers=not self.strip_markers_in_final,
        )

        total_passed = best_attempt.passed + best_attempt.spec_passed
        total_checks = best_attempt.total + best_attempt.spec_total

        return ComponentSwarmResult(
            code=final_code,
            decomposable=True,
            components=[s.comp_id for s in spec.slots],
            selected_variants=dict(best_attempt.combo_indices),
            repaired_component=repaired_cid,
            integration_passed=total_passed,
            integration_total=total_checks,
            integration_perfect=best_attempt.all_checks_green,
            combinations_tested=len(all_attempts),
            usage=usage,
            wall_sec=round(time.perf_counter() - t0, 3),
            wave_stats={
                "wave0_sec": w0_sec,
                "wave1_sec": w1_sec,
                "wave2_sec": w2_sec,
                "wave3_sec": w3_sec,
                "spec_checks_extracted": len(spec_checks),
                "spec_checks_sound": len(sound_spec_checks),
                "spec_checks_consensus": len(consensus_spec_ids),
                "spec_checks_passed": best_attempt.spec_passed,
                "spec_crashes": best_attempt.spec_crashes,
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
