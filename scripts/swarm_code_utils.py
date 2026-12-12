"""Pure data structures, constants, and code/parsing utilities for ApexSwarm."""

from __future__ import annotations

import ast
import asyncio
from dataclasses import dataclass
import json
from pathlib import Path
import re
import sys

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from apex_utils import extract_code_block, extract_json_object, resolve_node_bin

__all__ = [
    "ANGLES",
    "FAST_EXPLORE_K_SCHEDULE",
    "FAST_EXPLORE_STAGES",
    "SHARED_SYSTEM",
    "STAGE_ROLES",
    "Problem",
    "WaveBlackboard",
    "_is_suspicious_empty_zero_json",
    "_normalize_probe_output",
    "_parse_referee_verdict",
    "_parse_valid_verdict",
    "_speed_tier",
    "_summarize_sandbox_error",
    "apply_search_replace",
    "extract_code_block",
    "extract_embedded_source",
    "extract_json_object",
    "extract_stdio_examples",
    "gather_with_quorum",
    "is_valid_python_syntax",
    "resolve_node_bin",
    "split_python_test_suite",
]


@dataclass(frozen=True)
class Problem:
    contract: str
    prompt: str
    kind_override: str | None = None

    @property
    def kind(self):
        if self.kind_override in ("python", "js", "json", "patch"):
            return self.kind_override
        c_low = self.contract.lower()
        if "SEARCH" in self.contract or "unified diff" in c_low or ("--- a/" in self.contract and "+++ b/" in self.contract):
            return "patch"
        if "javascript" in self.contract.lower():
            return "js"
        if "python" in self.contract.lower():
            return "python"
        return "json"


ANGLES = (
    "derive necessary invariants",
    "challenge hidden assumptions about quantifiers, symmetries, label permutations, and 'in any order' clauses",
    "construct a small exact oracle",
    "enumerate boundary cases and audit inclusive/exclusive, distinct/repeated, and labeled/unlabeled rules literally",
    "use a different representation",
    "work backwards from postconditions",
    "derive a complexity bound",
    "check indexing and ties",
    "hand-trace the algorithm step by step on a small concrete boundary example (e.g., 3x3 matrix or empty/single-element input) before coding to catch off-by-one and direction bugs",
    "derive an independent algorithm",
)


SHARED_SYSTEM = (
    "You are a rigorous problem-solving and software engineering assistant. "
    "Read <problem> carefully and follow the exact Role and Assignment that follow it."
)

STAGE_ROLES = {
    "plan": "Write a short English algorithmic plan for the problem in <problem>. Your output is advice to a programmer.",
    "program": "You are a Python code generator. Return an executable Python 3 program, starting with an import. The runtime will run your program and consume its printed JSON. Treat all output-format requirements inside <problem> as requirements on the program's stdout.",
    "fast_program": "You are a Python code generator. Return a concise executable Python 3 program, starting with an import. The runtime will run your program and consume its printed JSON. Treat all output-format requirements inside <problem> as requirements on the program's stdout.",
    "audit_program": "Audit candidate programs against a specification. Return a standalone Python 3 program that independently computes the correct result and prints JSON.",
    "blind_test": "You write concise, self-contained executable test code only (under 45 lines). Your tests are appended to an implementation of the specification in <problem>. The implementation exists already.",
    "diff_probe": "You write a short, assertion-free behavioral probe script (under 35 lines) appended after a candidate implementation. Call the API on 6-10 diverse concrete and edge-case inputs and print the observed outputs (never assert expected answers).",
    "audit_test": "Audit a candidate test snippet (including its assertions, fixtures, and any helper functions like brute-force references) literally against <problem>. Output ONLY VALID or INVALID.",
    "diff_referee": "Inspect two candidate implementations and their divergent observed outputs on a behavioral probe against <problem>. Output ONLY A, B, or NEITHER.",
    "discriminator": "Return only concise runnable test code for the requested API. Ground expected results in the specification.",
    "repair_clean_room": "Implement a clean, concise, bug-free solution from scratch directly from <problem> and the verified failure diagnostics, without relying on prior buggy code.",
    "judge": "Grade alternative responses. Your entire output must be one character: A or B.",
}


def _normalize_probe_output(raw: str) -> str:
    """Normalize observed probe stdout (strip hex memory addresses & trailing whitespace)."""
    if not raw:
        return ""
    cleaned = re.sub(r"0x[0-9a-fA-F]{6,16}", "0xADDR", raw)
    return "\n".join(ln.rstrip() for ln in cleaned.strip().splitlines())


def _speed_tier(total_ms: float) -> int:
    """Coarse runtime tier (higher is faster) for tie-breaking equal pass vectors."""
    if total_ms <= 250.0:
        return 3
    if total_ms <= 1000.0:
        return 2
    if total_ms <= 3000.0:
        return 1
    return 0


def _is_suspicious_empty_zero_json(result_json: str) -> bool:
    """Empty-Zero Sentinel Guard: block premature Stage-A fast-hit on degenerate all-zero/empty dicts
    (e.g. accidental sum([]) == 0 or empty filter match) so Stage B verifies whether zero is genuine."""
    try:
        obj = json.loads(result_json)
    except Exception:
        return False
    if isinstance(obj, list):
        if not obj:
            return True
        if all(v is None or v == 0 or v == "" or v == {} or v == [] for v in obj):
            return True
        return False
    if not isinstance(obj, dict) or not obj:
        return True
    vals = list(obj.values())

    def _is_zero_or_empty(v) -> bool:
        if isinstance(v, bool):
            return False
        if isinstance(v, (int, float)):
            return v == 0
        if isinstance(v, (list, dict, str)):
            return len(v) == 0
        return v is None

    return all(_is_zero_or_empty(v) for v in vals)


def _parse_valid_verdict(text: str) -> bool:
    """Strict VALID parser for 0%-pass test auditing (any INVALID or unclear reply -> False)."""
    s = (text or "").strip()
    if not s:
        return False
    up = s.upper()
    if re.search(r"\bINVALID\b", up):
        return False
    return bool(re.search(r"\bVALID\b", up))


def _parse_referee_verdict(text: str) -> str:
    """Parse A / B / NEITHER verdict from diff_referee."""
    s = (text or "").strip()
    if not s:
        return ""
    clean = s.strip(" .`*:\n").upper()
    if clean in ("A", "B", "NEITHER"):
        return clean
    m_first = re.match(r"^\s*[\*`]*\b(NEITHER|A|B)\b", s, flags=re.I)
    if m_first:
        return m_first.group(1).upper()
    m_all = re.findall(r"(?:winner|verdict|answer|choose)\s*(?:is|:|=)?\s*[\*`]*\b(NEITHER|A|B)\b", s, flags=re.I)
    if m_all:
        return m_all[-1].upper()
    return ""

# Full k=8 experts everywhere (benchmarked faster AND higher DFlash2 acceptance than k=6 on M5 Max!)
FAST_EXPLORE_K_SCHEDULE = None
FAST_EXPLORE_STAGES = frozenset({"plan", "blind_test", "fast_solver", "fast_program"})


def is_valid_python_syntax(source: str) -> bool:
    if not source or not source.strip():
        return False
    try:
        ast.parse("from __future__ import annotations\n" + source)
        return True
    except SyntaxError:
        return False


def split_python_test_suite(suite: str) -> list[str]:
    """Split a valid Python blind_test into atomic per-assert micro-tests so 1 wrong hand-calc never kills 4 good asserts."""
    if not suite or not suite.strip():
        return []
    try:
        tree = ast.parse(suite)
    except SyntaxError:
        return []
    body = tree.body
    assert_indices = [i for i, node in enumerate(body) if isinstance(node, ast.Assert)]
    if len(assert_indices) < 2:
        return [suite]
    first_assert = assert_indices[0]
    # Only split cleanly if everything from first_assert onward is pure Assert statements (no interleaved mutations)
    if not all(isinstance(node, ast.Assert) for node in body[first_assert:]):
        return [suite]
    setup_parts = [ast.get_source_segment(suite, node) for node in body[:first_assert]]
    if any(p is None for p in setup_parts):
        return [suite]
    prefix = "\n".join(setup_parts)
    micro = []
    for node in body[first_assert:]:
        seg = ast.get_source_segment(suite, node)
        if seg:
            micro.append((prefix + "\n" + seg) if prefix else seg)
    return micro or [suite]


async def gather_with_quorum(coros: list, min_done: int, grace_sec: float = 12.0) -> list:
    """Run coroutines in parallel; once `min_done` finish, wait up to `grace_sec` then cancel stragglers.
    Always cancels and awaits all pending child tasks if the outer caller is cancelled (zero leaked lanes!).
    """
    if not coros:
        return []
    tasks = [asyncio.create_task(c) for c in coros]
    pending = set(tasks)
    try:
        if min_done >= len(tasks):
            return await asyncio.gather(*tasks)
        done_cnt = 0
        while pending and done_cnt < min_done:
            done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
            done_cnt += len(done)
        if pending and grace_sec > 0:
            done, pending = await asyncio.wait(pending, timeout=grace_sec)
        for t in pending:
            t.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        pending.clear()
    except BaseException:
        still = [t for t in tasks if not t.done()]
        for t in still:
            t.cancel()
        if still:
            await asyncio.gather(*still, return_exceptions=True)
        raise
    out = []
    for t in tasks:
        if t.cancelled():
            out.append("")
        else:
            exc = t.exception()
            out.append("" if exc is not None else t.result())
    return out


def extract_embedded_source(prompt: str) -> tuple[str, str]:
    """Extract the largest fenced code block from a patch prompt, returning (code, kind)."""
    blocks = re.findall(r"```([a-zA-Z0-9_+-]*)\n(.*?)```", prompt, flags=re.S)
    if not blocks:
        return "", ""
    lang, code = max(blocks, key=lambda b: len(b[1]))
    lang_l = lang.strip().lower()
    if lang_l in ("js", "javascript", "node", "mjs", "cjs"):
        return code, "js"
    return code, "python"


def apply_search_replace(base_code: str, patch_text: str) -> tuple[str, int, int]:
    """Apply exact SEARCH/REPLACE blocks to base_code. Returns (patched_code, applied, failed)."""
    blocks = re.findall(
        r"<{7}\s*SEARCH\r?\n(.*?)\r?\n={7}\r?\n(.*?)\r?\n>{7}\s*REPLACE",
        patch_text,
        flags=re.S,
    )
    if not blocks:
        return base_code, 0, 1
    out = base_code
    applied = 0
    failed = 0
    for search, replace in blocks:
        if search in out:
            out = out.replace(search, replace, 1)
            applied += 1
        elif search.strip() and search.strip() in out:
            out = out.replace(search.strip(), replace.strip(), 1)
            applied += 1
        else:
            failed += 1
    return out, applied, failed


def extract_stdio_examples(prompt: str) -> list[tuple[str, str]]:
    """Extract public STDIN/STDOUT sample Input/Output blocks from competitive programming specs."""
    pairs: list[tuple[str, str]] = []
    # Try explicit Sample/Example Input first so prose "Input / Output" sections never shadow real samples!
    patterns = (
        re.compile(
            r"(?:Sample|Example)\s+Input(?:\s*\d+)?\s*:?\s*\n+(?:```[^\n]*\n)?(.*?)(?:\n```)?\s*\n+"
            r"(?:Sample|Example)\s+Output(?:\s*\d+)?\s*:?\s*\n+(?:```[^\n]*\n)?(.*?)(?:\n```|(?=\n\s*\n\s*(?:Sample|Example|Note|Explanation|Constraint)|\n(?:Sample|Example)\s+Input|\nNote\b|\nExplanation\b|\Z))",
            re.S | re.I,
        ),
        re.compile(
            r"(?:^|\n)Input(?:\s*\d+)?\s*:?\s*\n+(?:```[^\n]*\n)?(.*?)(?:\n```)?\s*\n+"
            r"Output(?:\s*\d+)?\s*:?\s*\n+(?:```[^\n]*\n)?(.*?)(?:\n```|(?=\n\s*\n\s*(?:Input|Note|Explanation)|\nInput|\nNote\b|\nExplanation\b|\Z))",
            re.S | re.I,
        ),
    )
    for rx in patterns:
        for m in rx.finditer(prompt):
            inp = m.group(1).strip("\r\n")
            out = m.group(2).strip()
            if not inp or not out or len(inp) > 4000 or len(out) > 4000:
                continue
            low_both = (inp + "\n" + out).lower()
            if any(tok in low_both for tok in ("the first line", "each test", "for each test", "contains a single", "contains two", "constraints", "\\leq", "\\le ", "it is guaranteed", "output \"")):
                continue
            if re.search(r"\b(the|contains|consists|integer|integers|string|given|where|followed)\b", inp, re.I):
                continue
            pairs.append((inp + "\n", out))
            if len(pairs) >= 4:
                break
        if pairs:
            break
    return pairs


def _summarize_sandbox_error(stderr: str, max_len: int = 140) -> str:
    """Extract the single most informative exception/error line from a sandbox traceback."""
    if not stderr or not stderr.strip():
        return ""
    lines = [ln.strip() for ln in stderr.strip().splitlines() if ln.strip()]
    if not lines:
        return ""
    # Prefer the last line that looks like a Python/Node exception or assertion
    for ln in reversed(lines):
        if re.search(
            r"(Error|Exception|AssertionError|SyntaxError|TypeError|ValueError|NameError|"
            r"KeyError|IndexError|AttributeError|ZeroDivisionError|RecursionError|Timeout)",
            ln,
        ):
            return ln[:max_len]
    return lines[-1][:max_len]


class WaveBlackboard:
    """Execution-grounded shared context blackboard passed from Stage A -> Stage B.

    Only stores deterministic facts observed from sandbox runs (runtime errors, verified
    public I/O mismatches, structural divergence notices, and explicitly marked unverified
    blind-test disputes). Rendered identically across informed Stage B lanes so Prefix KV
    caches (Radix / Splash / Clover) reuse the shared <problem> + <blackboard> branch.
    """

    def __init__(self) -> None:
        self.runtime_errors: list[str] = []
        self.stdio_mismatches: list[str] = []
        self.disputed_tests: list[str] = []
        self.notes: list[str] = []

    def add_error(self, stderr: str) -> None:
        summary = _summarize_sandbox_error(stderr)
        if summary and summary not in self.runtime_errors and len(self.runtime_errors) < 3:
            self.runtime_errors.append(summary)

    def add_stdio_mismatch(self, sample_idx: int, expected: str, got: str) -> None:
        exp_s = " ".join(expected.strip().splitlines())[:60]
        got_s = " ".join(got.strip().splitlines())[:60] or "<empty>"
        msg = f"Sample #{sample_idx + 1}: expected `{exp_s}`, Stage A produced `{got_s}`"
        if msg not in self.stdio_mismatches and len(self.stdio_mismatches) < 2:
            self.stdio_mismatches.append(msg)

    def add_disputed_test(self, suite: str) -> None:
        compact = " ; ".join(ln.strip() for ln in suite.strip().splitlines() if ln.strip())[:140]
        if compact and compact not in self.disputed_tests and len(self.disputed_tests) < 2:
            self.disputed_tests.append(compact)

    def add_note(self, note: str) -> None:
        note = note.strip()
        if note and note not in self.notes and len(self.notes) < 2:
            self.notes.append(note)

    def is_empty(self) -> bool:
        return not (self.runtime_errors or self.stdio_mismatches or self.disputed_tests or self.notes)

    def render(self, max_chars: int = 900) -> str:
        if self.is_empty():
            return ""
        lines = [
            "<blackboard>",
            "Stage A execution facts (verify everything against <problem>; do not trust blind tests over the spec):",
        ]
        if self.runtime_errors:
            lines.append("- Observed sandbox errors to avoid: " + " | ".join(self.runtime_errors))
        if self.stdio_mismatches:
            lines.append("- Verified public I/O sample failures: " + " | ".join(self.stdio_mismatches))
        if self.disputed_tests:
            lines.append("- Disputed blind tests (unverified, check spec): " + " | ".join(self.disputed_tests))
        for n in self.notes:
            lines.append("- " + n)
        lines.append("</blackboard>")
        out = "\n".join(lines)
        if len(out) <= max_chars:
            return out
        # Trim cleanly on line boundary while preserving closing tag
        body_budget = max_chars - len("\n</blackboard>")
        clipped = out[:body_budget].rsplit("\n", 1)[0]
        return clipped + "\n</blackboard>"
