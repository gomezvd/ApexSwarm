#!/usr/bin/env python3
"""Verification micro-guards and paired statistical promotion gates for ApexSwarm.

Provides:
  1. Dynamic sandbox scientific-package probing (`get_sandbox_package_guidance`)
     so Python/PAL prompts never crash on unavailable imports.
  2. Bounded-range & format validation gate (`extract_int_bounds`,
     `check_answer_format_gate`) to reject out-of-range integers, NaN/None,
     rambling prose, or accidental multi-number stdout dumps before voting.
  3. Unanchored 50-digit `mpmath`/`numpy` numerical verification prompt builder
     (`build_mpmath_numeric_prompt`) for nonlinear/geometry Olympiad tasks.
  4. Exact paired 2x2 contingency, Wilson 95% CI, exact two-sided McNemar
     p-value, and dual-regime promotion/rollback gate (`evaluate_promotion_gate`).
"""

from __future__ import annotations

import argparse
import ast
from fractions import Fraction
import importlib.util
import json
import math
import re
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import NormalDist
from typing import Any, Mapping, Optional

# ---------------------------------------------------------------------------
# 1. Dynamic Sandbox Package Awareness
# ---------------------------------------------------------------------------

SCIENTIFIC_PACKAGES: tuple[str, ...] = (
    "sympy",
    "z3",
    "numpy",
    "mpmath",
    "scipy",
    "shapely",
    "cvxpy",
    "networkx",
)

_CACHED_PKG_GUIDANCE: Optional[str] = None
_CACHED_PKG_PROBE: Optional[tuple[list[str], list[str]]] = None


def probe_sandbox_packages(force_refresh: bool = False) -> tuple[list[str], list[str]]:
    """Return ``(available, missing)`` scientific packages in the active Python env."""
    global _CACHED_PKG_PROBE
    if _CACHED_PKG_PROBE is not None and not force_refresh:
        return list(_CACHED_PKG_PROBE[0]), list(_CACHED_PKG_PROBE[1])
    avail: list[str] = []
    missing: list[str] = []
    for pkg in SCIENTIFIC_PACKAGES:
        try:
            spec = importlib.util.find_spec(pkg)
        except (ImportError, ValueError, ModuleNotFoundError):
            spec = None
        if spec is not None:
            avail.append(pkg)
        else:
            missing.append(pkg)
    _CACHED_PKG_PROBE = (avail, missing)
    return list(avail), list(missing)


def get_sandbox_package_guidance(force_refresh: bool = False) -> str:
    """Build a concise prompt-ready listing of available vs missing sandbox packages."""
    global _CACHED_PKG_GUIDANCE
    if _CACHED_PKG_GUIDANCE is not None and not force_refresh:
        return _CACHED_PKG_GUIDANCE
    avail, missing = probe_sandbox_packages(force_refresh=force_refresh)
    msg = "Available Python packages: stdlib (fractions, itertools, math, decimal, random)"
    if avail:
        msg += ", " + ", ".join(avail)
    if missing:
        msg += f". NOT installed (do NOT import): {', '.join(missing)}"
    _CACHED_PKG_GUIDANCE = msg
    return msg


# ---------------------------------------------------------------------------
# 2. Bounded-Range & Format Validation Gate (Zero-Anchoring)
# ---------------------------------------------------------------------------

_INT_RANGE_RE = re.compile(
    r"(?:"
    r"(?:between|from|entre)\s+(-?\d+)\s+(?:and|to|y)\s+(-?\d+)"
    r"|(-?\d+)\s*(?:<=|≤)\s*[A-Za-z_][A-Za-z0-9_]*\s*(?:<=|≤)\s*(-?\d+)"
    r"|in\s*\[\s*(-?\d+)\s*,\s*(-?\d+)\s*\]"
    r")",
    re.IGNORECASE,
)

_REMAINDER_MOD_RE = re.compile(
    r"(?:"
    r"remainder\s+(?:when|upon|after)\s+[^.\n]{0,60}?(?:divided\s+by|dividing\s+by)\s+(\d+)"
    r"|resto\s+al\s+dividir\s+[^.\n]{0,40}?(?:por|entre)\s+(\d+)"
    r"|\bmod(?:ulo)?\s+(\d+)"
    r")",
    re.IGNORECASE,
)

_INT_EXPECTED_RE = re.compile(
    r"\b(?:exact\s+integer|positive\s+integer|non-?negative\s+integer|integer\s+answer|"
    r"remainder\s+when|divided\s+by\s+\d+|mod(?:ulo)?\s+\d+|entero\s+exacto|resto\s+al\s+dividir)\b",
    re.IGNORECASE,
)

_COUNT_INT_RE = re.compile(
    r"\b(?:how\s+many|number\s+of\s+(?:ways|pairs|triples|tuples|solutions|strings|paths|subsets|integers)|"
    r"cu[aá]ntos|n[uú]mero\s+de\s+(?:formas|pares|soluciones))\b",
    re.IGNORECASE,
)

_NON_INT_PROMPT_RE = re.compile(
    r"\b(?:probability|expected\s+value|expectation|rational|fraction|decimal|percent|"
    r"p\s*/\s*q|m\s*/\s*n|rounded\s+to|sqrt|pi|probabilidad|valor\s+esperado|fracci[oó]n)\b",
    re.IGNORECASE,
)

_MULTI_NUM_GARBAGE_RE = re.compile(
    r"^-?\d+(?:\.\d+)?(?:\s+-?\d+(?:\.\d+)?){1,12}$"
)

_MULTI_VALUE_PROMPT_RE = re.compile(
    r"\b(?:space-?separated|comma-?separated|list\s+all|all\s+values|tuple|pair\s+of|"
    r"coordinates|ordered\s+pair|separated\s+by\s+spaces)\b",
    re.IGNORECASE,
)

_PLACEHOLDER_STRINGS = frozenset({
    "...", "todo", "tbd", "none", "null", "nan", "inf", "-inf", "+inf",
    "answer", "your_answer", "<answer>", "???",
})


def extract_int_bounds(problem: str) -> Optional[tuple[int, int]]:
    """Extract explicit inclusive integer bounds ``(lo, hi)`` stated in ``problem``."""
    if not problem:
        return None
    lo: Optional[int] = None
    hi: Optional[int] = None

    for m in _INT_RANGE_RE.finditer(problem):
        vals = [g for g in m.groups() if g is not None]
        if len(vals) == 2:
            a, b = int(vals[0]), int(vals[1])
            if a <= b:
                lo = a if lo is None else max(lo, a)
                hi = b if hi is None else min(hi, b)

    for m in _REMAINDER_MOD_RE.finditer(problem):
        vals = [g for g in m.groups() if g is not None]
        if vals:
            mod = int(vals[0])
            if mod >= 2:
                lo = 0 if lo is None else max(lo, 0)
                hi = (mod - 1) if hi is None else min(hi, mod - 1)

    if lo is not None and hi is not None and lo <= hi:
        return (lo, hi)
    return None


def _is_non_finite_number(val: Any) -> bool:
    if isinstance(val, bool):
        return False
    if isinstance(val, float):
        return math.isnan(val) or math.isinf(val)
    return False


def check_answer_format_gate(problem: str, answer: Any) -> str:
    """Validate ``answer`` against prompt format and explicit bounds.

    Returns an empty string ``""`` when valid, or a concise non-anchoring
    rejection reason suitable for TIR self-repair feedback.
    """
    if answer is None:
        return "empty/null answer"

    if _is_non_finite_number(answer):
        return f"invalid non-finite value {answer!r}"

    # Structured dict payload (common in ApexSwarm JSON-answering tasks)
    if isinstance(answer, dict):
        if not answer:
            return "empty JSON object"
        for k, v in answer.items():
            if _is_non_finite_number(v):
                return f"field {k!r} has non-finite value {v!r}"
            if isinstance(v, str) and v.strip().lower() in _PLACEHOLDER_STRINGS:
                return f"field {k!r} has placeholder/invalid value {v!r}"
        try:
            from inkling_lab import sim_verify as _sim_verify
            if _sim_verify.is_formal_invariants_enabled():
                _inv_ok, _inv_viol = _sim_verify.check_structured_math_invariants(answer)
                if not _inv_ok and _inv_viol:
                    return f"formal invariant violation: {_inv_viol[0]}"
        except Exception:
            pass
        if len(answer) == 1 and "answer" in answer:
            return check_answer_format_gate(problem, answer["answer"])
        return ""

    if isinstance(answer, (list, tuple)):
        if not answer:
            return "empty list answer"
        for item in answer:
            if _is_non_finite_number(item):
                return f"list contains non-finite value {item!r}"
        return ""

    if isinstance(answer, bool):
        return ""

    cleaned = str(answer).strip()
    if not cleaned:
        return "empty answer"
    if cleaned.lower() in _PLACEHOLDER_STRINGS:
        return f"invalid placeholder/non-finite value {cleaned!r}"

    if len(cleaned) > 120 and " " in cleaned and not re.fullmatch(r"-?\d+(?:/\d+)?", cleaned):
        return "output looks like rambling prose instead of a concise exact value"

    if _MULTI_NUM_GARBAGE_RE.fullmatch(cleaned) and not _MULTI_VALUE_PROMPT_RE.search(problem or ""):
        return f"multi-number stdout dump {cleaned!r}; print a single exact value"

    expects_int = bool(
        problem
        and (
            _INT_EXPECTED_RE.search(problem)
            or (_COUNT_INT_RE.search(problem) and not _NON_INT_PROMPT_RE.search(problem))
        )
    )
    if expects_int:
        if re.fullmatch(r"-?\d+", cleaned):
            v = int(cleaned)
        else:
            return f"expected an exact integer, got {cleaned!r}"
        bounds = extract_int_bounds(problem)
        if bounds is not None:
            lo, hi = bounds
            if v < lo or v > hi:
                return f"integer {v} is outside the required range [{lo}, {hi}]"

    return ""


# ---------------------------------------------------------------------------
# 3. Unanchored 50-Digit mpmath/numpy Numerical Verification Prompt Builder
# ---------------------------------------------------------------------------

def build_mpmath_numeric_prompt(problem: str, schema_hint: str = "") -> str:
    """Build an unanchored 50-digit numerical verification prompt for nonlinear/geometry tasks."""
    pkg_hint = get_sandbox_package_guidance()
    extra_schema = f"\nOUTPUT SCHEMA:\n{schema_hint.strip()}\n" if schema_hint.strip() else ""
    return (
        "SOLVE INDEPENDENTLY USING HIGH-PRECISION NUMERICAL COMPUTATION (50-DIGIT MPMATH / NUMPY).\n"
        f"{pkg_hint}\n"
        "Strategy:\n"
        "1. Do NOT rely on slow symbolic `sympy.solve` for nonlinear, geometric, trigonometric, or optimization equations.\n"
        "2. Use `mpmath` with `mp.dps = 50` (e.g., `mp.findroot`, `mp.quad`, `mp.nsum`, `mp.identify`) or `numpy`/`scipy.optimize` "
        "to compute the answer to >=30 significant digits, then snap to exact rational/radical/integer form and verify by direct substitution.\n"
        "3. Include `assert` checks verifying every equation/constraint in the problem to < 1e-25 residual.\n"
        f"{extra_schema}\n"
        f"PROBLEM:\n{problem.strip()}\n"
    )


# ---------------------------------------------------------------------------
# 3b. Exact Rational/Symbolic Equivalence, Non-Anchoring Errors & AST Hygiene
# ---------------------------------------------------------------------------

_EXACT_RAT_STR_RE = re.compile(r"^\s*(-?\d+)\s*(?:/\s*(-?\d+))?\s*$")
_FRAC_CTOR_RE = re.compile(r"^\s*Fraction\(\s*(-?\d+)\s*,\s*(-?\d+)\s*\)\s*$")
_SANDBOX_PATH_SCRUB_RE = re.compile(
    r"(?:/Users/[^\s'\"]+|/private/var/[^\s'\"]+|/tmp/[^\s'\"]+|/home/[^\s'\"]+)"
)


def _to_exact_fraction(val: Any) -> Optional[Fraction]:
    """Convert ints, exact rational strings, or finite floats closely matching a rational to Fraction."""
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, int):
        return Fraction(val, 1)
    if isinstance(val, float):
        if not math.isfinite(val):
            return None
        if val == 0.0:
            return Fraction(0, 1)
        if abs(val) >= 1e-9 and abs(val - round(val)) < 1e-12 * max(1.0, abs(val)):
            return Fraction(int(round(val)), 1)
        approx = Fraction(val).limit_denominator(100000)
        if abs(float(approx) - val) < 1e-12 * max(1.0, abs(val)):
            return approx
        return None
    if isinstance(val, str):
        s = val.strip().strip("$`").rstrip(".")
        if not s:
            return None
        m_f = _FRAC_CTOR_RE.match(s)
        if m_f:
            d = int(m_f.group(2))
            return Fraction(int(m_f.group(1)), d) if d != 0 else None
        m_r = _EXACT_RAT_STR_RE.match(s)
        if m_r:
            num = int(m_r.group(1))
            den = int(m_r.group(2)) if m_r.group(2) is not None else 1
            return Fraction(num, den) if den != 0 else None
        try:
            fv = float(s)
        except ValueError:
            return None
        return _to_exact_fraction(fv)
    return None


def _to_float_scalar(val: Any) -> Optional[float]:
    if isinstance(val, bool) or val is None:
        return None
    if isinstance(val, (int, float)):
        fv = float(val)
        return fv if math.isfinite(fv) else None
    if isinstance(val, str):
        s = val.strip().strip("$`").rstrip(".")
        f = _to_exact_fraction(s)
        if f is not None:
            return float(f)
        try:
            fv = float(s)
            return fv if math.isfinite(fv) else None
        except ValueError:
            return None
    return None


def _scalar_equivalent(a: Any, b: Any) -> bool:
    if a == b and type(a) is type(b):
        return True
    if isinstance(a, bool) or isinstance(b, bool):
        sa = str(a).strip().lower()
        sb = str(b).strip().lower()
        return sa in ("true", "false") and sa == sb
    fa = _to_exact_fraction(a)
    fb = _to_exact_fraction(b)
    if fa is not None and fb is not None:
        return fa == fb
    if isinstance(a, int) and isinstance(b, int):
        return a == b
    if isinstance(a, str) and isinstance(b, str):
        sa, sb = a.strip(), b.strip()
        if _EXACT_RAT_STR_RE.match(sa) and _EXACT_RAT_STR_RE.match(sb):
            return fa is not None and fb is not None and fa == fb
        if sa.lower() == sb.lower():
            return True
    xa = _to_float_scalar(a)
    xb = _to_float_scalar(b)
    if xa is not None and xb is not None:
        if fa is not None and fb is not None:
            return fa == fb
        scale = max(abs(xa), abs(xb), 1.0)
        return abs(xa - xb) < 1e-12 * scale
    return False


def answers_equivalent(a: Any, b: Any) -> bool:
    """Arbitrary-precision exact rational + recursive JSON equivalence (never degrades exact rationals to float64)."""
    if isinstance(a, str) and isinstance(b, str):
        sa, sb = a.strip(), b.strip()
        if sa == sb:
            return True
        if sa.startswith("{") and sb.startswith("{"):
            try:
                oa, ob = json.loads(sa), json.loads(sb)
                return answers_equivalent(oa, ob)
            except Exception:
                pass
    if isinstance(a, dict) and isinstance(b, dict):
        if set(a.keys()) != set(b.keys()):
            return False
        return all(answers_equivalent(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            return False
        return all(answers_equivalent(x, y) for x, y in zip(a, b))
    return _scalar_equivalent(a, b)


def prefer_canonical_answer(rep_json: str, cand_json: str) -> str:
    """When two JSON strings are mathematically equivalent, prefer exact integer/rational representation over floats."""
    if "." in rep_json and "." not in cand_json:
        return cand_json
    if "/" in cand_json and "." in rep_json:
        return cand_json
    return rep_json


def non_anchoring_error_hint(err: str) -> str:
    """Extract a compact error class/hint with ALL host paths and multi-digit numbers stripped (zero anchoring)."""
    if not err:
        return ""
    s = _SANDBOX_PATH_SCRUB_RE.sub("<sandbox>", str(err)).strip()
    low = s.lower()
    if "timeout" in low or "timed out" in low or "time limit" in low:
        return "TIMEOUT (avoid slow brute-force loops or symbolic sympy.solve; use exact DP, Z3, or 50-digit mpmath/numpy)"
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    tail = lines[-1] if lines else s
    if tail.startswith("AssertionError") or "AssertionError" in s:
        return "AssertionError (constraint check failed)"
    m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*(?:Error|Exception))\b(?::\s*(.*))?$", tail)
    if m:
        exc_name = m.group(1)
        exc_msg = (m.group(2) or "").strip()
        exc_msg = re.sub(r"\b\d{2,}\b", "<N>", exc_msg)
        exc_msg = _SANDBOX_PATH_SCRUB_RE.sub("<sandbox>", exc_msg)
        if exc_msg and len(exc_msg) <= 90 and exc_name in (
            "ModuleNotFoundError", "ImportError", "KeyError", "AttributeError",
            "TypeError", "SyntaxError", "NameError",
        ):
            return f"{exc_name}: {exc_msg}"
        return exc_name
    if "not valid json" in low or ("json" in low and "decode" in low):
        return "Invalid/missing JSON stdout (print exactly one valid JSON object via json.dumps)"
    if "syntax" in low:
        return "SyntaxError"
    return "Runtime/format failure"


def check_python_hygiene(code: str) -> list[str]:
    """Zero-dependency AST hygiene check catching high-signal Python warnings and builtin shadowing.

    Catches:
      - SyntaxWarning (e.g. invalid escape sequences)
      - bare `except:`
      - mutable default arguments (`[]`, `{}`, `set()`)
      - wildcard imports (`from x import *`)
      - always-true tuple assertions (`assert (a, b)`)
      - duplicate dict literal keys
      - user-defined `def eval(` / `def exec(` shadowing Python builtins (avoids AST sandbox false-positives)
    """
    if not code or not code.strip():
        return []
    issues: list[str] = []
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", SyntaxWarning)
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return []
    for w in caught:
        if issubclass(w.category, SyntaxWarning):
            issues.append(f"line {w.lineno}: SyntaxWarning: {w.message}")

    _RE_FUNCS = frozenset({"compile", "match", "search", "fullmatch", "findall", "finditer", "sub", "subn", "split"})
    _RE_FLAG_MAP = {
        "I": re.IGNORECASE, "IGNORECASE": re.IGNORECASE,
        "M": re.MULTILINE, "MULTILINE": re.MULTILINE,
        "S": re.DOTALL, "DOTALL": re.DOTALL,
        "X": re.VERBOSE, "VERBOSE": re.VERBOSE,
        "A": re.ASCII, "ASCII": re.ASCII,
        "U": re.UNICODE, "UNICODE": re.UNICODE,
    }

    def _eval_re_flags(expr: ast.AST) -> Optional[int]:
        if isinstance(expr, ast.Constant) and isinstance(expr.value, int):
            return int(expr.value)
        if isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name) and expr.value.id == "re":
            return _RE_FLAG_MAP.get(expr.attr)
        if isinstance(expr, ast.Name) and expr.id in _RE_FLAG_MAP:
            return _RE_FLAG_MAP[expr.id]
        if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.BitOr):
            lv = _eval_re_flags(expr.left)
            rv = _eval_re_flags(expr.right)
            if lv is not None and rv is not None:
                return lv | rv
        return None

    def _walk_hygiene(node: ast.AST, in_try: bool = False) -> None:
        if isinstance(node, ast.Call) and not in_try:
            fn = node.func
            re_name = None
            if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "re" and fn.attr in _RE_FUNCS:
                re_name = fn.attr
            if re_name and node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                pat = node.args[0].value
                flags_val = 0
                flags_known = True
                flag_arg = None
                if re_name == "compile" and len(node.args) >= 2:
                    flag_arg = node.args[1]
                else:
                    for kw in node.keywords:
                        if kw.arg == "flags":
                            flag_arg = kw.value
                            break
                if flag_arg is not None:
                    ev_f = _eval_re_flags(flag_arg)
                    if ev_f is None:
                        flags_known = False
                    else:
                        flags_val = ev_f
                if flags_known:
                    try:
                        re.compile(pat, flags_val)
                    except re.error as exc:
                        issues.append(f"line {node.lineno}: fatal invalid regex literal in re.{re_name}(): {exc}")
        child_in_try = in_try or isinstance(node, ast.Try)
        for child in ast.iter_child_nodes(node):
            # Inside ast.Try, only body is guarded by try/except; handlers/orelse/finalbody are outside try
            if isinstance(node, ast.Try):
                _walk_hygiene(child, in_try=(in_try or (child in node.body)))
            else:
                _walk_hygiene(child, in_try=child_in_try)

    _walk_hygiene(tree, in_try=False)

    for node in ast.walk(tree):
        if isinstance(node, ast.ExceptHandler) and node.type is None:
            issues.append(f"line {node.lineno}: bare except catches BaseException")
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name in ("eval", "exec"):
                issues.append(f"line {node.lineno}: def {node.name}() shadows Python builtin")
            all_defaults = list(node.args.defaults) + [d for d in node.args.kw_defaults if d is not None]
            for d in all_defaults:
                if isinstance(d, (ast.List, ast.Dict, ast.Set)):
                    issues.append(f"line {d.lineno}: mutable default argument in {node.name}()")
        elif isinstance(node, ast.ImportFrom):
            if any(alias.name == "*" for alias in node.names):
                issues.append(f"line {node.lineno}: wildcard import from {node.module or ''}")
        elif isinstance(node, ast.Assert) and isinstance(node.test, ast.Tuple) and len(node.test.elts) >= 1:
            issues.append(f"line {node.lineno}: assert (...) with non-empty tuple is always True")
        elif isinstance(node, ast.Dict):
            seen_consts: set[Any] = set()
            for k in node.keys:
                if isinstance(k, ast.Constant):
                    key_id = (type(k.value), k.value)
                    if key_id in seen_consts:
                        issues.append(f"line {k.lineno}: duplicate dict literal key {k.value!r}")
                    seen_consts.add(key_id)
    return issues[:12]


def has_fatal_python_hygiene(issues: list[str] | tuple[str, ...]) -> bool:
    """Return True when AST hygiene found a guaranteed runtime crash (e.g. unguarded invalid regex literal)."""
    return any("fatal invalid regex literal" in str(it) for it in (issues or ()))


# ---------------------------------------------------------------------------
# 3c. Late-2026 TTC Confidence & Verification Guards (Consilience, Surprisal, V4V)
# ---------------------------------------------------------------------------


def model_family_key(model_name: str) -> str:
    """Coarse orthogonal model-family identifier for cross-family V4V auditing."""
    s = (model_name or "").strip().lower()
    if not s:
        return "unknown"
    for fam in ("inkling", "qwen4", "qwen", "deepseek", "glm", "flint", "gemma", "llama", "muse", "raon", "claude", "gemini", "gpt", "o3", "o4"):
        if fam in s:
            return fam
    return s.split("/", 1)[-1].split("-", 1)[0] or "unknown"


def _tok_cert(t: dict[str, Any]) -> float:
    """Rényi-2 collision certainty sum(p_j^2) in [0, 1] from OpenAI logprobs token entry."""
    if not isinstance(t, dict):
        return 0.5
    tops: list[float] = []
    for x in (t.get("top_logprobs") or ()):
        if not isinstance(x, dict):
            continue
        raw_lp = x.get("logprob")
        if raw_lp is None:
            continue
        try:
            lp_f = float(raw_lp)
        except (TypeError, ValueError):
            continue
        if math.isfinite(lp_f):
            tops.append(math.exp(max(-30.0, min(0.0, lp_f))))
    if tops:
        return min(1.0, sum(p * p for p in tops))
    raw_lp = t.get("logprob")
    if raw_lp is not None:
        try:
            lp_f = float(raw_lp)
            if math.isfinite(lp_f):
                return math.exp(2.0 * max(-30.0, min(0.0, lp_f)))
        except (TypeError, ValueError):
            pass
    return 0.5


def consilience_weight(lp_content: Any, alpha: float = 0.5) -> float:
    """Consilience temporal confidence asymmetry weight in [0.5, 2.0] (arXiv:2608.09898).

    Rewards trajectories that explore early (lower initial certainty) and converge strongly
    at the end (higher final certainty), avoiding overconfident shortcut collapses.
    Returns 1.0 neutrally when logprobs are absent or < 16 tokens.
    """
    if not lp_content or not isinstance(lp_content, (list, tuple)) or len(lp_content) < 16:
        return 1.0
    cs = [_tok_cert(t) for t in lp_content]
    p = min(max(4, len(cs) // 20), len(cs) // 4)
    w = max(8, min(256, len(cs) // 5, (len(cs) - p) // 2))
    if w <= 0 or p + w > len(cs):
        return 1.0
    s = (sum(cs[-w:]) - alpha * sum(cs[p : p + w])) / w
    return max(0.5, min(2.0, math.exp(0.7 * (s - 0.5 * (1.0 - alpha)))))


def length_norm_surprisal(lp_content: Any) -> float:
    """Length-normalized negative log-likelihood tie-breaker (arXiv:2602.07670).

    Among 100%-passing AST-clean code candidates, higher surprisal favors non-shortcut
    tail solutions over greedy boilerplate. Returns 0.0 when logprobs are absent.
    """
    if not lp_content or not isinstance(lp_content, (list, tuple)):
        return 0.0
    nlls: list[float] = []
    for t in lp_content:
        if not isinstance(t, dict):
            continue
        raw_lp = t.get("logprob")
        if raw_lp is None:
            continue
        try:
            lp_f = float(raw_lp)
        except (TypeError, ValueError):
            continue
        if math.isfinite(lp_f):
            nlls.append(-max(-30.0, min(0.0, lp_f)))
    return (sum(nlls) / len(nlls)) if nlls else 0.0


def v4v_suite_weights(
    pass_matrix: list[list[int]] | list[tuple[int, ...]],
    cand_families: list[str] | tuple[str, ...],
    suite_families: Optional[list[str] | tuple[str, ...]] = None,
    pinned_suites: Optional[set[int] | list[int] | tuple[int, ...]] = None,
) -> tuple[list[float], list[int]]:
    """Verifier-for-Verifier (V4V) suite weighting & contested-suite detection (arXiv:2610.28679).

    Returns ``(weights, contested_indices)`` where ``pass_matrix[cand][suite]`` is truthy (1) or falsy (0).
    - Pinned suites (explicit prompt examples) and all-fail tasks always keep weight 1.0.
    - Unpinned 0%-pass suites are quarantined (weight 0.0) when >=2 orthogonal families and >=3 candidates
      all fail, else downweighted (0.25).
    - Contested minority suites: flagged in ``contested_indices`` (initial weight 0.25, pending V4V audit)
      when either:
      (a) cross-family minority: passes < n_c/2 candidates, all passing candidates share ``suite_families[s]``,
          and an orthogonal-family candidate passes other suites; OR
      (b) single-family decisive minority splitter: passes >0 and <= max(1, n_c // 3) candidates (strictly
          minority < n_c/2) while >=2 failing candidates pass 100% of all other suites (prevents 1 over-literal
          minority blind test from flipping an otherwise-unanimous CodeT winner).
    """
    n_c = len(pass_matrix)
    if not n_c or not pass_matrix[0]:
        return [], []
    n_s = len(pass_matrix[0])
    pinned = set(pinned_suites or ())
    fams = list(cand_families) if cand_families else ["unknown"] * n_c
    n_fams = len(set(fams))
    any_ok = any(any(row) for row in pass_matrix)
    weights: list[float] = []
    contested: list[int] = []
    for s in range(n_s):
        hit = [c for c in range(n_c) if pass_matrix[c][s]]
        if s in pinned or not any_ok:
            weights.append(1.0)
            continue
        if not hit:
            weights.append(0.0 if (n_fams >= 2 and n_c >= 3) else 0.25)
            continue
        is_cross_fam_contested = bool(
            suite_families
            and s < len(suite_families)
            and n_fams >= 2
            and 0 < len(hit) < n_c
            and {fams[c] for c in hit} == {suite_families[s]}
            and any(
                fams[c] != suite_families[s] and any(pass_matrix[c][k] for k in range(n_s) if k != s)
                for c in range(n_c)
            )
        )
        # Single-family decisive minority splitter (needs >=3 candidates and >=2 suites so "all other suites" is meaningful)
        is_minority_splitter = False
        if not is_cross_fam_contested and n_c >= 3 and n_s >= 2 and 0 < len(hit) < n_c / 2 and len(hit) <= max(1, n_c // 3):
            failing_perfect_elsewhere = sum(
                1
                for c in range(n_c)
                if not pass_matrix[c][s] and all(pass_matrix[c][k] for k in range(n_s) if k != s)
            )
            if failing_perfect_elsewhere >= 2:
                is_minority_splitter = True
        if is_cross_fam_contested or is_minority_splitter:
            contested.append(s)
            weights.append(0.25)
        else:
            weights.append(1.0)
    return weights, contested


# ---------------------------------------------------------------------------
# 4. Exact Paired McNemar + Wilson 95% CI Promotion Gate
# ---------------------------------------------------------------------------

_WILSON_Z_95: float = NormalDist().inv_cdf(0.975)


def wilson_ci_95(k: int, n: int) -> tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval clamped to [0.0, 1.0]."""
    if n <= 0:
        return (0.0, 0.0)
    z2 = _WILSON_Z_95 * _WILSON_Z_95
    p = k / n
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (_WILSON_Z_95 * math.sqrt((p * (1.0 - p) / n) + (z2 / (4.0 * n * n)))) / denom
    lo = 0.0 if k == 0 else max(0.0, center - half)
    hi = 1.0 if k == n else min(1.0, center + half)
    return (lo, hi)


def mcnemar_exact_p(n01: int, n10: int) -> float:
    """Exact two-sided binomial McNemar p-value for discordant pairs (n01 fixed, n10 broken)."""
    m = n01 + n10
    if m == 0:
        return 1.0
    k = min(n01, n10)
    two_tail = 2 * sum(math.comb(m, i) for i in range(k + 1))
    denom = 1 << m
    return 1.0 if two_tail >= denom else two_tail / denom


def paired_contingency(
    baseline: Mapping[str, bool],
    treatment: Mapping[str, bool],
) -> dict[str, int]:
    """Compute paired 2x2 contingency counts over shared problem IDs."""
    shared = sorted(set(baseline.keys()) & set(treatment.keys()))
    n11 = n01 = n10 = n00 = 0
    for pid in shared:
        b = bool(baseline[pid])
        t = bool(treatment[pid])
        if b and t:
            n11 += 1
        elif (not b) and t:
            n01 += 1
        elif b and (not t):
            n10 += 1
        else:
            n00 += 1
    return {
        "n": len(shared),
        "n11": n11,
        "n01": n01,
        "n10": n10,
        "n00": n00,
        "baseline_passed": n11 + n10,
        "treatment_passed": n11 + n01,
    }


@dataclass
class GateConfig:
    min_primary_net_gain: int = 1
    max_primary_regressions: int = 1
    require_significant_or_zero_regressions: bool = True
    alpha: float = 0.05
    min_secondary_net_gain: int = 0
    max_secondary_regressions: int = 0
    max_anchor_drop_pct: float = 1.0


@dataclass
class RegimeStats:
    name: str
    n: int
    base_passed: int
    cand_passed: int
    base_pct: float
    cand_pct: float
    delta_pct: float
    base_ci_95: tuple[float, float]
    cand_ci_95: tuple[float, float]
    n11: int
    n01_fixed: int
    n10_broken: int
    n00: int
    mcnemar_exact_p: float

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["base_ci_95"] = list(self.base_ci_95)
        d["cand_ci_95"] = list(self.cand_ci_95)
        return d


@dataclass
class GateDecision:
    accepted: bool
    reasons: list[str]
    primary: RegimeStats
    secondary: Optional[RegimeStats] = None
    anchor_delta_pct: Optional[float] = None
    composite_score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "accepted": self.accepted,
            "reasons": list(self.reasons),
            "primary": self.primary.to_dict(),
            "secondary": self.secondary.to_dict() if self.secondary is not None else None,
            "anchor_delta_pct": self.anchor_delta_pct,
            "composite_score": round(self.composite_score, 4),
        }


def compute_regime_stats(
    name: str,
    base_outcomes: Mapping[str, bool],
    cand_outcomes: Mapping[str, bool],
) -> RegimeStats:
    tab = paired_contingency(base_outcomes, cand_outcomes)
    n = tab["n"]
    if n == 0:
        raise ValueError(f"Regime {name!r} has zero shared problem IDs between baseline and candidate.")
    bp = tab["baseline_passed"]
    cp = tab["treatment_passed"]
    blo, bhi = wilson_ci_95(bp, n)
    clo, chi = wilson_ci_95(cp, n)
    p_val = mcnemar_exact_p(tab["n01"], tab["n10"])
    return RegimeStats(
        name=name,
        n=n,
        base_passed=bp,
        cand_passed=cp,
        base_pct=round(100.0 * bp / n, 2),
        cand_pct=round(100.0 * cp / n, 2),
        delta_pct=round(100.0 * (cp - bp) / n, 2),
        base_ci_95=(round(100.0 * blo, 2), round(100.0 * bhi, 2)),
        cand_ci_95=(round(100.0 * clo, 2), round(100.0 * chi, 2)),
        n11=tab["n11"],
        n01_fixed=tab["n01"],
        n10_broken=tab["n10"],
        n00=tab["n00"],
        mcnemar_exact_p=round(p_val, 6),
    )


def evaluate_promotion_gate(
    *,
    base_primary: Mapping[str, bool],
    cand_primary: Mapping[str, bool],
    base_secondary: Optional[Mapping[str, bool]] = None,
    cand_secondary: Optional[Mapping[str, bool]] = None,
    base_anchor_pct: Optional[float] = None,
    cand_anchor_pct: Optional[float] = None,
    config: Optional[GateConfig] = None,
    primary_name: str = "primary",
    secondary_name: str = "secondary",
) -> GateDecision:
    """Statistically gate a candidate change using exact paired McNemar & non-regression rules."""
    cfg = config or GateConfig()
    p_stats = compute_regime_stats(primary_name, base_primary, cand_primary)
    s_stats: Optional[RegimeStats] = None
    if base_secondary is not None and cand_secondary is not None:
        s_stats = compute_regime_stats(secondary_name, base_secondary, cand_secondary)

    reasons: list[str] = []
    accepted = True

    p_net = p_stats.n01_fixed - p_stats.n10_broken
    if p_net < cfg.min_primary_net_gain:
        accepted = False
        reasons.append(
            f"{primary_name} net gain {p_net:+d} < required {cfg.min_primary_net_gain:+d} "
            f"(+{p_stats.n01_fixed}/-{p_stats.n10_broken})"
        )
    if p_stats.n10_broken > cfg.max_primary_regressions:
        accepted = False
        reasons.append(
            f"{primary_name} regressions {p_stats.n10_broken} > max {cfg.max_primary_regressions}"
        )
    if cfg.require_significant_or_zero_regressions:
        if p_stats.n10_broken > 0 and p_stats.mcnemar_exact_p > cfg.alpha:
            accepted = False
            reasons.append(
                f"{primary_name} gain not statistically significant "
                f"(p={p_stats.mcnemar_exact_p:.4f} > {cfg.alpha}) with {p_stats.n10_broken} regression(s)"
            )

    if s_stats is not None:
        s_net = s_stats.n01_fixed - s_stats.n10_broken
        if s_net < cfg.min_secondary_net_gain:
            accepted = False
            reasons.append(
                f"{secondary_name} regressed ({s_net:+d} < min {cfg.min_secondary_net_gain:+d}, "
                f"+{s_stats.n01_fixed}/-{s_stats.n10_broken})"
            )
        if s_stats.n10_broken > cfg.max_secondary_regressions:
            accepted = False
            reasons.append(
                f"{secondary_name} regressions {s_stats.n10_broken} > max {cfg.max_secondary_regressions}"
            )

    anchor_delta: Optional[float] = None
    if base_anchor_pct is not None and cand_anchor_pct is not None:
        anchor_delta = round(float(cand_anchor_pct) - float(base_anchor_pct), 2)
        if anchor_delta < -abs(cfg.max_anchor_drop_pct):
            accepted = False
            reasons.append(
                f"anchor benchmark dropped {anchor_delta:+.2f} pp (limit -{abs(cfg.max_anchor_drop_pct):.2f} pp)"
            )

    composite = p_stats.delta_pct - 2.0 * (100.0 * p_stats.n10_broken / p_stats.n)
    if s_stats is not None:
        composite += 0.75 * s_stats.delta_pct - 2.5 * (100.0 * s_stats.n10_broken / s_stats.n)
    if anchor_delta is not None and anchor_delta < 0:
        composite += anchor_delta

    if accepted:
        note = (
            f"ACCEPTED: {primary_name} {p_stats.base_pct:.1f}%->{p_stats.cand_pct:.1f}% "
            f"(+{p_stats.n01_fixed}/-{p_stats.n10_broken}, p={p_stats.mcnemar_exact_p:.4f})"
        )
        if s_stats is not None:
            note += (
                f" | {secondary_name} {s_stats.base_pct:.1f}%->{s_stats.cand_pct:.1f}% "
                f"(+{s_stats.n01_fixed}/-{s_stats.n10_broken})"
            )
        reasons.append(note)

    return GateDecision(
        accepted=accepted,
        reasons=reasons,
        primary=p_stats,
        secondary=s_stats,
        anchor_delta_pct=anchor_delta,
        composite_score=round(composite, 4),
    )


def load_outcomes_json(path: Path, arm: Optional[str] = None) -> dict[str, bool]:
    """Load ``{problem_id: passed_bool}`` from ApexSwarm or generic eval JSON files."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    if isinstance(data, list):
        rows = data
    elif isinstance(data, dict):
        results = data.get("results", data.get("tasks", data.get("problems")))
        if isinstance(results, dict):
            if arm is not None:
                if arm not in results:
                    raise ValueError(f"Arm {arm!r} not in {sorted(results.keys())}")
                rows = list(results[arm])
            elif len(results) == 1:
                rows = list(next(iter(results.values())))
            else:
                if all(isinstance(v, (bool, dict)) for v in results.values()):
                    return {
                        str(k): (
                            bool(v)
                            if isinstance(v, bool)
                            else bool(v.get("passed", v.get("correct", v.get("ok", False))))
                        )
                        for k, v in results.items()
                    }
                raise ValueError(f"Multi-arm JSON requires --arm (available: {sorted(results.keys())})")
        elif isinstance(results, list):
            rows = [r for r in results if arm is None or r.get("arm") == arm]
        elif all(isinstance(v, bool) for v in data.values()):
            return {str(k): bool(v) for k, v in data.items()}
        else:
            raise ValueError(f"Unrecognized eval JSON structure in {path}")

    out: dict[str, bool] = {}
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        pid = row.get("pid", row.get("id", row.get("task_id", row.get("name", str(idx)))))
        passed = row.get("passed", row.get("correct", row.get("ok", False)))
        if not isinstance(passed, bool) and "score" in row:
            passed = float(row["score"]) >= 1.0
        out[str(pid)] = bool(passed)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Paired McNemar + Wilson CI promotion gate for ApexSwarm evals.")
    parser.add_argument("--base", type=Path, required=True, help="Baseline eval JSON path")
    parser.add_argument("--cand", type=Path, required=True, help="Candidate eval JSON path")
    parser.add_argument("--base-arm", default=None, help="Optional arm name in baseline JSON")
    parser.add_argument("--cand-arm", default=None, help="Optional arm name in candidate JSON")
    parser.add_argument("--alpha", type=float, default=0.05)
    parser.add_argument("--min-net", type=int, default=1)
    parser.add_argument("--max-regressions", type=int, default=1)
    parser.add_argument("--json", action="store_true", help="Output JSON decision")
    args = parser.parse_args(argv)

    base_map = load_outcomes_json(args.base, arm=args.base_arm)
    cand_map = load_outcomes_json(args.cand, arm=args.cand_arm)
    decision = evaluate_promotion_gate(
        base_primary=base_map,
        cand_primary=cand_map,
        config=GateConfig(
            min_primary_net_gain=args.min_net,
            max_primary_regressions=args.max_regressions,
            alpha=args.alpha,
        ),
    )
    if args.json:
        print(json.dumps(decision.to_dict(), indent=2))
    else:
        p = decision.primary
        verdict = "ACCEPT" if decision.accepted else "REJECT"
        print(
            f"[{verdict}] "
            f"base={p.base_passed}/{p.n} ({p.base_pct:.1f}% {p.base_ci_95}) -> "
            f"cand={p.cand_passed}/{p.n} ({p.cand_pct:.1f}% {p.cand_ci_95}) "
            f"| +{p.n01_fixed}/-{p.n10_broken} | McNemar p={p.mcnemar_exact_p:.4f}"
        )
        for r in decision.reasons:
            print(f"  - {r}")
    return 0 if decision.accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
