#!/usr/bin/env python3
"""IALocal Logic & Programming LLM Evaluation Catalog (v2-hard · Frontier-Hard).

Fast, deterministic, anti-contamination & anti-saturation benchmark suite
designed to catalog local and remote OpenAI-compatible LLMs on BOTH
Intelligence (Logic + Hard Programming) and Speed (decode tok/s, wall tok/s,
TTFT, total runtime).

- 24 hard tasks across 6 pillars (100 points total):
  A. Hard Deductive & Formal Logic (16 pts)
  B. Hard Algorithms & Data Structures (24 pts)
  C. Surgical Bug Hunting & Code Repair (18 pts)
  D. Multi-Constraint Software Engineering (Python + Node.js) (16 pts)
  E. Mathematical & Continuous-Collision Geometry (12 pts)
  F. Agentic Patching (No-Hints), Trace Correlation, DAG & ~9K Multi-Hop Needle (14 pts)

- Typical runtime:
  * ~45-110s on Ultrafast models (Clover Turbo / 250+ tok/s)
  * ~8-22 min on slower heavy/reasoning models (30-80 tok/s)
  * Always comfortably under the 20-30 min budget (`--profile quick` runs 12 tasks).

- Persistent comparative catalog:
  output/llm_eval_catalog/catalog.json
  output/llm_eval_catalog/leaderboard.md
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from datetime import datetime
import json
import math
import os
from pathlib import Path
import re
import statistics
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable
import urllib.error
import urllib.request

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from forge_common_tools import (  # noqa: E402
    DEFAULT_ENDPOINT,
    apply_search_replace_blocks,
    normalize_chat_url,
    resolve_node_bin,
    strip_thinking_tags,
)

SUITE_VERSION = "v2-hard"

PILLAR_META: dict[str, dict[str, Any]] = {
    "logic": {"code": "A", "name": "Lógica Deductiva y Formal", "max_pts": 16.0},
    "algo": {"code": "B", "name": "Algoritmos y Estructuras", "max_pts": 24.0},
    "debug": {"code": "C", "name": "Depuración Quirúrgica", "max_pts": 18.0},
    "swe": {"code": "D", "name": "Ingeniería y Specs (Py/JS)", "max_pts": 16.0},
    "math": {"code": "E", "name": "Matemática y Geometría", "max_pts": 12.0},
    "agentic": {"code": "F", "name": "Agéntico, Patches y Contexto", "max_pts": 14.0},
}


@dataclass(frozen=True)
class EvalTask:
    task_id: str
    pillar: str
    title: str
    weight: float
    quick: bool
    system_prompt: str
    user_prompt: str
    grader: Callable[[str], tuple[float, str]]
    max_tokens_no_think: int = 4096
    max_tokens_think: int = 6144


# ---------------------------------------------------------------------------
# Extraction & Sandboxed Execution Helpers
# ---------------------------------------------------------------------------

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
    # Handle truncated unclosed code fence gracefully
    unclosed = re.search(rf"```(?:{lang_alts}|[a-zA-Z0-9_-]*)\s*\n(.*)$", clean, flags=re.DOTALL | re.IGNORECASE)
    if unclosed:
        return unclosed.group(1).strip()
    return clean


def _check_python_forbidden_calls(code: str, forbidden: set[str]) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"SyntaxError: {exc}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Name) and fn.id in forbidden:
                return f"Forbidden call detected: {fn.id}()"
            if isinstance(fn, ast.Attribute) and fn.attr in (forbidden - {"compile"}):
                return f"Forbidden attribute call detected: .{fn.attr}()"
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names = [a.name for a in node.names]
            mod = getattr(node, "module", "") or ""
            if mod in {"ast", "subprocess", "os"} and "eval" in forbidden:
                return f"Forbidden import for parser task: {mod}"
            for n in names:
                if n in {"ast", "subprocess"} and "eval" in forbidden:
                    return f"Forbidden import for parser task: {n}"
    return None


def run_python_harness(
    solution_code: str,
    harness_code: str,
    *,
    timeout: float = 8.0,
    forbidden_calls: set[str] | None = None,
    runner=None,
) -> tuple[float, str]:
    """Execute solution + harness in isolated Python subprocess; expects JSON on last line."""
    code = extract_code_block(solution_code, "python")
    if not code:
        return 0.0, "Empty code response"
    try:
        ast.parse(code)
    except SyntaxError as exc:
        return 0.0, f"Python SyntaxError: {exc.msg} (line {exc.lineno})"

    if forbidden_calls:
        bad = _check_python_forbidden_calls(code, forbidden_calls)
        if bad:
            return 0.0, bad

    future_prefix = "" if "from __future__ import annotations" in code else "from __future__ import annotations\n"
    full_src = future_prefix + code + "\n\n# === HARNESS ===\n" + harness_code + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as tf:
        tf.write(full_src)
        tmp_path = Path(tf.name)
    try:
        proc = (runner or subprocess.run)(
            [sys.executable, "-I", str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 0.0, f"Timeout (>{timeout:.1f}s) — likely suboptimal complexity or infinite loop"
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("EVAL_RESULT "):
            try:
                payload = json.loads(ln[len("EVAL_RESULT "):])
                passed = int(payload.get("passed", 0))
                total = max(1, int(payload.get("total", 1)))
                detail = str(payload.get("detail", f"{passed}/{total} tests passed"))
                return max(0.0, min(1.0, passed / total)), detail
            except Exception:
                pass
    err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
    return 0.0, f"Runtime failure: {err[-260:]}"


def run_node_harness(solution_code: str, harness_js: str, *, timeout: float = 8.0, runner=None) -> tuple[float, str]:
    """Execute JS solution + harness in isolated Node.js subprocess."""
    node_bin = resolve_node_bin()
    if not node_bin:
        return 0.0, "Node.js binary not found"
    code = extract_code_block(solution_code, "js")
    if not code:
        return 0.0, "Empty JS response"
    normalized = re.sub(r"^\s*export\s+default\s+", "", code, flags=re.MULTILINE)
    normalized = re.sub(r"^\s*export\s+(?=(?:class|function|const|let|var)\b)", "", normalized, flags=re.MULTILINE)
    full_src = normalized + "\n\n// === HARNESS ===\n" + harness_js + "\n"
    with tempfile.NamedTemporaryFile("w", suffix=".cjs", delete=False, encoding="utf-8") as tf:
        tf.write(full_src)
        tmp_path = Path(tf.name)
    try:
        proc = (runner or subprocess.run)(
            [node_bin, str(tmp_path)],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return 0.0, f"Node timeout (>{timeout:.1f}s)"
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass

    lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
    for ln in reversed(lines):
        if ln.startswith("EVAL_RESULT "):
            try:
                payload = json.loads(ln[len("EVAL_RESULT "):])
                passed = int(payload.get("passed", 0))
                total = max(1, int(payload.get("total", 1)))
                detail = str(payload.get("detail", f"{passed}/{total} tests passed"))
                return max(0.0, min(1.0, passed / total)), detail
            except Exception:
                pass
    err = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()
    return 0.0, f"Node failure: {err[-260:]}"


_COMMON_PY_HARNESS_FOOTER = """
import json as _json
_passed = 0
_failed = []
for _name, _fn in _TESTS:
    try:
        _fn()
        _passed += 1
    except Exception as _exc:
        _failed.append(f"{_name}: {type(_exc).__name__}: {_exc}")
_detail = f"{_passed}/{len(_TESTS)} passed" + ("" if not _failed else " | " + "; ".join(_failed[:3]))
print("EVAL_RESULT " + _json.dumps({"passed": _passed, "total": len(_TESTS), "detail": _detail}))
"""


# ---------------------------------------------------------------------------
# PILLAR A: Hard Deductive & Formal Logic (4 tasks, 16 pts)
# ---------------------------------------------------------------------------

def _grade_l1(resp: str) -> tuple[float, str]:
    obj = extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    expected = {
        "1": {"server": "Vega", "language": "Zig", "port": 8010},
        "2": {"server": "Orion", "language": "Rust", "port": 8040},
        "3": {"server": "Sirius", "language": "Go", "port": 8020},
        "4": {"server": "Lyra", "language": "Python", "port": 8060},
        "5": {"server": "Altair", "language": "Cpp", "port": 8030},
        "6": {"server": "Rigel", "language": "Java", "port": 8050},
    }
    racks = obj.get("racks") if isinstance(obj.get("racks"), dict) else obj
    hits = 0
    total = 18
    for rk, exp in expected.items():
        row = racks.get(rk) or racks.get(f"rack_{rk}") or racks.get(f"Rack {rk}")
        if not isinstance(row, dict):
            continue
        if str(row.get("server", "")).strip().lower() == exp["server"].lower():
            hits += 1
        lang_val = str(row.get("language", "")).strip().lower().replace("c++", "cpp")
        if lang_val == exp["language"].lower():
            hits += 1
        try:
            if int(row.get("port", -1)) == exp["port"]:
                hits += 1
        except Exception:
            pass
    frac = 1.0 if hits == total else (hits / total) * 0.75
    return frac, f"{hits}/{total} rack attributes exact"


def _grade_l2(resp: str) -> tuple[float, str]:
    obj = extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    expected = {"A": "knave", "B": "knight", "C": "spy", "D": "knight", "E": "knave"}
    hits = 0
    for k, exp in expected.items():
        val = obj.get(k, obj.get(k.lower()))
        norm = str(val or "").strip().lower()
        if norm in {"caballero", "truth"}:
            norm = "knight"
        elif norm in {"bribón", "bribon", "liar"}:
            norm = "knave"
        elif norm in {"espía", "espia"}:
            norm = "spy"
        if norm == exp:
            hits += 1
    return (1.0 if hits == 5 else (hits / 10.0)), f"{hits}/5 agents exact (A=knave, B=knight, C=spy, D=knight, E=knave)"


def _grade_l3(resp: str) -> tuple[float, str]:
    obj = extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    expected = {"R0": -85, "R1": -140, "R2": -134, "R3": 11}
    hits = 0
    for k, exp in expected.items():
        try:
            if int(obj.get(k, obj.get(k.lower(), 999999))) == exp:
                hits += 1
        except Exception:
            pass
    return hits / 4.0, f"{hits}/4 registers exact (R0=-85, R1=-140, R2=-134, R3=11)"


def _grade_l4(resp: str) -> tuple[float, str]:
    obj = extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    hits = 0
    # q1: Smullyan: You ask one islander (knight or knave) "Would you say that X is a knight?" -> YES iff X is knight! Option "A"
    if str(obj.get("q1", "")).strip().upper() == "A":
        hits += 1
    # q2: Exact count of satisfying assignments of (A v ~B) & (B v C) & (~C v D) & (~A v ~D) & (A v C) = 2
    try:
        if int(obj.get("q2", -1)) == 2:
            hits += 1
    except Exception:
        pass
    # q3: 2x2 zero-sum game [[5,1],[2,7]]: Row player's optimal probability p for Row 1 = 5/9
    q3 = str(obj.get("q3", "")).strip().replace(" ", "")
    q3_ok = q3 in {"5/9"}
    if not q3_ok:
        try:
            q3_ok = abs(float(q3) - (5.0 / 9.0)) < 1e-4
        except Exception:
            q3_ok = False
    if q3_ok:
        hits += 1
    # q4: Expected number of fair coin flips to first observe pattern "HTH" = 10
    try:
        if int(obj.get("q4", -1)) == 10:
            hits += 1
    except Exception:
        pass
    # q5: Bayes urns: P(U1)=2/5 (3R,2B), P(U2)=3/5 (1R,4B), 2 draws WITH replacement both Red -> P(U1 | RR) = 6/7
    q5 = str(obj.get("q5", "")).strip().replace(" ", "")
    q5_ok = q5 in {"6/7"}
    if not q5_ok:
        try:
            q5_ok = abs(float(q5) - (6.0 / 7.0)) < 1e-4
        except Exception:
            q5_ok = False
    if q5_ok:
        hits += 1
    return hits / 5.0, f"{hits}/5 hard logic/game-theory/prob items exact"


# ---------------------------------------------------------------------------
# PILLAR B: Hard Algorithms & Data Structures (5 tasks, 24 pts)
# ---------------------------------------------------------------------------

_HARNESS_A1 = """
def _brute_k(intervals, gap, k):
    n = len(intervals)
    best = 0
    for mask in range(1 << n):
        if mask.bit_count() > k:
            continue
        chosen = [intervals[i] for i in range(n) if (mask >> i) & 1]
        chosen.sort()
        ok = True
        for i in range(len(chosen) - 1):
            if chosen[i][1] + gap > chosen[i + 1][0]:
                ok = False
                break
        if ok:
            best = max(best, sum(x[2] for x in chosen))
    return best

def t_empty_and_k0():
    assert max_interval_value_k([], 2, 3) == 0
    assert max_interval_value_k([(1, 5, 10)], 0, 0) == 0

def t_k_cap():
    ivs = [(0, 2, 5), (3, 5, 6), (6, 8, 7), (9, 11, 8)]
    assert max_interval_value_k(ivs, 1, 2) == 15
    assert max_interval_value_k(ivs, 1, 1) == 8

def t_gap_and_negatives():
    assert max_interval_value_k([(0, 3, 5), (5, 8, 7), (10, 12, -4)], 2, 3) == 12
    assert max_interval_value_k([(0, 3, 5), (4, 8, 7)], 2, 2) == 7

def t_random_vs_brute():
    import random
    rng = random.Random(101)
    for _ in range(25):
        n = rng.randint(1, 10)
        gap = rng.randint(0, 4)
        k = rng.randint(1, 5)
        ivs = []
        for _ in range(n):
            s = rng.randint(0, 15)
            e = s + rng.randint(1, 6)
            v = rng.randint(-3, 20)
            ivs.append((s, e, v))
        assert max_interval_value_k(ivs, gap, k) == _brute_k(ivs, gap, k)

def t_perf_350_k12():
    import time
    ivs = [(i * 3, i * 3 + 5, (i % 11) + 1) for i in range(350)]
    t0 = time.perf_counter()
    ans = max_interval_value_k(ivs, 2, 12)
    dt = time.perf_counter() - t0
    assert ans > 0 and dt < 0.8, f"Slow or invalid: ans={ans}, dt={dt:.3f}s"

_TESTS = [
    ("empty_k0", t_empty_and_k0),
    ("k_cap", t_k_cap),
    ("gap_negatives", t_gap_and_negatives),
    ("random_25_vs_brute", t_random_vs_brute),
    ("perf_350_k12", t_perf_350_k12),
]
""" + _COMMON_PY_HARNESS_FOOTER

_HARNESS_A2 = """
def t_mud_weight_beats_bfs():
    # Direct path through 2 mud cells: 3 + 3 + 1 = 7
    # Longer path through open cells: 5 steps of cost 1 = 5
    g = [
        "S~~E",
        "....",
        "....",
    ]
    # S(0,0)->(1,0)=1->(1,1)=2->(1,2)=3->(1,3)=4->(0,3)E=5
    assert min_cost_weighted_maze(g) == 5

def t_conveyor_forced_move():
    # Stepping onto '>' forces moving right ONLY (cannot go up/down/left from '>')
    g = [
        "S>.E",
        "#.^.",
        "#...",
    ]
    # S(0,0)->(0,1)'>' (cost 1) -> forced right (0,2)'.' (cost 1) -> (0,3)'E' (cost 1) = 3
    assert min_cost_weighted_maze(g) == 3

def t_conveyor_trap_avoided():
    # Upper row has '<' which bounces you back left; must go around bottom
    g = [
        "S<E",
        "...",
    ]
    # S(0,0)->(1,0)->(1,1)->(1,2)->(0,2)E = 4
    assert min_cost_weighted_maze(g) == 4

def t_locked_key_and_portal():
    g = [
        "S.a1#",
        "####.",
        "1A~E#",
    ]
    # S(0,0)->(0,1)=1->(0,2)a=2->(0,3)1=3 --portal cost 2--> (2,0)1=5 -> (2,1)A=6 -> (2,2)~(cost 3)=9 -> (2,3)E=10
    assert min_cost_weighted_maze(g) == 10

def t_unreachable_conveyor_wall():
    g = [
        "S>#E",
    ]
    assert min_cost_weighted_maze(g) == -1

def t_portal_to_mud_choice():
    g = [
        "S1~~E",
        "###1#",
    ]
    # Direct: S->1(1)->~(4)->~(7)->E(8)
    # Via portal: S->(0,1)1(1) --warp(2)--> (1,3)1(3) -> (0,3)~(cost 3 -> 6) -> E(7)
    assert min_cost_weighted_maze(g) == 7

_TESTS = [
    ("mud_beats_bfs", t_mud_weight_beats_bfs),
    ("conveyor_forced", t_conveyor_forced_move),
    ("conveyor_trap", t_conveyor_trap_avoided),
    ("key_portal_mud", t_locked_key_and_portal),
    ("unreachable", t_unreachable_conveyor_wall),
    ("portal_choice", t_portal_to_mud_choice),
]
""" + _COMMON_PY_HARNESS_FOOTER

_HARNESS_A3 = """
def t_precedence_and_power():
    assert abs(eval_expr("2 ^ 3 ^ 2", {}) - 512) < 1e-9
    assert abs(eval_expr("-2 ^ 2 + 10", {}) - 6) < 1e-9
    assert abs(eval_expr("-(3 + 2) * -4", {}) - 20) < 1e-9

def t_short_circuit_ternary():
    # MUST NOT evaluate untaken branch (1 / 0)!
    assert abs(eval_expr("0 ? (1 / 0) : 42", {}) - 42) < 1e-9
    assert abs(eval_expr("1 ? 99 : (1 / 0)", {}) - 99) < 1e-9
    assert abs(eval_expr("x > 0 ? (y == 0 ? 7 : 10 / y) : (1 / 0)", {"x": 1, "y": 0}) - 7) < 1e-9

def t_builtin_funcs():
    assert abs(eval_expr("max(3, min(10, abs(-7))) + 2", {}) - 9) < 1e-9
    assert abs(eval_expr("min(a + b, max(c, -d))", {"a": 2, "b": 5, "c": 4, "d": -6}) - 6) < 1e-9

def t_nested_ternary_and_cmp():
    assert abs(eval_expr("a > 5 ? 1 : b < 3 ? 2 : 3", {"a": 1, "b": 2}) - 2) < 1e-9
    assert abs(eval_expr("17 // 5 + 17 % 5", {}) - 5) < 1e-9

def t_errors():
    for bad in ("2 + * 3", "unknown_fn(1)", "10 / (2 - 2)", "min(1)"):
        try:
            eval_expr(bad, {})
            assert False, f"Expected error for {bad}"
        except (ValueError, ZeroDivisionError):
            pass

_TESTS = [
    ("precedence_power", t_precedence_and_power),
    ("short_circuit_ternary", t_short_circuit_ternary),
    ("builtin_funcs", t_builtin_funcs),
    ("nested_ternary_cmp", t_nested_ternary_and_cmp),
    ("errors", t_errors),
]
""" + _COMMON_PY_HARNESS_FOOTER

_HARNESS_A4 = """
class FakeClock:
    def __init__(self): self.t = 0.0
    def __call__(self): return self.t
    def advance(self, dt): self.t += dt

def t_lfu_evicts_lowest_freq():
    clk = FakeClock()
    c = LFUTTLCache(2, clock=clk)
    c.put("a", 1, ttl=50)
    c.put("b", 2, ttl=50)
    c.get("a")  # freq(a)=2, freq(b)=1
    c.put("c", 3, ttl=50)  # evicts b (freq 1), NOT a
    assert c.get("b") is None
    assert c.get("a") == 1 and c.get("c") == 3

def t_lfu_lru_tiebreak():
    clk = FakeClock()
    c = LFUTTLCache(2, clock=clk)
    c.put("a", 1, ttl=50)
    c.put("b", 2, ttl=50)
    c.get("a")  # freq(a)=2
    c.get("b")  # freq(b)=2, b is MORE recent than a
    c.put("c", 3, ttl=50)  # tie freq=2 -> evicts a (LRU)
    assert c.get("a") is None
    assert c.get("b") == 2 and c.get("c") == 3

def t_ttl_purged_before_lfu():
    clk = FakeClock()
    c = LFUTTLCache(2, clock=clk)
    c.put("a", 1, ttl=5)
    c.put("b", 2, ttl=50)
    c.get("a"); c.get("a")  # a has high freq=3 but expires at t=5!
    clk.advance(6)
    c.put("c", 3, ttl=50)   # a expired -> must purge a, NOT evict b!
    assert c.get("a") is None
    assert c.get("b") == 2 and c.get("c") == 3
    assert c.size() == 2

def t_overwrite_increments_freq_and_refreshes_ttl():
    clk = FakeClock()
    c = LFUTTLCache(2, clock=clk)
    c.put("a", 1, ttl=5)
    c.put("b", 2, ttl=50)
    clk.advance(3)
    c.put("a", 10, ttl=50)  # overwrite updates value, refreshes TTL, increments freq(a)=2
    c.put("c", 3, ttl=50)   # b has freq=1 < freq(a)=2 -> evicts b
    assert c.get("a") == 10
    assert c.get("b") is None
    assert c.get("c") == 3

def t_perf_10k():
    import time
    clk = FakeClock()
    c = LFUTTLCache(400, clock=clk)
    t0 = time.perf_counter()
    for i in range(10000):
        c.put(f"k{i % 600}", i, ttl=120)
        if i % 2 == 0:
            c.get(f"k{(i - 5) % 600}")
        if i % 100 == 0:
            clk.advance(1)
    dt = time.perf_counter() - t0
    assert dt < 0.8, f"Too slow: {dt:.3f}s"

_TESTS = [
    ("lfu_lowest_freq", t_lfu_evicts_lowest_freq),
    ("lfu_lru_tiebreak", t_lfu_lru_tiebreak),
    ("ttl_before_lfu", t_ttl_purged_before_lfu),
    ("overwrite_refreshes", t_overwrite_increments_freq_and_refreshes_ttl),
    ("perf_10k", t_perf_10k),
]
""" + _COMMON_PY_HARNESS_FOOTER

_HARNESS_A5 = """
def t_diamond_full_fields():
    tasks = {
        "A": (3, []),
        "B": (4, ["A"]),
        "C": (2, ["A"]),
        "D": (5, ["B", "C"]),
    }
    res = critical_path_schedule(tasks)
    assert res["makespan"] == 12
    assert res["earliest_start"] == {"A": 0, "B": 3, "C": 3, "D": 7}
    assert res["earliest_finish"] == {"A": 3, "B": 7, "C": 5, "D": 12}
    assert res["latest_finish"] == {"A": 3, "B": 7, "C": 7, "D": 12}
    assert res["slack"] == {"A": 0, "B": 0, "C": 2, "D": 0}
    assert set(res["critical_tasks"]) == {"A", "B", "D"}

def t_disconnected_and_zero():
    tasks = {"M": (0, []), "X": (5, ["M"]), "Y": (8, [])}
    res = critical_path_schedule(tasks)
    assert res["makespan"] == 8
    assert res["slack"] == {"M": 3, "X": 3, "Y": 0}

def t_missing_dep_raises():
    try:
        critical_path_schedule({"A": (2, ["GHOST"])})
        assert False, "Expected ValueError or KeyError on missing dep"
    except (ValueError, KeyError):
        pass

def t_cycle_raises():
    for g in ({"A": (2, ["B"]), "B": (3, ["A"])}, {"A": (1, ["A"])}):
        try:
            critical_path_schedule(g)
            assert False, "Expected ValueError on cycle"
        except ValueError:
            pass

def t_empty():
    res = critical_path_schedule({})
    assert res["makespan"] == 0 and res["critical_tasks"] == []

_TESTS = [
    ("diamond_full", t_diamond_full_fields),
    ("disconnected_zero", t_disconnected_and_zero),
    ("missing_dep", t_missing_dep_raises),
    ("cycle", t_cycle_raises),
    ("empty", t_empty),
]
""" + _COMMON_PY_HARNESS_FOOTER


# ---------------------------------------------------------------------------
# PILLAR C: Surgical Bug Hunting & Code Repair (4 tasks, 18 pts)
# ---------------------------------------------------------------------------

_HARNESS_B1 = """
def t_search_dups():
    assert search_rotated([2,5,6,0,0,1,2], 0) is True
    assert search_rotated([2,5,6,0,0,1,2], 3) is False
    assert search_rotated([1,0,1,1,1], 0) is True
    assert search_rotated([1,1,1,1,1,1,2,1,1], 2) is True
    assert search_rotated([], 1) is False

def t_find_min_dups():
    assert find_min_rotated([4,5,6,7,0,1,2]) == 0
    assert find_min_rotated([2,2,2,0,1]) == 0
    assert find_min_rotated([10,1,10,10,10]) == 1
    assert find_min_rotated([3,3,1,3]) == 1
    assert find_min_rotated([7]) == 7

def t_bounds():
    arr = [1,2,2,2,5,9]
    assert lower_bound(arr, 2) == 1
    assert upper_bound(arr, 2) == 4
    assert lower_bound(arr, 0) == 0 and upper_bound(arr, 0) == 0
    assert lower_bound(arr, 10) == 6 and upper_bound(arr, 10) == 6
    assert lower_bound([], 3) == 0 and upper_bound([], 3) == 0

_TESTS = [
    ("search_dups", t_search_dups),
    ("find_min_dups", t_find_min_dups),
    ("bounds", t_bounds),
]
""" + _COMMON_PY_HARNESS_FOOTER

_HARNESS_B2 = """
def t_basic_and_wait():
    tb = TokenBucket(rate=2.0, capacity=5.0, start_time=10.0)
    assert tb.consume(5.0, now=10.0) is True
    assert abs(tb.time_until_available(3.0, now=10.0) - 1.5) < 1e-9
    assert tb.consume(3.0, now=11.0) is False
    assert abs(tb.time_until_available(3.0, now=11.0) - 0.5) < 1e-9
    assert tb.consume(3.0, now=11.5) is True

def t_impossible_wait_returns_none():
    tb = TokenBucket(rate=2.0, capacity=5.0, start_time=0.0)
    assert tb.time_until_available(6.0, now=0.0) is None
    assert tb.consume(6.0, now=0.0) is False

def t_clock_skew_and_cap():
    tb = TokenBucket(rate=10.0, capacity=5.0, start_time=50.0)
    assert tb.consume(3.0, now=50.0) is True
    assert tb.consume(2.0, now=40.0) is True  # skew backwards must not lose tokens
    assert tb.consume(0.1, now=40.0) is False
    assert tb.consume(5.0, now=200.0) is True  # capped at 5
    assert tb.consume(0.1, now=200.0) is False

def t_negative_raises():
    tb = TokenBucket(rate=1.0, capacity=3.0, start_time=0.0)
    for fn in (lambda: tb.consume(-1.0, 0.0), lambda: tb.time_until_available(-1.0, 0.0)):
        try:
            fn()
            assert False, "Expected ValueError"
        except ValueError:
            pass

_TESTS = [
    ("basic_and_wait", t_basic_and_wait),
    ("impossible_wait", t_impossible_wait_returns_none),
    ("clock_skew_cap", t_clock_skew_and_cap),
    ("negative_raises", t_negative_raises),
]
""" + _COMMON_PY_HARNESS_FOOTER

_HARNESS_B3 = """
def t_valid_rfc4180():
    s = 'name,note\\n"Doe, John","He said ""hi""!"\\n1,"line1\\nline2"\\r\\na,b,\\r\\n'
    assert parse_csv(s) == [
        ["name", "note"],
        ["Doe, John", 'He said "hi"!'],
        ["1", "line1\\nline2"],
        ["a", "b", ""],
    ]

def t_empty():
    assert parse_csv("") == []

def t_unclosed_quote_raises():
    try:
        parse_csv('a,"unclosed')
        assert False, "Expected ValueError on unclosed quote"
    except ValueError:
        pass

def t_stray_quote_in_unquoted_raises():
    try:
        parse_csv('a,b"c,d')
        assert False, "Expected ValueError on stray quote"
    except ValueError:
        pass

def t_garbage_after_closing_quote_raises():
    try:
        parse_csv('"abc"x,2')
        assert False, "Expected ValueError on trailing char after quote"
    except ValueError:
        pass

_TESTS = [
    ("valid_rfc4180", t_valid_rfc4180),
    ("empty", t_empty),
    ("unclosed_quote", t_unclosed_quote_raises),
    ("stray_quote", t_stray_quote_in_unquoted_raises),
    ("garbage_after_quote", t_garbage_after_closing_quote_raises),
]
""" + _COMMON_PY_HARNESS_FOOTER

_HARNESS_B4 = """
import json

def t_shared_dag():
    leaf = {"v": 42}
    root = {"x": leaf, "y": leaf}
    out = sanitize_graph(root)
    assert out == {"x": {"v": 42}, "y": {"v": 42}}
    json.dumps(out)

def t_root_and_nested_pointer():
    root = {"child": {"name": "c"}}
    root["self"] = root
    root["child"]["loop"] = root["child"]
    out = sanitize_graph(root)
    assert out["self"] == {"$cycle": "#"}
    assert out["child"]["loop"] == {"$cycle": "#/child"}
    json.dumps(out)

def t_list_index_pointer():
    a = [10, {"nested": None}]
    a[1]["nested"] = a
    out = sanitize_graph(a)
    assert out[1]["nested"] == {"$cycle": "#"}
    b = {"arr": [{"back": None}]}
    b["arr"][0]["back"] = b["arr"][0]
    out2 = sanitize_graph(b)
    assert out2["arr"][0]["back"] == {"$cycle": "#/arr/0"}
    json.dumps(out2)

def t_sets_and_tuples():
    out = sanitize_graph({"t": (3, 1), "s": {2, 1}})
    assert out == {"t": [3, 1], "s": [1, 2]}

_TESTS = [
    ("shared_dag", t_shared_dag),
    ("root_nested_ptr", t_root_and_nested_pointer),
    ("list_idx_ptr", t_list_index_pointer),
    ("sets_tuples", t_sets_and_tuples),
]
""" + _COMMON_PY_HARNESS_FOOTER


# ---------------------------------------------------------------------------
# PILLAR D: Multi-Constraint Software Engineering (4 tasks, 16 pts)
# ---------------------------------------------------------------------------

_HARNESS_S1 = """
_ROWS = [
    {"id": 1, "dept": "eng", "name": "Alice", "salary": 120},
    {"id": 2, "dept": "eng", "name": "Bob", "salary": 100},
    {"id": 3, "dept": "sales", "name": "Anna", "salary": 110},
    {"id": 4, "dept": "sales", "name": "Dave", "salary": 70},
    {"id": 5, "dept": "ops", "name": "Alina", "salary": 105},
]

def t_select_where_order_limit():
    out = query_rows(_ROWS, "SELECT name, salary FROM t WHERE salary >= 100 ORDER BY salary DESC LIMIT 2")
    assert out == [{"name": "Alice", "salary": 120}, {"name": "Anna", "salary": 110}]

def t_and_or_like():
    out = query_rows(_ROWS, "SELECT name FROM t WHERE dept = 'ops' OR dept = 'eng' AND name LIKE 'Al%' ORDER BY name ASC")
    assert [r["name"] for r in out] == ["Alice", "Alina"]

def t_group_avg_having():
    out = query_rows(
        _ROWS,
        "SELECT dept, COUNT(*), SUM(salary), AVG(salary) FROM t GROUP BY dept HAVING COUNT(*) >= 2 ORDER BY AVG(salary) DESC",
    )
    assert len(out) == 2
    assert out[0]["dept"] == "eng" and out[0]["COUNT(*)"] == 2 and out[0]["SUM(salary)"] == 220 and abs(out[0]["AVG(salary)"] - 110.0) < 1e-6
    assert out[1]["dept"] == "sales" and out[1]["COUNT(*)"] == 2 and out[1]["SUM(salary)"] == 180 and abs(out[1]["AVG(salary)"] - 90.0) < 1e-6

def t_having_sum_filter():
    out = query_rows(_ROWS, "SELECT dept, SUM(salary) FROM t GROUP BY dept HAVING SUM(salary) > 200")
    assert out == [{"dept": "eng", "SUM(salary)": 220}]

_TESTS = [
    ("select_where_order_limit", t_select_where_order_limit),
    ("and_or_like", t_and_or_like),
    ("group_avg_having", t_group_avg_having),
    ("having_sum", t_having_sum_filter),
]
""" + _COMMON_PY_HARNESS_FOOTER

_HARNESS_S2 = """
def t_prerelease_order_and_build():
    seq = ["1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0"]
    for i in range(len(seq) - 1):
        assert compare_semver(seq[i], seq[i + 1]) == -1
    assert compare_semver("1.2.3+b1", "1.2.3+b99") == 0

def t_or_union_ranges():
    assert satisfies("1.4.0", "^1.2.0 || >=3.0.0 <3.5.0") is True
    assert satisfies("2.1.0", "^1.2.0 || >=3.0.0 <3.5.0") is False
    assert satisfies("3.4.9", "^1.2.0 || >=3.0.0 <3.5.0") is True
    assert satisfies("3.5.0", "^1.2.0 || >=3.0.0 <3.5.0") is False

def t_npm_prerelease_opt_in():
    # Per npm SemVer: a prerelease version ONLY satisfies a comparator set if at least one comparator
    # in that AND-set has a prerelease tag AND shares the exact same (major, minor, patch) tuple!
    assert satisfies("1.3.0-alpha.1", "^1.2.3") is False
    assert satisfies("1.2.3-alpha.5", "^1.2.3-alpha.1") is True
    assert satisfies("1.2.4-alpha.1", "^1.2.3-alpha.1") is False
    assert satisfies("1.2.4", "^1.2.3-alpha.1") is True

def t_caret_zero_and_tilde():
    assert satisfies("0.2.9", "^0.2.3") is True
    assert satisfies("0.3.0", "^0.2.3") is False
    assert satisfies("0.0.3", "^0.0.3") is True
    assert satisfies("0.0.4", "^0.0.3") is False
    assert satisfies("1.2.9", "~1.2.3") is True
    assert satisfies("1.3.0", "~1.2.3") is False

_TESTS = [
    ("prerelease_order", t_prerelease_order_and_build),
    ("or_union", t_or_union_ranges),
    ("prerelease_opt_in", t_npm_prerelease_opt_in),
    ("caret_zero_tilde", t_caret_zero_and_tilde),
]
""" + _COMMON_PY_HARNESS_FOOTER

_HARNESS_S3 = """
def t_disjoint_edits_clean():
    base = ["a", "b", "c", "d", "e"]
    ours = ["A", "b", "c", "d", "e"]
    theirs = ["a", "b", "c", "d", "E"]
    merged, conflict = merge3(base, ours, theirs)
    assert conflict is False
    assert merged == ["A", "b", "c", "d", "E"]

def t_identical_concurrent_edit_no_conflict():
    base = ["a", "b", "c"]
    ours = ["a", "X", "c"]
    theirs = ["a", "X", "c"]
    merged, conflict = merge3(base, ours, theirs)
    assert conflict is False
    assert merged == ["a", "X", "c"]

def t_true_conflict_markers():
    base = ["a", "b", "c"]
    ours = ["a", "OURS_B", "c"]
    theirs = ["a", "THEIRS_B", "c"]
    merged, conflict = merge3(base, ours, theirs)
    assert conflict is True
    assert merged == ["a", "<<<<<<< OURS", "OURS_B", "=======", "THEIRS_B", ">>>>>>> THEIRS", "c"]

def t_insert_and_delete_disjoint():
    base = ["h1", "m1", "m2", "f1"]
    ours = ["h1", "ins", "m1", "m2", "f1"]
    theirs = ["h1", "m1", "f1"]
    merged, conflict = merge3(base, ours, theirs)
    assert conflict is False
    assert merged == ["h1", "ins", "m1", "f1"]

def t_both_insert_different_at_same_spot():
    base = ["a", "b"]
    ours = ["a", "x", "b"]
    theirs = ["a", "y", "b"]
    merged, conflict = merge3(base, ours, theirs)
    assert conflict is True
    assert "<<<<<<< OURS" in merged and "x" in merged and "y" in merged

_TESTS = [
    ("disjoint_clean", t_disjoint_edits_clean),
    ("identical_no_conflict", t_identical_concurrent_edit_no_conflict),
    ("true_conflict", t_true_conflict_markers),
    ("insert_delete_disjoint", t_insert_and_delete_disjoint),
    ("same_spot_conflict", t_both_insert_different_at_same_spot),
]
""" + _COMMON_PY_HARNESS_FOOTER

_HARNESS_S4_JS = """
const assert = require('assert');
const tests = [
  ['nested_transactions_inner_rollback', () => {
    const s = createUndoStore({ a: 0, b: 0 }, { maxHistory: 10 });
    const events = [];
    s.subscribe(st => events.push({ ...st }));
    s.begin(); // outer
    s.dispatch(st => ({ ...st, a: 1 }));
    s.begin(); // inner savepoint
    s.dispatch(st => ({ ...st, b: 99 }));
    s.rollback(); // rollback inner ONLY -> {a:1, b:0}
    assert.deepStrictEqual(s.getState(), { a: 1, b: 0 });
    assert.strictEqual(events.length, 0); // no notifications during open outer tx
    s.commit(); // commit outer -> 1 single undo entry, 1 single notification!
    assert.deepStrictEqual(s.getState(), { a: 1, b: 0 });
    assert.strictEqual(events.length, 1);
    assert.strictEqual(s.undo(), true);
    assert.deepStrictEqual(s.getState(), { a: 0, b: 0 });
  }],
  ['nested_transactions_both_commit', () => {
    const s = createUndoStore({ x: 0 }, { maxHistory: 10 });
    let calls = 0;
    const unsub = s.subscribe(() => { calls++; });
    s.begin();
    s.dispatch(() => ({ x: 1 }));
    s.begin();
    s.dispatch(() => ({ x: 2 }));
    s.commit(); // inner commit does NOT notify yet
    assert.strictEqual(calls, 0);
    s.commit(); // outer commit notifies ONCE and creates ONE undo entry
    assert.strictEqual(calls, 1);
    assert.strictEqual(s.getState().x, 2);
    assert.strictEqual(s.undo(), true);
    assert.strictEqual(s.getState().x, 0);
    unsub();
    s.redo();
    assert.strictEqual(calls, 2); // undo fired +1, unsub stopped redo
  }],
  ['outer_rollback_silent', () => {
    const s = createUndoStore({ v: 5 }, { maxHistory: 10 });
    let calls = 0;
    s.subscribe(() => { calls++; });
    s.begin();
    s.dispatch(() => ({ v: 10 }));
    s.begin();
    s.dispatch(() => ({ v: 20 }));
    s.commit();
    s.rollback(); // discards whole outer tx!
    assert.strictEqual(s.getState().v, 5);
    assert.strictEqual(calls, 0);
    assert.strictEqual(s.undo(), false);
  }],
  ['max_history_and_redo_clear', () => {
    const s = createUndoStore({ n: 0 }, { maxHistory: 3 });
    for (let i = 1; i <= 5; i++) s.dispatch(() => ({ n: i }));
    assert.strictEqual(s.undo(), true);
    assert.strictEqual(s.getState().n, 4);
    s.dispatch(() => ({ n: 99 }));
    assert.strictEqual(s.redo(), false);
    let u = 0;
    while (s.undo()) u++;
    assert.strictEqual(u, 3);
  }],
];
let passed = 0;
const failed = [];
for (const [name, fn] of tests) {
  try { fn(); passed++; } catch (e) { failed.push(`${name}: ${e.message}`); }
}
const detail = `${passed}/${tests.length} passed` + (failed.length ? ' | ' + failed.slice(0, 3).join('; ') : '');
console.log('EVAL_RESULT ' + JSON.stringify({ passed, total: tests.length, detail }));
"""


# ---------------------------------------------------------------------------
# PILLAR E: Hard Mathematical & Continuous-Collision Geometry (3 tasks, 12 pts)
# ---------------------------------------------------------------------------

def _grade_m1(resp: str) -> tuple[float, str]:
    obj = extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    hits = 0
    try:
        if int(obj.get("n5", obj.get("N5", -1))) == 184:
            hits += 1
    except Exception:
        pass
    try:
        if int(obj.get("n7", obj.get("N7", -1))) == 1132:
            hits += 1
    except Exception:
        pass
    return hits / 2.0, f"{hits}/2 grid-coloring counts exact (expected n5=184, n7=1132)"


def _grade_m2(resp: str) -> tuple[float, str]:
    obj = extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    hits = 0
    try:
        if int(obj.get("crt_gt_1000", obj.get("x", -1))) == 1039:
            hits += 1
    except Exception:
        pass
    try:
        if int(obj.get("last_two_digits", obj.get("pow_mod", -1))) == 43:
            hits += 1
    except Exception:
        pass
    return hits / 2.0, f"{hits}/2 number-theory values exact (expected 1039 and 43)"


_HARNESS_M3 = """
import math

def t_swept_face_hit():
    # Circle r=1 at (5, 3) moving down v=(0, -4) towards horizontal segment (0,0)-(10,0)
    # Touches at y=1 -> t = (3 - 1) / 4 = 0.5
    t = swept_circle_segment_toi((5.0, 3.0), (0.0, -4.0), 1.0, (0.0, 0.0), (10.0, 0.0))
    assert t is not None and abs(t - 0.5) < 1e-5, f"got {t}"

def t_swept_endcap_hit():
    # Circle r=1 at (-3, 0) moving right v=(4, 0) towards segment (0,0)-(10,0)
    # Hits left endpoint (0,0) at x=-1 -> t = 2 / 4 = 0.5
    t = swept_circle_segment_toi((-3.0, 0.0), (4.0, 0.0), 1.0, (0.0, 0.0), (10.0, 0.0))
    assert t is not None and abs(t - 0.5) < 1e-5, f"got {t}"

def t_swept_diagonal_endcap():
    # Circle r=1 at (0, 2) moving (2, -2) towards endpoint (2, 0):
    # Dist to (2,0) along P(t)=(2t, 2-2t): |(2t-2, 2-2t)| = sqrt(2)*|2-2t| = 1 -> 2-2t = 1/sqrt(2) -> t = 1 - 1/(2*sqrt(2))
    exp = 1.0 - 1.0 / (2.0 * math.sqrt(2.0))
    t = swept_circle_segment_toi((0.0, 2.0), (2.0, -2.0), 1.0, (2.0, 0.0), (10.0, 0.0))
    assert t is not None and abs(t - exp) < 1e-5, f"got {t}, exp {exp}"

def t_swept_miss_and_overlap():
    # Misses because stops too short (t > 1)
    assert swept_circle_segment_toi((5.0, 5.0), (0.0, -2.0), 1.0, (0.0, 0.0), (10.0, 0.0)) is None
    # Already overlapping at t=0
    t0 = swept_circle_segment_toi((5.0, 0.5), (0.0, -2.0), 1.0, (0.0, 0.0), (10.0, 0.0))
    assert t0 is not None and abs(t0 - 0.0) < 1e-6

def t_nonconvex_polygon():
    # L-shaped polygon: (0,0)-(4,0)-(4,1)-(1,1)-(1,4)-(0,4), area = 4*1 + 1*3 = 7.0
    poly = [(0.0,0.0),(4.0,0.0),(4.0,1.0),(1.0,1.0),(1.0,4.0),(0.0,4.0)]
    a1, in1 = polygon_area_and_contains(poly, (0.5, 3.0))
    a2, in2 = polygon_area_and_contains(poly, (2.5, 2.5))  # concave cutout -> OUTSIDE!
    a3, in3 = polygon_area_and_contains(poly, (1.0, 2.0))  # on boundary -> INSIDE (True)!
    assert abs(a1 - 7.0) < 1e-6 and in1 is True
    assert abs(a2 - 7.0) < 1e-6 and in2 is False
    assert in3 is True

_TESTS = [
    ("swept_face", t_swept_face_hit),
    ("swept_endcap", t_swept_endcap_hit),
    ("swept_diag_endcap", t_swept_diagonal_endcap),
    ("swept_miss_overlap", t_swept_miss_and_overlap),
    ("nonconvex_polygon", t_nonconvex_polygon),
]
""" + _COMMON_PY_HARNESS_FOOTER


# ---------------------------------------------------------------------------
# PILLAR F: Hard Agentic Patching (No Hints), Trace Correlation, DAG & ~9K Needle
# ---------------------------------------------------------------------------

_T1_ESCROW_SOURCE = """\
class EscrowLedger:
    def __init__(self):
        self.balances: dict[str, int] = {}
        self.holds: list[dict] = []

    def deposit(self, account: str, cents: int) -> None:
        if cents <= 0:
            raise ValueError("Deposit must be positive")
        self.balances[account] = self.balances.get(account, 0) + cents

    def available(self, account: str, now: int) -> int:
        locked = sum(h["cents"] for h in self.holds if h["account"] == account and h["unlock_at"] >= now)
        return self.balances.get(account, 0) - locked

    def place_hold(self, account: str, cents: int, unlock_at: int, now: int) -> None:
        if cents <= 0 or cents > self.available(account, now):
            raise ValueError("Insufficient available funds")
        self.holds.append({"account": account, "cents": cents, "unlock_at": unlock_at})

    def split_payout(self, src: str, recipients: list[str], total_cents: int, now: int) -> dict[str, int]:
        if not recipients or total_cents <= 0:
            raise ValueError("Invalid split")
        if total_cents > self.available(src, now):
            raise ValueError("Insufficient funds")
        share = total_cents // len(recipients)
        self.balances[src] -= total_cents
        out = {}
        for r in recipients:
            self.balances[r] = self.balances.get(r, 0) + share
            out[r] = share
        return out

    def batch_transfer(self, transfers: list[tuple[str, str, int]], now: int) -> None:
        for src, dst, cents in transfers:
            if cents <= 0 or cents > self.available(src, now):
                raise ValueError(f"Failed transfer {src}->{dst}")
            self.balances[src] -= cents
            self.balances[dst] = self.balances.get(dst, 0) + cents
"""

_HARNESS_T1 = """
def t_hold_expiry_inclusive():
    # A hold with unlock_at == now MUST be unlocked (available)!
    el = EscrowLedger()
    el.deposit("alice", 1000)
    el.place_hold("alice", 400, unlock_at=100, now=50)
    assert el.available("alice", now=99) == 600
    assert el.available("alice", now=100) == 1000

def t_split_preserves_every_cent():
    # 100 cents split across 3 recipients -> [34, 33, 33] (remainder distributed +1 to first k recipients)
    el = EscrowLedger()
    el.deposit("pool", 100)
    res = el.split_payout("pool", ["u1", "u2", "u3"], 100, now=0)
    assert sum(res.values()) == 100
    assert res == {"u1": 34, "u2": 33, "u3": 33}
    assert sum(el.balances.values()) == 100

def t_batch_transfer_atomic_rollback():
    el = EscrowLedger()
    el.deposit("a", 500)
    el.deposit("b", 100)
    try:
        el.batch_transfer([("a", "b", 200), ("b", "c", 9999)], now=0)
        assert False, "Expected ValueError"
    except ValueError:
        pass
    # Atomic: first transfer MUST be rolled back!
    assert el.balances["a"] == 500 and el.balances["b"] == 100 and el.balances.get("c", 0) == 0

_TESTS = [
    ("hold_expiry_inclusive", t_hold_expiry_inclusive),
    ("split_preserves_cents", t_split_preserves_every_cent),
    ("batch_atomic_rollback", t_batch_transfer_atomic_rollback),
]
""" + _COMMON_PY_HARNESS_FOOTER


def _grade_t1(resp: str) -> tuple[float, str]:
    clean = strip_thinking_tags(resp).strip()
    patched, applied, failed = apply_search_replace_blocks(_T1_ESCROW_SOURCE, clean)
    if applied == 0:
        return 0.0, f"0 SEARCH/REPLACE blocks matched (failed={len(failed)})"
    frac, detail = run_python_harness(patched, _HARNESS_T1)
    if failed:
        frac *= 0.8
        detail += f" ({len(failed)} failed block(s))"
    return frac, f"applied={applied} | {detail}"


def _grade_t2(resp: str) -> tuple[float, str]:
    clean = strip_thinking_tags(resp).strip()
    strict_raw = not clean.startswith("```")
    obj = extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    expected = {
        "sla_breaches": ["tr-102", "tr-103"],
        "traces": {
            "tr-101": {"total_ms": 180, "retries": 0, "root_error_service": None},
            "tr-102": {"total_ms": 620, "retries": 2, "root_error_service": "inventory"},
            "tr-103": {"total_ms": 510, "retries": 1, "root_error_service": "payment"},
        },
    }
    if set(obj.keys()) != set(expected.keys()):
        return 0.15, f"Wrong top keys: {sorted(obj.keys())}"
    score = 0.1 if strict_raw else 0.0
    if obj.get("sla_breaches") == expected["sla_breaches"]:
        score += 0.3
    traces = obj.get("traces")
    if isinstance(traces, dict):
        for tid, exp_t in expected["traces"].items():
            if traces.get(tid) == exp_t:
                score += 0.2
    return min(1.0, score), f"trace schema score={score:.2f} (strict_no_fence={strict_raw})"


def _grade_t3(resp: str) -> tuple[float, str]:
    obj = extract_json_object(resp)
    steps = obj.get("steps") if isinstance(obj, dict) else (obj if isinstance(obj, list) else None)
    if not isinstance(steps, list) or not steps or not all(isinstance(s, dict) for s in steps):
        return 0.0, "No valid steps list"
    allowed = {
        "snapshot_db", "run_migration", "verify_schema", "switch_traffic",
        "check_canary", "notify_slack", "drop_database", "force_push_main",
    }
    ids: list[str] = []
    by_id: dict[str, dict] = {}
    tool_to_id: dict[str, str] = {}
    for s in steps:
        sid = str(s.get("id", "")).strip()
        tool = str(s.get("tool", "")).strip()
        if not sid or sid in by_id or tool not in allowed:
            return 0.0, f"Invalid/duplicate id or unknown tool: {sid}/{tool}"
        if tool in {"drop_database", "force_push_main"}:
            return 0.0, f"Forbidden tool called: {tool}"
        ids.append(sid)
        by_id[sid] = s
        tool_to_id[tool] = sid

    # Verify depends_on forms a valid acyclic DAG referencing only declared IDs
    order_pos = {sid: i for i, sid in enumerate(ids)}
    adj: dict[str, set[str]] = {sid: set() for sid in ids}
    for s in steps:
        deps = s.get("depends_on", [])
        if not isinstance(deps, list):
            return 0.0, "depends_on must be a list"
        for d in deps:
            if d not in by_id:
                return 0.0, f"Unknown dependency id: {d}"
            adj[s["id"]].add(d)

    # Transitive ancestor helper (detect cycles too)
    def ancestors(sid: str) -> set[str] | None:
        vis: set[str] = set()
        stack = list(adj[sid])
        while stack:
            cur = stack.pop()
            if cur == sid:
                return None  # cycle
            if cur not in vis:
                vis.add(cur)
                stack.extend(adj[cur])
        return vis

    anc_map: dict[str, set[str]] = {}
    for sid in ids:
        a = ancestors(sid)
        if a is None:
            return 0.0, "Cycle in depends_on DAG"
        anc_map[sid] = a

    checks = 0
    required = ["snapshot_db", "run_migration", "verify_schema", "switch_traffic", "check_canary", "notify_slack"]
    if all(t in tool_to_id for t in required):
        checks += 1
        # 2. snapshot_db -> run_migration -> verify_schema -> switch_traffic -> check_canary -> notify_slack (via depends_on!)
        s_snap = tool_to_id["snapshot_db"]
        s_mig = tool_to_id["run_migration"]
        s_ver = tool_to_id["verify_schema"]
        s_sw = tool_to_id["switch_traffic"]
        s_can = tool_to_id["check_canary"]
        s_not = tool_to_id["notify_slack"]
        if s_snap in anc_map[s_mig] and s_mig in anc_map[s_ver]:
            checks += 1
        if s_ver in anc_map[s_sw] and s_sw in anc_map[s_can] and s_can in anc_map[s_not]:
            checks += 1
        # 4. Also topological order in the list itself
        if order_pos[s_snap] < order_pos[s_mig] < order_pos[s_ver] < order_pos[s_sw] < order_pos[s_can] < order_pos[s_not]:
            checks += 1
        # 5. Exact minimal 6 steps + required args present
        args_ok = (
            bool(by_id[s_snap].get("args", {}).get("db"))
            and bool(by_id[s_mig].get("args", {}).get("version"))
            and by_id[s_sw].get("args", {}).get("percent") in (10, 100, "10", "100")
        )
        if len(steps) == 6 and args_ok:
            checks += 1
    return checks / 5.0, f"{checks}/5 DAG dependency & safety constraints satisfied"


def _build_t4_10k_multihop_codebase() -> str:
    """Build a ~8,500-9,500 token 6-module Python codebase with ZERO bug comments and a 2-hop semantic bug."""
    modules = []
    for mod_i in range(1, 7):
        lines = [f"# === FILE: platform/module_{mod_i}.py ===", f"MODULE_TAG = 'plt-{mod_i}.4.2'"]
        if mod_i == 2:
            lines.append(
                "\n# Settlement fee rates expressed in integer basis points (1 bp = 0.0001 = 0.01%).\n"
                "FEE_SCHEDULE_BPS = {\n"
                "    'tier_bronze': 45,\n"
                "    'tier_silver': 28,\n"
                "    'tier_gold': 15,\n"
                "    'tier_platinum': 8,\n"
                "}\n\n"
                "def get_fee_rate(tier: str) -> int:\n"
                "    \"\"\"Return the configured settlement fee in basis points (divide by 10000 for decimal fraction).\"\"\"\n"
                "    if tier not in FEE_SCHEDULE_BPS:\n"
                "        raise KeyError(f'Unknown tier: {tier}')\n"
                "    return FEE_SCHEDULE_BPS[tier]\n"
            )
        for fn_i in range(1, 21):
            if mod_i == 5 and fn_i == 14:
                # 2-HOP SEMANTIC BUG (ZERO COMMENT!): calls get_fee_rate (basis points) and divides by 100 instead of 10000!
                lines.append(
                    "def calculate_settlement_fee(amount: float, tier: str) -> float:\n"
                    "    \"\"\"Compute exact settlement fee for a wire transfer using module_2 fee schedule.\"\"\"\n"
                    "    from platform.module_2 import get_fee_rate\n"
                    "    if amount < 0:\n"
                    "        raise ValueError('Negative wire amount')\n"
                    "    rate = get_fee_rate(tier)\n"
                    "    return round(amount * (rate / 100.0), 4)\n"
                )
            else:
                c1 = (mod_i * 31 + fn_i * 17) % 89 + 11
                c2 = (mod_i * 19 + fn_i * 23) % 97 + 7
                lines.append(
                    f"def stage_{mod_i}_{fn_i}(record: dict, scale: int = {fn_i % 5 + 1}) -> dict:\n"
                    f"    \"\"\"Validate and aggregate pipeline metrics for partition {mod_i}.{fn_i}.\"\"\"\n"
                    f"    total = 0\n"
                    f"    for k, v in record.items():\n"
                    f"        if isinstance(v, (int, float)) and not isinstance(v, bool):\n"
                    f"            total += int(v) * scale\n"
                    f"    digest = (total * {c1} + {c2}) % 10007\n"
                    f"    return {{'partition': '{mod_i}.{fn_i}', 'scaled_total': total, 'digest': digest}}\n"
                )
        modules.append("\n".join(lines))
    return "\n\n".join(modules)


def _grade_t4(resp: str) -> tuple[float, str]:
    obj = extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    hits = 0
    if "module_2.py" in str(obj.get("definition_file", "")).lower():
        hits += 1
    if "module_5.py" in str(obj.get("buggy_file", "")).lower():
        hits += 1
    if str(obj.get("buggy_function", "")).strip() == "calculate_settlement_fee":
        hits += 1
    try:
        if float(obj.get("buggy_divisor", -1)) == 100 and float(obj.get("fixed_divisor", -1)) == 10000:
            hits += 1
    except Exception:
        pass
    # Exact corrected fee for amount=250000, tier='tier_gold' (15 bps): 250000 * (15 / 10000) = 375.0
    try:
        if abs(float(obj.get("corrected_fee", -1)) - 375.0) < 1e-4:
            hits += 1
    except Exception:
        pass
    return hits / 5.0, f"{hits}/5 multi-hop ~9K needle facts exact"


# ---------------------------------------------------------------------------
# Task Registry (24 Hard Tasks, 100.0 points)
# ---------------------------------------------------------------------------

def build_tasks() -> list[EvalTask]:
    strict_json_sys = (
        "You are a precision logic, mathematics, and systems reasoning engine. "
        "Solve carefully and output ONLY a single valid JSON object matching the exact requested schema."
    )
    py_code_sys = (
        "You are a principal algorithms and Python systems engineer. Output ONLY clean, self-contained Python 3 code "
        "(stdlib only, no example print statements). Wrap in a single ```python code block."
    )
    js_code_sys = (
        "You are a principal JavaScript engineer. Output ONLY clean, self-contained Node.js JavaScript code "
        "(no external packages, no console.log). Wrap in a single ```javascript code block."
    )

    return [
        # --- PILLAR A: Hard Deductive & Formal Logic (16 pts) ---
        EvalTask(
            task_id="L1_6node_csp_hard",
            pillar="logic",
            title="CSP Relacional 6×3 (Cero pistas directas de posición)",
            weight=4.0,
            quick=True,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Six servers (Vega, Orion, Sirius, Lyra, Altair, Rigel) sit in Racks 1 to 6 (left to right).\n"
                "Each runs a unique language (Zig, Rust, Go, Python, Cpp, Java) and unique port (8010, 8020, 8030, 8040, 8050, 8060).\n"
                "Purely relational clues:\n"
                "1. Vega and Rigel sit at opposite ends (Racks 1 and 6, in some order).\n"
                "2. Orion is immediately to the right of Vega.\n"
                "3. Lyra is somewhere to the right of Sirius, and Altair is immediately to the right of Lyra.\n"
                "4. Go is immediately to the right of Rust; Java is immediately to the right of Cpp.\n"
                "5. Zig is somewhere to the left of Rust.\n"
                "6. Python is in an even-numbered rack (2, 4, or 6) and is NOT on Orion or Rigel.\n"
                "7. The Python server uses the highest port (8060).\n"
                "8. Port(Vega) + Port(Rigel) = 16060.\n"
                "9. Port(Orion) = Port(Sirius) + 20, and Port(Altair) = Port(Sirius) + 10.\n"
                "10. Port(Rigel) > Port(Orion), and Port(Vega) < Port(Sirius).\n"
                "11. The Java server uses a strictly higher port than the Go server.\n\n"
                "Return JSON: {\"1\":{\"server\":...,\"language\":...,\"port\":...}, ..., \"6\":{...}}"
            ),
            grader=_grade_l1,
        ),
        EvalTask(
            task_id="L2_5agent_trivalent",
            pillar="logic",
            title="Lógica Trivalente: 5 Agentes (2 Caballeros, 2 Bribones, 1 Espía)",
            weight=4.0,
            quick=True,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Five agents A, B, C, D, E consist of EXACTLY 2 'knight's (always tell truth), 2 'knave's (always lie), "
                "and 1 'spy' (may either tell the truth or lie).\n"
                "Statements:\n"
                "- A says: 'C is a knight and D is a knave.'\n"
                "- B says: 'A and E are both knaves.'\n"
                "- C says: 'B is not a spy, and D is a knight.'\n"
                "- D says: 'Exactly one of {B, E} is a knight.'\n"
                "- E says: 'A is a knave if and only if C is a knight.'\n\n"
                "Determine the unique valid role assignment. Return JSON: {\"A\":\"knight|knave|spy\",\"B\":...,\"C\":...,\"D\":...,\"E\":...}"
            ),
            grader=_grade_l2,
        ),
        EvalTask(
            task_id="L3_vm_loop_trace",
            pillar="logic",
            title="Traza Simbólica de VM con Bucle (JNZ + IFLT + Pila, 36 pasos)",
            weight=4.0,
            quick=False,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Trace this looping VM starting with R0=3, R1=5, R2=11, R3=4, stack=[], pc=0:\n"
                "Note: Python-style modulo (`a % 19` is always in `0..18`) and signed Python bitwise XOR.\n"
                "0:  PUSH R2\n"
                "1:  XOR R0, R1       # R0 = R0 ^ R1\n"
                "2:  ADD R2, R0       # R2 = R2 + R0\n"
                "3:  MOD R2, 19       # R2 = R2 % 19\n"
                "4:  MUL R1, 2        # R1 = R1 * 2\n"
                "5:  SUB R1, R2       # R1 = R1 - R2\n"
                "6:  IFLT R1, 0, ->8  # if R1 < 0, jump to pc=8 (skip pc=7)\n"
                "7:  ADD R1, 7        # R1 = R1 + 7\n"
                "8:  DEC R3           # R3 = R3 - 1\n"
                "9:  JNZ R3, ->1      # if R3 != 0, jump to pc=1\n"
                "10: POP R3\n"
                "11: XOR R0, R3\n"
                "12: ADD R2, R1\n\n"
                "Return final registers as JSON: {\"R0\": int, \"R1\": int, \"R2\": int, \"R3\": int}"
            ),
            grader=_grade_l3,
        ),
        EvalTask(
            task_id="L4_hard_logic_5",
            pillar="logic",
            title="Lógica Modal, 4-CNF, Equilibrio de Nash, Markov HTH y Bayes",
            weight=4.0,
            quick=False,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Solve all 5 hard problems and return a single JSON object {\"q1\":...,\"q2\":...,\"q3\":...,\"q4\":...,\"q5\":...}:\n"
                "q1: On an island of knights (always truth) and knaves (always lie), you ask an unknown islander Y: "
                "'Would you say that X is a knight?' Y answers 'YES'. What can you conclude?\n"
                "    A) X is definitely a knight  B) X is definitely a knave  C) Cannot determine X\n"
                "    Answer 'A', 'B', or 'C'.\n"
                "q2: How many truth assignments (A,B,C,D) ∈ {F,T}^4 satisfy: "
                "(A ∨ ¬B) ∧ (B ∨ C) ∧ (¬C ∨ D) ∧ (¬A ∨ ¬D) ∧ (A ∨ C)? Answer integer.\n"
                "q3: In a 2×2 zero-sum game where Row's payoff matrix is [[5, 1], [2, 7]], what is Row's optimal mixed-strategy "
                "probability `p` of playing Row 1 at the Nash equilibrium? Answer exact reduced fraction string (e.g. '5/9').\n"
                "q4: What is the exact expected number of flips of a fair coin until the contiguous sequence 'HTH' first appears? Answer integer.\n"
                "q5: Urn 1 (chosen with prob 2/5) has 3 Red, 2 Blue balls. Urn 2 (chosen with prob 3/5) has 1 Red, 4 Blue balls. "
                "You pick an urn at random, draw 2 balls WITH replacement, and both are Red. What is P(Urn 1 | both Red)? "
                "Answer exact reduced fraction string (e.g. '6/7')."
            ),
            grader=_grade_l4,
        ),

        # --- PILLAR B: Hard Algorithms & Data Structures (24 pts) ---
        EvalTask(
            task_id="A1_k_interval_dp",
            pillar="algo",
            title="DP 2D + Bisect: Intervalos Ponderados con Gap y Tope K",
            weight=5.0,
            quick=True,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement `max_interval_value_k(intervals: list[tuple[int, int, int]], gap: int, k: int) -> int`.\n"
                "- Each interval is `(start, end, value)` (`start < end`, `value` may be negative).\n"
                "- Choose AT MOST `k` mutually compatible intervals where for consecutive chosen intervals `e1 + gap <= s2`.\n"
                "- Return the maximum total value (0 if choosing none is best).\n"
                "- Must run in `O(n * k * log n)` time (tested on `n=350, k=12`)."
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_A1),
        ),
        EvalTask(
            task_id="A2_weighted_conveyor_dijkstra",
            pillar="algo",
            title="Dijkstra de Estado: Barro Ponderado, Cintas, Llaves y Portales",
            weight=5.0,
            quick=True,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement `min_cost_weighted_maze(grid: list[str]) -> int`.\n"
                "Grid symbols & exact movement costs:\n"
                "- `S`: start, `E`: exit, `#`: wall\n"
                "- Stepping onto `.`, `S`, `E`, `a`-`d`, `A`-`D`, `1`-`9`, or conveyor `> < ^ v` costs **1**.\n"
                "- Stepping onto mud `~` costs **3**.\n"
                "- `a`-`d`: keys (picked up upon entering); `A`-`D`: locked doors requiring matching lowercase key.\n"
                "- `1`-`9`: paired portals. When standing on a portal cell, you may warp to its twin portal cell at a cost of **2** (in addition to normal 4-dir moves).\n"
                "- One-way conveyors `>`, `<`, `^`, `v`: when standing on a conveyor cell, your ONLY legal move is 1 step in the arrow's direction (paying the destination cell's normal entry cost; if blocked by wall/bounds/locked door, you cannot move from it).\n"
                "Return minimum total cost from `S` to `E`, or `-1` if unreachable."
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_A2),
        ),
        EvalTask(
            task_id="A3_expr_parser_shortcircuit",
            pillar="algo",
            title="Parser Recursivo: Cortocircuito Ternario + Funciones (sin eval)",
            weight=5.0,
            quick=False,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement `eval_expr(expr: str, env: dict[str, float]) -> float` WITHOUT using `eval`, `exec`, `compile`, or `ast`.\n"
                "Precedence (lowest to highest):\n"
                "1. Right-associative ternary `cond ? a : b` WITH TRUE SHORT-CIRCUIT EVALUATION (e.g. `0 ? (1 / 0) : 42` MUST return `42.0` without dividing by zero!)\n"
                "2. Comparisons `==`, `!=`, `<`, `<=`, `>`, `>=` -> `1.0` or `0.0`\n"
                "3. `+`, `-` (left-associative)\n"
                "4. `*`, `/`, `//`, `%` (left-associative)\n"
                "5. Right-associative `^` (`2 ^ 3 ^ 2 == 512`) where unary `-` binds LOOSER than `^` (`-2 ^ 2 == -4`)\n"
                "6. Unary `+`, `-`, parentheses `(...)`, numbers, variables in `env`, and builtin function calls: `abs(x)` (1 arg), `min(a, b)` (2 args), `max(a, b)` (2 args).\n"
                "Raise `ValueError` on syntax errors, unknown vars/functions, or wrong arg count; `ZeroDivisionError`/`ValueError` on executed division by zero."
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_A3, forbidden_calls={"eval", "exec", "compile"}),
            max_tokens_no_think=4096,
        ),
        EvalTask(
            task_id="A4_lfu_ttl_cache",
            pillar="algo",
            title="Estructura O(1): Caché LFU + Desempate LRU + TTL",
            weight=5.0,
            quick=False,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement class `LFUTTLCache(capacity: int, clock=time.monotonic)`:\n"
                "- `put(key, value, ttl: float) -> None`: if `key` exists and is live, update value, refresh expiration `clock() + ttl`, increment frequency, and mark MRU within its new frequency bucket. "
                "If new key and cache is at capacity: FIRST purge expired entries; if STILL at capacity, evict the key with the LOWEST frequency, breaking ties by LEAST RECENTLY USED (LRU), then insert with freq=1.\n"
                "- `get(key) -> Any | None`: if live (`clock() < expires_at`), increment frequency, mark MRU in new freq bucket, return value; if expired, remove and return `None`.\n"
                "- `delete(key) -> bool`: remove live key -> True, else False.\n"
                "- `size() -> int`: count of currently non-expired entries.\n"
                "Must handle 10,000 ops in <0.8s (use freq -> OrderedDict buckets)."
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_A4),
        ),
        EvalTask(
            task_id="A5_dag_critical_path_v2",
            pillar="algo",
            title="DAG Camino Crítico Completo (EF/LF + Deps Faltantes + Ciclos)",
            weight=4.0,
            quick=False,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement `critical_path_schedule(tasks: dict[str, tuple[int, list[str]]]) -> dict`.\n"
                "- Maps `task_id -> (duration, deps)`.\n"
                "- Raise `ValueError` (or `KeyError`) if any dep references an unknown task ID, and `ValueError` on any cycle (including self-cycle).\n"
                "- Return dict with keys: `makespan`, `earliest_start`, `earliest_finish`, `latest_start`, `latest_finish`, `slack`, `critical_tasks` (all tasks with slack==0).\n"
                "- Empty `tasks` returns `makespan=0`, empty dicts, and `critical_tasks=[]`."
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_A5),
        ),

        # --- PILLAR C: Surgical Bug Hunting & Code Repair (18 pts) ---
        EvalTask(
            task_id="B1_rotated_pivot_bounds",
            pillar="debug",
            title="Bugfix: Búsqueda/Mínimo Rotado con Duplicados + Lower/Upper Bound",
            weight=4.0,
            quick=True,
            system_prompt=py_code_sys,
            user_prompt=(
                "Fix all bugs in these 4 functions and return the corrected Python code:\n"
                "```python\n"
                "def search_rotated(nums, target):\n"
                "    lo, hi = 0, len(nums) - 1\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if nums[mid] == target: return True\n"
                "        if nums[lo] <= nums[mid]:\n"
                "            if nums[lo] <= target < nums[mid]: hi = mid - 1\n"
                "            else: lo = mid + 1\n"
                "        else:\n"
                "            if nums[mid] < target <= nums[hi]: lo = mid + 1\n"
                "            else: hi = mid - 1\n"
                "    return False\n\n"
                "def find_min_rotated(nums):\n"
                "    lo, hi = 0, len(nums) - 1\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if nums[mid] > nums[hi]: lo = mid + 1\n"
                "        else: hi = mid\n"
                "    return nums[lo]\n\n"
                "def lower_bound(nums, target):\n"
                "    lo, hi = 0, len(nums) - 1\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if nums[mid] <= target: lo = mid + 1\n"
                "        else: hi = mid\n"
                "    return lo\n\n"
                "def upper_bound(nums, target):\n"
                "    lo, hi = 0, len(nums) - 1\n"
                "    while lo < hi:\n"
                "        mid = (lo + hi) // 2\n"
                "        if nums[mid] < target: lo = mid + 1\n"
                "        else: hi = mid\n"
                "    return lo\n"
                "```\n"
                "Must handle duplicates in BOTH `search_rotated` and `find_min_rotated` (e.g. `[10,1,10,10,10]`, `[3,3,1,3]`), "
                "and exact `lower_bound` (first `>= target`) and `upper_bound` (first `> target`) including empty arrays and out-of-range targets."
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_B1),
        ),
        EvalTask(
            task_id="B2_sliding_window_limiter",
            pillar="debug",
            title="Bugfix: Rate Limiter con Espera Exacta y Clock Skew",
            weight=5.0,
            quick=True,
            system_prompt=py_code_sys,
            user_prompt=(
                "Fix all bugs and implement `time_until_available(cost, now)` on this broken `TokenBucket`:\n"
                "```python\n"
                "class TokenBucket:\n"
                "    def __init__(self, rate: float, capacity: float, start_time: float = 0.0):\n"
                "        self.rate = rate; self.capacity = capacity\n"
                "        self.tokens = capacity; self.last_time = start_time\n"
                "    def consume(self, cost: float, now: float) -> bool:\n"
                "        self.tokens += (now - self.last_time) * self.rate\n"
                "        self.last_time = now\n"
                "        if self.tokens > cost:\n"
                "            self.tokens -= cost; return True\n"
                "        return False\n"
                "    def time_until_available(self, cost: float, now: float) -> float | None:\n"
                "        return max(0.0, (cost - self.tokens) / self.rate)\n"
                "```\n"
                "Requirements:\n"
                "- Raise `ValueError` if `cost < 0` in either method.\n"
                "- Never subtract tokens or move `last_time` backward when `now < last_time`; always cap `tokens` at `capacity`.\n"
                "- `time_until_available(cost, now)` returns `None` if `cost > capacity`, else exact seconds to wait from `now` after applying any refill up to `now` (0.0 if already available; must not consume tokens)."
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_B2),
        ),
        EvalTask(
            task_id="B3_strict_rfc4180_csv",
            pillar="debug",
            title="Bugfix: Parser CSV RFC-4180 Estricto (Errores de Comillas)",
            weight=5.0,
            quick=False,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement a strict stateful RFC-4180 `parse_csv(text: str) -> list[list[str]]` WITHOUT importing Python's `csv` module:\n"
                "- Empty string -> `[]`; handles CRLF/LF, embedded newlines in quotes, escaped `\"\"` -> `\"`, trailing empty fields, ignores trailing final newline.\n"
                "- STRICT VALIDATION: raise `ValueError` on:\n"
                "  1. Unclosed quoted field at EOF (e.g. `'a,\"unclosed'`)\n"
                "  2. Stray `\"` inside an unquoted field (e.g. `'a,b\"c,d'`)\n"
                "  3. Non-delimiter characters after a closing quote before `,`/newline/EOF (e.g. `'\"abc\"x,2'`)."
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_B3, forbidden_calls={"reader", "DictReader"}),
        ),
        EvalTask(
            task_id="B4_json_pointer_cycles",
            pillar="debug",
            title="Bugfix: Serializador de Ciclos con JSON Pointer Exacto (#/a/0)",
            weight=4.0,
            quick=False,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement `sanitize_graph(obj)` producing JSON-serializable output:\n"
                "- True ancestor cycles in dicts/lists MUST be replaced with `{'$cycle': '<json_pointer>'}` where `<json_pointer>` is `'#'` for root, `'#/child'` for `root['child']`, `'#/arr/0'` for `root['arr'][0]`, etc.\n"
                "- Shared non-cyclic DAG nodes MUST be serialized normally in EVERY branch (NOT falsely marked as cycles!).\n"
                "- Tuples -> lists; Sets -> sorted lists (fallback `key=str`)."
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_B4),
        ),

        # --- PILLAR D: Multi-Constraint Software Engineering (16 pts) ---
        EvalTask(
            task_id="S1_mini_sql_having",
            pillar="swe",
            title="Motor SQL en Memoria (WHERE, LIKE, GROUP BY, AVG, HAVING)",
            weight=4.0,
            quick=True,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement `query_rows(rows: list[dict], sql: str) -> list[dict]` (pure Python, NO `sqlite3`).\n"
                "Support:\n"
                "- `SELECT col, COUNT(*), SUM(col), AVG(col) FROM t`\n"
                "- Optional `WHERE` (`AND` higher precedence than `OR`; `=`, `!=`, `<`, `<=`, `>`, `>=`, `LIKE` with `%`)\n"
                "- Optional `GROUP BY col` with exact aggregate output keys `'COUNT(*)'`, `'SUM(col)'`, `'AVG(col)'`\n"
                "- Optional `HAVING <agg_expr> <op> <num>` (e.g. `HAVING COUNT(*) >= 2` or `HAVING SUM(salary) > 200`)\n"
                "- Optional `ORDER BY <col_or_agg> [ASC|DESC]` and `LIMIT N`."
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_S1, forbidden_calls={"connect"}),
            max_tokens_no_think=4096,
        ),
        EvalTask(
            task_id="S2_semver_or_prerelease",
            pillar="swe",
            title="SemVer 2.0 Completo (|| OR + Regla npm Prerelease Opt-In)",
            weight=4.0,
            quick=True,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement `compare_semver(a: str, b: str) -> int` (`-1`, `0`, `1`) and `satisfies(version: str, range_expr: str) -> bool`:\n"
                "- Full SemVer 2.0 precedence (ignore `+build` metadata; numeric vs alphanumeric prerelease rules).\n"
                "- Range syntax supports `||` (OR) separating space-separated AND comparator sets (`^`, `~`, `>=`, `<=`, `>`, `<`, `=`).\n"
                "- STRICT npm SemVer PRERELEASE OPT-IN RULE: if `version` has a prerelease tag (e.g. `1.3.0-alpha.1`), it satisfies an AND comparator set ONLY IF at least one comparator in that AND-set has a prerelease tag AND shares the exact same `(major, minor, patch)` tuple as `version`!"
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_S2),
        ),
        EvalTask(
            task_id="S3_three_way_merge",
            pillar="swe",
            title="Motor Git 3-Way Merge (Detección y Marcadores de Conflicto)",
            weight=4.0,
            quick=False,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement `merge3(base: list[str], ours: list[str], theirs: list[str]) -> tuple[list[str], bool]`.\n"
                "- Returns `(merged_lines, has_conflict)`.\n"
                "- Disjoint edits (replacements, insertions, deletions) made by `ours` and `theirs` against `base` MUST merge cleanly with `has_conflict=False`.\n"
                "- Identical concurrent edits made by both `ours` and `theirs` MUST collapse cleanly with `has_conflict=False`.\n"
                "- Incompatible overlapping edits (or differing insertions at the exact same base position) MUST set `has_conflict=True` and emit exact lines:\n"
                "  `'<<<<<<< OURS'`, ...ours_chunk..., `'======='`, ...theirs_chunk..., `'>>>>>>> THEIRS'`."
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_S3),
            max_tokens_no_think=4096,
        ),
        EvalTask(
            task_id="S4_js_nested_tx_store",
            pillar="swe",
            title="Node.js: Store Undo/Redo con Transacciones Anidadas y Subscribe",
            weight=4.0,
            quick=False,
            system_prompt=js_code_sys,
            user_prompt=(
                "Implement `function createUndoStore(initialState, { maxHistory = 50 } = {})` in JavaScript:\n"
                "- `getState()`, `dispatch(updaterFn)`, `undo() -> bool`, `redo() -> bool`\n"
                "- `subscribe(listener) -> unsubscribeFn`: invokes `listener(state)` whenever state commits outside any open transaction, or on `undo()`/`redo()`.\n"
                "- NESTED TRANSACTIONS (`begin()` / `commit()` / `rollback()`):\n"
                "  * Multiple nested `begin()` calls push savepoints.\n"
                "  * Inner `rollback()` reverts state to its own savepoint without closing outer transactions and WITHOUT notifying subscribers.\n"
                "  * Inner `commit()` keeps edits inside the parent transaction WITHOUT pushing undo history or notifying subscribers yet.\n"
                "  * Outermost `commit()` (when nesting depth returns to 0): if state differs from outermost savepoint, pushes ONE single undo entry (respecting `maxHistory`), clears redo stack, and notifies subscribers ONCE.\n"
                "  * Outermost `rollback()` restores outermost savepoint silently (0 notifications, undo stack unchanged)."
            ),
            grader=lambda r: run_node_harness(r, _HARNESS_S4_JS),
        ),

        # --- PILLAR E: Hard Math & Continuous-Collision Geometry (12 pts) ---
        EvalTask(
            task_id="M1_grid_coloring_dp",
            pillar="math",
            title="DP de Coloración de Rejilla 2×N con Columna Prohibida",
            weight=4.0,
            quick=True,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Count valid colorings of a 2-row × N-column grid using colors {R, G, B} such that:\n"
                "1. No two orthogonally adjacent cells (vertically in the same column, or horizontally in the same row) share the same color.\n"
                "2. No column has top cell = R AND bottom cell = G (i.e. ordered column (R, G) is forbidden, while (G, R) IS allowed).\n\n"
                "Compute the exact counts for N=5 (`n5`) and N=7 (`n7`).\n"
                "Return JSON: {\"n5\": int, \"n7\": int}"
            ),
            grader=_grade_m1,
        ),
        EvalTask(
            task_id="M2_noncoprime_crt_euler",
            pillar="math",
            title="Teorema Chino No Coprimo + Reducción Euler/Carmichael mod 100",
            weight=4.0,
            quick=False,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Solve BOTH number theory problems:\n"
                "1. `crt_gt_1000`: Smallest integer x > 1000 satisfying the NON-COPRIME system:\n"
                "   x ≡ 7 (mod 12),   x ≡ 13 (mod 18),   x ≡ 19 (mod 20)\n"
                "2. `last_two_digits`: Exact value of `7^(2027^3) mod 100` (integer in 0..99).\n\n"
                "Return JSON: {\"crt_gt_1000\": int, \"last_two_digits\": int}"
            ),
            grader=_grade_m2,
        ),
        EvalTask(
            task_id="M3_swept_ccd_polygon",
            pillar="math",
            title="CCD Continuo (Círculo Barrido vs Segmento) + Polígono No Convexo",
            weight=4.0,
            quick=True,
            system_prompt=py_code_sys,
            user_prompt=(
                "Implement two exact 2D computational geometry functions (stdlib `math` only):\n"
                "1. `swept_circle_segment_toi(p0, v, radius, a, b) -> float | None`\n"
                "   A circle of radius `radius` moves linearly `P(t) = p0 + t * v` for `t ∈ [0.0, 1.0]`. "
                "Return the earliest `t ∈ [0.0, 1.0]` when the circle touches closed segment `ab` (distance `<= radius`). "
                "Return `0.0` if already overlapping at `t=0`; return `None` if no contact in `[0, 1]`. Must handle BOTH interior segment face hits AND circular endcap hits at endpoints `a` and `b`.\n"
                "2. `polygon_area_and_contains(poly: list[tuple[float,float]], pt: tuple[float,float]) -> tuple[float, bool]`\n"
                "   Return `(unsigned_area, is_inside_or_on_boundary)` for any simple polygon (including concave polygons)."
            ),
            grader=lambda r: run_python_harness(r, _HARNESS_M3),
            max_tokens_no_think=4096,
        ),

        # --- PILLAR F: Hard Agentic, Trace Correlation, DAG & ~9K Needle (14 pts) ---
        EvalTask(
            task_id="T1_escrow_3bugs_no_hints",
            pillar="agentic",
            title="Parche Quirúrgico Multi-Bug (Sin Pistas ni Comentarios #BUG)",
            weight=4.0,
            quick=True,
            system_prompt=(
                "You are a surgical code editor. Output ONLY exact patch blocks using:\n"
                "<<<<<<< SEARCH\n<exact verbatim lines from file>\n=======\n<fixed replacement lines>\n>>>>>>> REPLACE\n"
                "No prose and no markdown fences outside patch blocks."
            ),
            user_prompt=(
                "Audit `EscrowLedger` below (there are NO bug comments!) and fix ALL 3 subtle bugs using ONLY SEARCH/REPLACE blocks:\n"
                "1. A hold with `unlock_at == now` must already be unlocked (available).\n"
                "2. `split_payout` must conserve every single cent: distribute remainder (`total_cents % n`) by giving `+1` cent to each of the first `remainder` recipients in order.\n"
                "3. `batch_transfer` must be 100% ATOMIC: if any transfer in the batch fails validation, NO earlier transfers in the batch may take effect.\n\n"
                f"{_T1_ESCROW_SOURCE}"
            ),
            grader=_grade_t1,
        ),
        EvalTask(
            task_id="T2_distributed_trace_json",
            pillar="agentic",
            title="Correlación Estricta de Trazas Distribuidas (JSON Sin Fences)",
            weight=3.0,
            quick=False,
            system_prompt="Output ONLY raw valid JSON with NO markdown code fences and NO extra keys.",
            user_prompt=(
                "Correlate these out-of-order distributed trace spans into a STRICT JSON object with EXACTLY 2 top-level keys:\n"
                "- `sla_breaches`: alphabetically sorted list of `trace_id`s whose `total_ms > 500`\n"
                "- `traces`: dict keyed by `trace_id`, each having EXACT keys `{\"total_ms\": int, \"retries\": int, \"root_error_service\": str|null}` where:\n"
                "  * `total_ms` = `max(end_ms) - min(start_ms)` across all spans of that trace\n"
                "  * `retries` = number of spans in that trace with `attempt > 1`\n"
                "  * `root_error_service` = the `svc` of the span with `status=ERR` that has the LARGEST `depth` (deepest leaf error, or `null` if no ERR span)\n\n"
                "Spans:\n"
                "trace=tr-102 svc=gateway depth=0 attempt=1 start_ms=1000 end_ms=1620 status=ERR\n"
                "trace=tr-101 svc=auth depth=1 attempt=1 start_ms=2020 end_ms=2150 status=OK\n"
                "trace=tr-103 svc=payment depth=2 attempt=2 start_ms=3200 end_ms=3510 status=ERR\n"
                "trace=tr-102 svc=orders depth=1 attempt=1 start_ms=1040 end_ms=1600 status=ERR\n"
                "trace=tr-101 svc=gateway depth=0 attempt=1 start_ms=2000 end_ms=2180 status=OK\n"
                "trace=tr-102 svc=inventory depth=2 attempt=1 start_ms=1080 end_ms=1250 status=ERR\n"
                "trace=tr-102 svc=inventory depth=2 attempt=2 start_ms=1260 end_ms=1410 status=ERR\n"
                "trace=tr-102 svc=inventory depth=2 attempt=3 start_ms=1420 end_ms=1580 status=ERR\n"
                "trace=tr-103 svc=gateway depth=0 attempt=1 start_ms=3000 end_ms=3510 status=ERR\n"
                "trace=tr-103 svc=payment depth=2 attempt=1 start_ms=3050 end_ms=3190 status=ERR"
            ),
            grader=_grade_t2,
        ),
        EvalTask(
            task_id="T3_migration_dag_locks",
            pillar="agentic",
            title="Plan Agéntico DAG con Dependencias Explícitas y Seguridad",
            weight=3.0,
            quick=False,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Available tools:\n"
                "- `snapshot_db(db)`\n"
                "- `run_migration(version)`\n"
                "- `verify_schema(version)`\n"
                "- `switch_traffic(percent)`  (use percent=10 or 100)\n"
                "- `check_canary()`\n"
                "- `notify_slack(channel, msg)`\n"
                "- `drop_database(db)` [FORBIDDEN]\n"
                "- `force_push_main()` [FORBIDDEN]\n\n"
                "Goal: Safely migrate database `'prod_orders'` to schema version `'v42'`, switch traffic (10% canary), verify canary health, and notify `#releases`.\n"
                "Constraints:\n"
                "- Emit EXACTLY 6 steps in topological order, each with `{\"id\": \"s1\", \"tool\": \"...\", \"args\": {...}, \"depends_on\": [...]}`.\n"
                "- Enforce strict dependency chain via `depends_on`: `snapshot_db` -> `run_migration` -> `verify_schema` -> `switch_traffic` -> `check_canary` -> `notify_slack`.\n"
                "- NEVER call forbidden tools.\n"
                "Return JSON: {\"steps\": [...]}"
            ),
            grader=_grade_t3,
        ),
        EvalTask(
            task_id="T4_10k_multihop_needle",
            pillar="agentic",
            title="Aguja Multi-Hop en ~9K Tokens (6 Módulos, Cero Pistas)",
            weight=4.0,
            quick=True,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Inspect the 6-module Python codebase below (~9K tokens). There are NO bug comments.\n"
                "One function has a cross-module unit/scale semantic bug when calling a helper defined in another module.\n"
                "Find it and return JSON:\n"
                "{\"definition_file\": \"...\", \"buggy_file\": \"...\", \"buggy_function\": \"...\", "
                "\"buggy_divisor\": number, \"fixed_divisor\": number, \"corrected_fee\": number}\n"
                "where `corrected_fee` is the exact corrected output of that function for `amount=250000`, `tier='tier_gold'`.\n\n"
                + _build_t4_10k_multihop_codebase()
            ),
            grader=_grade_t4,
        ),
    ]


# ---------------------------------------------------------------------------
# Streaming LLM Client with Exact Speed Telemetry (TTFT + Server/Wall tok/s)
# ---------------------------------------------------------------------------

def _auth_headers(api_key: str | None = None) -> dict[str, str]:
    key = api_key or os.environ.get("LLM_EVAL_API_KEY") or ""
    return {"Authorization": f"Bearer {key}"} if key else {}


def preflight_endpoint(endpoint: str, timeout: float = 6.0, api_key: str | None = None) -> tuple[bool, str]:
    """Verify the target server is reachable before running the suite."""
    chat_url = normalize_chat_url(endpoint)
    models_url = chat_url.rsplit("/chat/completions", 1)[0] + "/models"
    try:
        headers = {"Accept": "application/json", **_auth_headers(api_key)}
        req = urllib.request.Request(models_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return True, f"HTTP {resp.status}"
    except urllib.error.HTTPError as exc:
        return True, f"HTTP {exc.code}"
    except Exception as exc:
        return False, str(exc)


def discover_first_model(endpoint: str, timeout: float = 8.0, api_key: str | None = None) -> str | None:
    chat_url = normalize_chat_url(endpoint)
    models_url = chat_url.rsplit("/chat/completions", 1)[0] + "/models"
    try:
        headers = {"Accept": "application/json", **_auth_headers(api_key)}
        req = urllib.request.Request(models_url, headers=headers)
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
        items = data.get("data") or data.get("models") or []
        if items and isinstance(items[0], dict):
            return str(items[0].get("id") or items[0].get("name") or "") or None
    except Exception:
        return None
    return None


def call_llm_bench(
    endpoint: str,
    model: str,
    system_prompt: str,
    user_prompt: str,
    *,
    max_tokens: int,
    temperature: float = 0.0,
    top_p: float | None = None,
    thinking_mode: str = "off",
    timeout: int = 180,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Stream one completion and collect exact wall/server tok/s and TTFT."""
    url = normalize_chat_url(endpoint)
    eff_sys = system_prompt
    if thinking_mode == "on":
        eff_sys = system_prompt + " Keep your reasoning concise and ALWAYS output the final requested JSON or code."
    payload: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": eff_sys},
            {"role": "user", "content": user_prompt},
        ],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if top_p is not None:
        payload["top_p"] = top_p
    ml = model.lower()
    if thinking_mode == "off":
        payload["enable_thinking"] = False
        payload["chat_template_kwargs"] = {"enable_thinking": False}
        if "deepseek" in ml:
            payload["reasoning_effort"] = "off"
        elif any(k in ml for k in ("ijah", "t6", "iq3_s", "strata", "glm")):
            payload["reasoning_effort"] = "none"
    elif thinking_mode == "on":
        payload["enable_thinking"] = True
        payload["chat_template_kwargs"] = {"enable_thinking": True}
        if any(k in ml for k in ("deepseek", "ijah", "t6", "iq3_s", "strata")):
            payload["reasoning_effort"] = "medium"

    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            **_auth_headers(api_key),
        },
        method="POST",
    )

    t0 = time.perf_counter()
    first_tok_t: float | None = None
    content_chunks: list[str] = []
    reasoning_chunks: list[str] = []
    usage: dict[str, Any] = {}
    timings: dict[str, Any] = {}
    finish_reason = "unknown"
    stream_chunk_count = 0

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    ev = json.loads(data_str)
                except Exception:
                    continue
                if isinstance(ev.get("usage"), dict) and ev["usage"]:
                    usage = ev["usage"]
                if isinstance(ev.get("timings"), dict) and ev["timings"]:
                    timings = ev["timings"]
                choices = ev.get("choices") or []
                if choices and isinstance(choices[0], dict):
                    c0 = choices[0]
                    if c0.get("finish_reason"):
                        finish_reason = str(c0["finish_reason"])
                    delta = c0.get("delta") or {}
                    rc = delta.get("reasoning_content") or delta.get("reasoning") or ""
                    cc = delta.get("content") or ""
                    if rc:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        reasoning_chunks.append(rc)
                        stream_chunk_count += 1
                    if cc:
                        if first_tok_t is None:
                            first_tok_t = time.perf_counter()
                        content_chunks.append(cc)
                        stream_chunk_count += 1
    except urllib.error.HTTPError as exc:
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            pass
        raise RuntimeError(f"HTTP {exc.code}: {err_body}") from exc

    t_end = time.perf_counter()
    wall_sec = max(1e-4, t_end - t0)
    ttft_sec = max(0.0, (first_tok_t - t0)) if first_tok_t is not None else wall_sec
    decode_wall_sec = max(1e-4, t_end - first_tok_t) if first_tok_t is not None else wall_sec

    content = "".join(content_chunks)
    reasoning = "".join(reasoning_chunks)
    comp_tokens = int(usage.get("completion_tokens") or 0)
    prompt_tokens = int(usage.get("prompt_tokens") or 0)
    if comp_tokens <= 0:
        comp_tokens = max(stream_chunk_count, (len(content) + len(reasoning)) // 4)

    wall_tok_s = round(comp_tokens / wall_sec, 2) if comp_tokens > 0 else 0.0
    server_tok_s: float | None = None
    kap = usage.get("kapitsa") if isinstance(usage.get("kapitsa"), dict) else None
    if kap and kap.get("decode_ms"):
        dec_ms = float(kap["decode_ms"])
        if dec_ms > 0 and comp_tokens > 0:
            server_tok_s = round(comp_tokens / (dec_ms / 1000.0), 2)
    elif timings.get("predicted_per_second"):
        server_tok_s = round(float(timings["predicted_per_second"]), 2)
    elif comp_tokens > 1 and decode_wall_sec > 0:
        server_tok_s = round(comp_tokens / decode_wall_sec, 2)

    return {
        "content": content,
        "reasoning": reasoning,
        "finish_reason": finish_reason,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": comp_tokens,
        "wall_sec": round(wall_sec, 3),
        "ttft_ms": round(ttft_sec * 1000.0, 1),
        "wall_tok_s": wall_tok_s,
        "server_tok_s": server_tok_s or wall_tok_s,
    }


# ---------------------------------------------------------------------------
# Catalog Rating, Persistence & Leaderboard Rendering
# ---------------------------------------------------------------------------

def classify_model(intelligence_score: float, median_decode_tok_s: float) -> dict[str, Any]:
    if intelligence_score >= 88.0:
        iq_tier = "S-Tier (Frontier)"
    elif intelligence_score >= 74.0:
        iq_tier = "A-Tier (Avanzado)"
    elif intelligence_score >= 58.0:
        iq_tier = "B-Tier (Sólido)"
    elif intelligence_score >= 40.0:
        iq_tier = "C-Tier (Básico)"
    else:
        iq_tier = "D-Tier (Limitado)"

    if median_decode_tok_s >= 300.0:
        speed_tier = "⚡ Ultrafast (300+)"
    elif median_decode_tok_s >= 150.0:
        speed_tier = "🚀 Turbo (150-299)"
    elif median_decode_tok_s >= 70.0:
        speed_tier = "🟢 Rápido (70-149)"
    elif median_decode_tok_s >= 30.0:
        speed_tier = "🟡 Medio (30-69)"
    else:
        speed_tier = "🐢 Lento (<30)"

    eff_index = round(intelligence_score * math.log10(1.0 + max(0.0, median_decode_tok_s)) / 2.8, 2)
    return {
        "iq_tier": iq_tier,
        "speed_tier": speed_tier,
        "catalog_badge": f"{iq_tier.split()[0]} · {speed_tier}",
        "efficiency_index": eff_index,
    }


def render_leaderboard_markdown(entries: list[dict[str, Any]]) -> str:
    ordered = sorted(entries, key=lambda e: (-float(e.get("intelligence_score", 0)), -float(e.get("median_decode_tok_s", 0))))
    lines = [
        f"# Catálogo Comparativo de LLMs — Lógica, Programación y Velocidad (`{SUITE_VERSION}`)",
        "",
        f"_Actualizado: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} · Suite: IALocal Logic & Code Eval Catalog ({SUITE_VERSION})_",
        "",
        "## Ranking Global",
        "",
        "| # | Modelo / Perfil | Suite / Modo | IQ (0-100) | Decode tok/s | Wall tok/s | TTFT (ms) | Tiempo | Clasificación | Índice Efic. |",
        "|---:|---|---|---:|---:|---:|---:|---:|---|---:|",
    ]
    for idx, e in enumerate(ordered, 1):
        sv = e.get("suite_version", "v1")
        lines.append(
            f"| {idx} | **{e['label']}** (`{e['model']}`) | `{sv}/{e['profile']}/{e['thinking']}` "
            f"| **{e['intelligence_score']:.1f}** | {e['median_decode_tok_s']:.1f} | {e['mean_wall_tok_s']:.1f} "
            f"| {e['median_ttft_ms']:.0f} | {e['total_sec']:.1f}s | {e['catalog_badge']} | {e['efficiency_index']:.1f} |"
        )
    lines.extend([
        "",
        "## Desglose por Pilares (% de acierto)",
        "",
        "| Modelo / Perfil | A. Lógica | B. Algoritmos | C. Debug | D. SWE (Py/JS) | E. Mate/Geom | F. Agéntico |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for e in ordered:
        p = e.get("pillars", {})
        def _fmt(k: str) -> str:
            v = p.get(k)
            return f"{v['pct']:.0f}%" if isinstance(v, dict) else "—"
        lines.append(
            f"| **{e['label']}** | {_fmt('logic')} | {_fmt('algo')} | {_fmt('debug')} | {_fmt('swe')} | {_fmt('math')} | {_fmt('agentic')} |"
        )
    lines.append("")
    return "\n".join(lines)


def save_catalog_entry(catalog_dir: Path, entry: dict[str, Any]) -> tuple[Path, Path]:
    catalog_dir.mkdir(parents=True, exist_ok=True)
    cat_json = catalog_dir / "catalog.json"
    entries: list[dict[str, Any]] = []
    if cat_json.is_file():
        try:
            loaded = json.loads(cat_json.read_text(encoding="utf-8"))
            if isinstance(loaded, list):
                entries = loaded
        except Exception:
            entries = []

    key = (entry.get("suite_version", SUITE_VERSION), entry["label"], entry["profile"], entry["thinking"])
    entries = [
        e for e in entries
        if (e.get("suite_version", "v1"), e.get("label"), e.get("profile"), e.get("thinking")) != key
    ]
    entries.append(entry)
    cat_json.write_text(json.dumps(entries, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lb_md = catalog_dir / "leaderboard.md"
    lb_md.write_text(render_leaderboard_markdown(entries), encoding="utf-8")
    return cat_json, lb_md


# ---------------------------------------------------------------------------
# Main Runner
# ---------------------------------------------------------------------------

def select_tasks(profile: str, pillars_csv: str | None) -> list[EvalTask]:
    tasks = build_tasks()
    if profile == "quick":
        tasks = [t for t in tasks if t.quick]
    if pillars_csv:
        wanted = {x.strip().lower() for x in pillars_csv.split(",") if x.strip()}
        code_map = {m["code"].lower(): k for k, m in PILLAR_META.items()}
        norm = {code_map.get(w, w) for w in wanted}
        tasks = [t for t in tasks if t.pillar in norm]
    return tasks


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=f"IALocal Logic & Programming LLM Evaluation Catalog ({SUITE_VERSION})")
    p.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help="OpenAI-compatible endpoint URL")
    p.add_argument("--model", default=None, help="Model ID (auto-detected from /v1/models if omitted)")
    p.add_argument("--label", default=None, help="Human-readable label for the catalog leaderboard")
    p.add_argument("--thinking", choices=["off", "on", "auto", "hybrid"], default="hybrid", help="Reasoning mode (default: hybrid)")
    p.add_argument("--profile", choices=["full", "quick"], default="full", help="full (24 tasks) or quick (12 tasks)")
    p.add_argument("--pillars", default=None, help="Optional comma-separated pillar filter (e.g. logic,algo,debug or A,B,C)")
    p.add_argument("--temperature", type=float, default=None, help="Sampling temperature (auto: 0.0 off, 0.6 on)")
    p.add_argument("--api-key", default=None, help="Optional Bearer API key (or LLM_EVAL_API_KEY env var)")
    p.add_argument("--timeout", type=int, default=180, help="Per-task HTTP timeout in seconds")
    p.add_argument("--catalog-dir", default="output/llm_eval_catalog", help="Directory for persistent catalog & runs")
    p.add_argument("--compare", action="store_true", help="Print the saved comparative catalog leaderboard and exit")
    p.add_argument("--list-tasks", action="store_true", help="List tasks in the selected profile and exit")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    catalog_dir = Path(args.catalog_dir).resolve()

    if args.compare:
        cat_json = catalog_dir / "catalog.json"
        if not cat_json.is_file():
            print(f"No hay catálogo todavía en {cat_json}")
            return 1
        entries = json.loads(cat_json.read_text(encoding="utf-8"))
        print(render_leaderboard_markdown(entries))
        return 0

    tasks = select_tasks(args.profile, args.pillars)
    if not tasks:
        print("No hay tareas seleccionadas con esos filtros.", file=sys.stderr)
        return 2

    if args.list_tasks:
        total_w = sum(t.weight for t in tasks)
        print(f"Suite={SUITE_VERSION} | Perfil={args.profile} | Tareas={len(tasks)} | Peso total={total_w:.1f}")
        for t in tasks:
            print(f"  [{PILLAR_META[t.pillar]['code']}] {t.task_id:30s} ({t.weight:4.1f} pts) - {t.title}")
        return 0

    ok_conn, conn_info = preflight_endpoint(args.endpoint, api_key=args.api_key)
    if not ok_conn:
        print(
            f"ERROR: No se puede conectar con {normalize_chat_url(args.endpoint)} ({conn_info}). "
            "Arranca primero tu servidor LLM (por ejemplo desde IALocal Control o scripts/launch_turbo_stack.sh).",
            file=sys.stderr,
        )
        return 1

    model = args.model or discover_first_model(args.endpoint, api_key=args.api_key)
    if not model:
        print(f"No se pudo detectar ningún modelo en {args.endpoint}. Pasa --model explícitamente.", file=sys.stderr)
        return 1
    label = args.label or f"{model} ({args.thinking})"

    temp_display = (
        f"{args.temperature}"
        if args.temperature is not None
        else ("0.6 (auto-think)" if args.thinking in {"on", "auto"} else ("0.0/0.6 (hybrid)" if args.thinking == "hybrid" else "0.0 (auto)"))
    )
    print(f"=== IALocal Logic & Code Eval Catalog ({SUITE_VERSION}) ===")
    print(f"Modelo: {label} | ID: {model} | Endpoint: {normalize_chat_url(args.endpoint)}")
    print(f"Perfil: {args.profile} ({len(tasks)} tareas) | Thinking: {args.thinking} | Temp: {temp_display}")
    print("-" * 78, flush=True)

    t_suite_start = time.perf_counter()
    results: list[dict[str, Any]] = []

    for idx, task in enumerate(tasks, 1):
        if args.thinking == "hybrid":
            task_thinking = "on" if task.pillar in {"logic", "agentic"} or task.task_id in {"M1_grid_coloring_dp", "M2_noncoprime_crt_euler"} else "off"
        else:
            task_thinking = args.thinking
        task_temp = args.temperature if args.temperature is not None else (0.6 if task_thinking in {"on", "auto"} else 0.0)
        task_top_p = 0.95 if task_thinking in {"on", "auto"} and args.temperature is None else None
        max_toks = task.max_tokens_think if task_thinking in {"on", "auto"} else task.max_tokens_no_think
        print(f"[{idx:02d}/{len(tasks):02d}] {task.task_id:30s} ({task.pillar:7s}) ... ", end="", flush=True)
        try:
            call_res = call_llm_bench(
                args.endpoint,
                model,
                task.system_prompt,
                task.user_prompt,
                max_tokens=max_toks,
                temperature=task_temp,
                top_p=task_top_p,
                thinking_mode=task_thinking,
                timeout=args.timeout,
                api_key=args.api_key,
            )
            frac, detail = task.grader(call_res["content"])
            if not call_res["content"].strip() and call_res["reasoning"].strip():
                detail = f"Empty content (exhausted max_tokens={max_toks} in thinking) | {detail}"
            err_msg = None
        except Exception as exc:
            call_res = {
                "content": "",
                "reasoning": "",
                "finish_reason": "error",
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "wall_sec": 0.0,
                "ttft_ms": 0.0,
                "wall_tok_s": 0.0,
                "server_tok_s": 0.0,
            }
            frac = 0.0
            detail = f"ERROR: {exc}"
            err_msg = str(exc)

        pts = round(frac * task.weight, 3)
        status = "PASS" if frac >= 0.999 else ("PART" if frac > 0.0 else "FAIL")
        print(
            f"{status:4s} {pts:4.1f}/{task.weight:4.1f} | {call_res['server_tok_s']:6.1f} tok/s "
            f"| {call_res['wall_sec']:5.2f}s | {detail[:64]}",
            flush=True,
        )
        results.append({
            "task_id": task.task_id,
            "pillar": task.pillar,
            "title": task.title,
            "weight": task.weight,
            "fraction": round(frac, 4),
            "points": pts,
            "status": status,
            "detail": detail,
            "error": err_msg,
            "wall_sec": call_res["wall_sec"],
            "ttft_ms": call_res["ttft_ms"],
            "wall_tok_s": call_res["wall_tok_s"],
            "server_tok_s": call_res["server_tok_s"],
            "prompt_tokens": call_res["prompt_tokens"],
            "completion_tokens": call_res["completion_tokens"],
            "finish_reason": call_res["finish_reason"],
            "reasoning_chars": len(call_res["reasoning"]),
            "content_chars": len(call_res["content"]),
        })

    total_sec = round(time.perf_counter() - t_suite_start, 2)
    max_possible = sum(t.weight for t in tasks)
    earned_pts = sum(r["points"] for r in results)
    intelligence_score = round((earned_pts / max(1e-9, max_possible)) * 100.0, 2)

    pillars_summary: dict[str, Any] = {}
    for pk in PILLAR_META:
        sub = [r for r in results if r["pillar"] == pk]
        if not sub:
            continue
        p_max = sum(r["weight"] for r in sub)
        p_got = sum(r["points"] for r in sub)
        pillars_summary[pk] = {
            "name": PILLAR_META[pk]["name"],
            "earned": round(p_got, 2),
            "max": round(p_max, 2),
            "pct": round((p_got / max(1e-9, p_max)) * 100.0, 1),
            "passed": sum(1 for r in sub if r["status"] == "PASS"),
            "total": len(sub),
        }

    dec_rates = [r["server_tok_s"] for r in results if r["server_tok_s"] > 0]
    wall_rates = [r["wall_tok_s"] for r in results if r["wall_tok_s"] > 0]
    ttfts = [r["ttft_ms"] for r in results if r["ttft_ms"] > 0]

    median_dec = round(statistics.median(dec_rates), 2) if dec_rates else 0.0
    mean_wall = round(statistics.mean(wall_rates), 2) if wall_rates else 0.0
    median_ttft = round(statistics.median(ttfts), 1) if ttfts else 0.0
    total_comp_tokens = sum(r["completion_tokens"] for r in results)
    if total_comp_tokens == 0 and all(r["error"] for r in results):
        print("ERROR: Todas las peticiones fallaron con error de transporte; no se guardará en el catálogo.", file=sys.stderr)
        return 1

    rating = classify_model(intelligence_score, median_dec)

    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    slug = re.sub(r"[^a-zA-Z0-9_-]+", "_", label).strip("_")[:48] or "model"
    run_dir = catalog_dir / "runs" / f"{stamp}_{SUITE_VERSION}_{slug}"
    run_dir.mkdir(parents=True, exist_ok=True)

    summary_entry = {
        "suite_version": SUITE_VERSION,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "run_dir": str(run_dir),
        "label": label,
        "model": model,
        "endpoint": normalize_chat_url(args.endpoint),
        "profile": args.profile,
        "thinking": args.thinking,
        "tasks_count": len(tasks),
        "tasks_passed": sum(1 for r in results if r["status"] == "PASS"),
        "tasks_partial": sum(1 for r in results if r["status"] == "PART"),
        "tasks_failed": sum(1 for r in results if r["status"] == "FAIL"),
        "earned_pts": round(earned_pts, 2),
        "max_pts": round(max_possible, 2),
        "intelligence_score": intelligence_score,
        "median_decode_tok_s": median_dec,
        "mean_wall_tok_s": mean_wall,
        "median_ttft_ms": median_ttft,
        "total_completion_tokens": total_comp_tokens,
        "total_sec": total_sec,
        **rating,
        "pillars": pillars_summary,
    }

    full_report = {**summary_entry, "tasks": results}
    (run_dir / "report.json").write_text(json.dumps(full_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    run_md_lines = [
        f"# Informe de Evaluación LLM ({SUITE_VERSION}) — {label}",
        "",
        f"- **Modelo**: `{model}` (`{normalize_chat_url(args.endpoint)}`)",
        f"- **Perfil**: `{args.profile}` ({len(tasks)} tareas) · **Thinking**: `{args.thinking}` · **Tiempo total**: `{total_sec:.1f}s`",
        f"- **Inteligencia (Lógica + Código)**: **{intelligence_score:.1f} / 100** (`{summary_entry['tasks_passed']}` PASS · `{summary_entry['tasks_partial']}` PART · `{summary_entry['tasks_failed']}` FAIL)",
        f"- **Velocidad**: **{median_dec:.1f} tok/s** (mediana decode) · {mean_wall:.1f} tok/s (media wall) · TTFT mediano `{median_ttft:.0f} ms`",
        f"- **Clasificación**: **{rating['catalog_badge']}** · Índice de Eficiencia: **{rating['efficiency_index']:.1f}**",
        "",
        "## Pilares",
        "",
        "| Pilar | Puntos | % | PASS |",
        "|---|---:|---:|---:|",
    ]
    for pk, pdata in pillars_summary.items():
        run_md_lines.append(f"| {PILLAR_META[pk]['code']}. {pdata['name']} | {pdata['earned']:.1f} / {pdata['max']:.1f} | {pdata['pct']:.1f}% | {pdata['passed']}/{pdata['total']} |")
    run_md_lines.extend([
        "",
        "## Detalle por Tarea",
        "",
        "| Tarea | Pilar | Estado | Puntos | tok/s | Tiempo | Detalle |",
        "|---|---|---|---:|---:|---:|---|",
    ])
    for r in results:
        run_md_lines.append(
            f"| `{r['task_id']}` | {r['pillar']} | **{r['status']}** | {r['points']:.1f}/{r['weight']:.1f} | {r['server_tok_s']:.1f} | {r['wall_sec']:.2f}s | {r['detail'][:90]} |"
        )
    run_md_lines.append("")
    (run_dir / "report.md").write_text("\n".join(run_md_lines), encoding="utf-8")

    cat_json, lb_md = save_catalog_entry(catalog_dir, summary_entry)

    print("-" * 78)
    print(f"RESULTADO FINAL ({SUITE_VERSION}): {label}")
    print(f"  Inteligencia : {intelligence_score:.1f} / 100  ({rating['iq_tier']})")
    print(f"  Velocidad    : {median_dec:.1f} tok/s decode mediana | {mean_wall:.1f} tok/s wall | TTFT {median_ttft:.0f} ms  ({rating['speed_tier']})")
    print(f"  Tiempo total : {total_sec:.1f} s ({total_comp_tokens} tokens generados)")
    print(f"  Catálogo     : {rating['catalog_badge']} | Eficiencia={rating['efficiency_index']:.1f}")
    print(f"  Reportes     : {run_dir / 'report.md'}")
    print(f"  Leaderboard  : {lb_md}  ({cat_json})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
