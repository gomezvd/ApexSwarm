#!/usr/bin/env python3
"""Sound-Oracle Brute-Force Differential Fuzzer & Inline Wave-1 TIR Helpers.

Implements two high-leverage verification mechanisms for competitive coding
and algorithmic STDIN/STDOUT tasks in ApexSwarm:

  1. **Sound-Oracle Brute-Force Differential Fuzzer**:
     - Executes an LLM-synthesized ``solve_brute(inp: str) -> str`` +
       ``gen_tests() -> list[str]`` inside ``apex_sandbox``.
     - Strictly gated on **100% pass of verbatim official public samples**
       (0% false-positive guarantee: any sample mismatch rejects the oracle).
     - Evaluates fast candidate solutions against verified ``(inp, exp)`` pairs
       inside ``apex_sandbox`` and extracts the **minimal** counterexample
       ``(inp, expected, got)`` (shortest failing input) for targeted repair.
  2. **Zero-Anchoring Inline Wave-1 TIR Self-Repair Prompt Builder**:
     - Feeds a failing slot's *own* public-sample diff or crash traceback back
       into a short surgical repair turn without leaking other slots' code.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Optional, Sequence

try:
    from scripts import apex_sandbox
except ImportError:  # pragma: no cover - direct script execution fallback
    import apex_sandbox  # type: ignore


_ORACLE_MARKER = "__APEX_BRUTE_ORACLE_JSON__:"
_EVAL_MARKER = "__APEX_BRUTE_EVAL_JSON__:"


@dataclass(frozen=True)
class Counterexample:
    inp: str
    expected: str
    got: str
    error: str = ""


@dataclass
class BruteOracleResult:
    sound: bool
    oracle_pairs: list[tuple[str, str]] = field(default_factory=list)
    samples_passed: int = 0
    samples_total: int = 0
    error: str = ""
    elapsed_ms: float = 0.0


@dataclass
class CandidateFuzzResult:
    passed: int
    total: int
    perfect: bool
    minimal_ce: Optional[Counterexample] = None
    runtime_ms: float = 0.0
    error: str = ""


def _check_python_syntax(code: str) -> Optional[str]:
    if not code or not code.strip():
        return "empty source"
    try:
        compile(code, "<candidate>", "exec")
        return None
    except SyntaxError as exc:
        return f"SyntaxError: {exc.msg} (line {exc.lineno})"


def _normalize_output(text: str) -> str:
    lines = [ln.rstrip() for ln in str(text).replace("\r\n", "\n").splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)


_BRUTE_ORACLE_HARNESS = r'''
import json, signal, sys, traceback

FUZZER_SRC = __FUZZER_SRC_JSON__
SAMPLES = __SAMPLES_JSON__
MAX_TESTS = __MAX_TESTS__
PER_CASE_S = __PER_CASE_S__

class _CaseTimeout(Exception):
    pass

def _alarm(_sig, _frame):
    raise _CaseTimeout("case timeout")

def _norm(s):
    lines = [ln.rstrip() for ln in str(s).replace("\r\n", "\n").splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)

def _call_timed(fn, *args, secs=2):
    has_alarm = hasattr(signal, "SIGALRM")
    if has_alarm:
        old = signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(max(1, int(secs)))
    try:
        return fn(*args)
    finally:
        if has_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)

def _main():
    ns = {"__name__": "fuzzer"}
    try:
        exec(compile(FUZZER_SRC, "fuzzer.py", "exec"), ns)
    except Exception as exc:
        print("__ORACLE_MARKER__" + json.dumps({
            "sound": False, "samples_passed": 0, "samples_total": len(SAMPLES),
            "oracle_pairs": [], "error": f"load error: {type(exc).__name__}: {exc}"
        }))
        return

    solve_brute = ns.get("solve_brute")
    gen_tests = ns.get("gen_tests")
    if not callable(solve_brute) or not callable(gen_tests):
        print("__ORACLE_MARKER__" + json.dumps({
            "sound": False, "samples_passed": 0, "samples_total": len(SAMPLES),
            "oracle_pairs": [], "error": "missing callable solve_brute(inp) or gen_tests()"
        }))
        return

    if not SAMPLES:
        print("__ORACLE_MARKER__" + json.dumps({
            "sound": False, "samples_passed": 0, "samples_total": 0,
            "oracle_pairs": [], "error": "no pinned samples to validate oracle soundness"
        }))
        return

    # 1. Strict 100% soundness gate on verbatim official samples
    passed = 0
    for idx, (inp, exp) in enumerate(SAMPLES):
        try:
            got = _call_timed(solve_brute, inp, secs=PER_CASE_S)
        except Exception as exc:
            print("__ORACLE_MARKER__" + json.dumps({
                "sound": False, "samples_passed": passed, "samples_total": len(SAMPLES),
                "oracle_pairs": [], "error": f"sample[{idx}] raised {type(exc).__name__}: {exc}"
            }))
            return
        if _norm(got) != _norm(exp):
            print("__ORACLE_MARKER__" + json.dumps({
                "sound": False, "samples_passed": passed, "samples_total": len(SAMPLES),
                "oracle_pairs": [],
                "error": f"sample[{idx}] mismatch: exp={_norm(exp)[:120]!r} got={_norm(got)[:120]!r}"
            }))
            return
        passed += 1

    # 2. Generate small test inputs and compute brute-force ground truth
    try:
        raw_tests = _call_timed(gen_tests, secs=max(2, PER_CASE_S))
    except Exception as exc:
        print("__ORACLE_MARKER__" + json.dumps({
            "sound": False, "samples_passed": passed, "samples_total": len(SAMPLES),
            "oracle_pairs": [], "error": f"gen_tests raised {type(exc).__name__}: {exc}"
        }))
        return

    if not isinstance(raw_tests, (list, tuple)):
        print("__ORACLE_MARKER__" + json.dumps({
            "sound": False, "samples_passed": passed, "samples_total": len(SAMPLES),
            "oracle_pairs": [], "error": "gen_tests did not return a list/tuple of strings"
        }))
        return

    seen = set()
    pairs = []
    for item in raw_tests:
        if len(pairs) >= MAX_TESTS:
            break
        if not isinstance(item, str) or not item.strip():
            continue
        if item in seen:
            continue
        seen.add(item)
        try:
            out = _call_timed(solve_brute, item, secs=PER_CASE_S)
            if out is None:
                continue
            pairs.append([item, _norm(out)])
        except Exception:
            continue

    print("__ORACLE_MARKER__" + json.dumps({
        "sound": True,
        "samples_passed": passed,
        "samples_total": len(SAMPLES),
        "oracle_pairs": pairs,
        "error": "" if pairs else "sound oracle generated 0 valid pairs",
    }))

_main()
'''


_CAND_EVAL_HARNESS = r'''
import io, json, signal, sys, time

SOLUTION_SRC = __SOLUTION_SRC_JSON__
PAIRS = __PAIRS_JSON__
PER_CASE_S = __PER_CASE_S__

class _CaseTimeout(Exception):
    pass

def _alarm(_sig, _frame):
    raise _CaseTimeout("time limit exceeded")

def _norm(s):
    lines = [ln.rstrip() for ln in str(s).replace("\r\n", "\n").splitlines()]
    while lines and lines[-1] == "":
        lines.pop()
    return "\n".join(lines)

def _run_once(code_obj, inp_text, secs):
    old_in, old_out, old_argv = sys.stdin, sys.stdout, sys.argv
    buf_in = io.TextIOWrapper(io.BytesIO(inp_text.encode("utf-8")), encoding="utf-8")
    buf_out = io.StringIO()
    sys.stdin = buf_in
    sys.stdout = buf_out
    sys.argv = ["solution.py"]
    has_alarm = hasattr(signal, "SIGALRM")
    if has_alarm:
        old_sig = signal.signal(signal.SIGALRM, _alarm)
        signal.alarm(max(1, int(secs)))
    try:
        ns = {"__name__": "__main__"}
        try:
            exec(code_obj, ns)
        except SystemExit as se:
            if se.code not in (None, 0):
                return None, f"SystemExit({se.code})"
        return buf_out.getvalue(), ""
    except _CaseTimeout:
        return None, "TLE"
    except Exception as exc:
        return None, f"{type(exc).__name__}: {exc}"
    finally:
        if has_alarm:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_sig)
        sys.stdin, sys.stdout, sys.argv = old_in, old_out, old_argv

def _main():
    t0 = time.perf_counter()
    try:
        code_obj = compile(SOLUTION_SRC, "solution.py", "exec")
    except SyntaxError as exc:
        print("__EVAL_MARKER__" + json.dumps({
            "passed": 0, "total": len(PAIRS), "runtime_ms": 0.0,
            "ce": None, "error": f"SyntaxError: {exc.msg} (line {exc.lineno})"
        }))
        return

    passed = 0
    best_ce = None
    for inp, exp in PAIRS:
        got_raw, err = _run_once(code_obj, inp, PER_CASE_S)
        if err:
            ce = {"inp": inp[:600], "expected": _norm(exp)[:300], "got": "", "error": err[:200]}
            if best_ce is None or len(inp) < len(best_ce["inp"]):
                best_ce = ce
            continue
        got_norm = _norm(got_raw)
        exp_norm = _norm(exp)
        if got_norm == exp_norm:
            passed += 1
        else:
            ce = {"inp": inp[:600], "expected": exp_norm[:300], "got": got_norm[:300], "error": ""}
            if best_ce is None or len(inp) < len(best_ce["inp"]):
                best_ce = ce

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    print("__EVAL_MARKER__" + json.dumps({
        "passed": passed,
        "total": len(PAIRS),
        "runtime_ms": round(elapsed_ms, 2),
        "ce": best_ce,
        "error": "",
    }))

_main()
'''


def run_sound_brute_oracle(
    fuzzer_code: str,
    pinned_samples: Sequence[tuple[str, str]],
    *,
    timeout_s: float = 12.0,
    per_case_timeout_s: int = 2,
    max_tests: int = 40,
) -> BruteOracleResult:
    """Validate ``solve_brute(inp)`` on 100% of ``pinned_samples`` inside ``apex_sandbox``."""
    t0 = time.perf_counter()
    syn_err = _check_python_syntax(fuzzer_code)
    if syn_err:
        return BruteOracleResult(
            sound=False,
            samples_total=len(pinned_samples),
            error=syn_err,
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )
    if not pinned_samples:
        return BruteOracleResult(
            sound=False,
            samples_total=0,
            error="no pinned samples provided",
            elapsed_ms=(time.perf_counter() - t0) * 1000.0,
        )

    samples_list = [[str(inp), str(exp)] for inp, exp in pinned_samples]
    harness = (
        _BRUTE_ORACLE_HARNESS
        .replace("__FUZZER_SRC_JSON__", json.dumps(fuzzer_code))
        .replace("__SAMPLES_JSON__", json.dumps(samples_list))
        .replace("__MAX_TESTS__", str(int(max_tests)))
        .replace("__PER_CASE_S__", str(max(1, int(per_case_timeout_s))))
        .replace("__ORACLE_MARKER__", _ORACLE_MARKER)
    )
    proc = apex_sandbox.execute(harness, timeout=timeout_s)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    for ln in reversed((proc.stdout or "").splitlines()):
        if ln.startswith(_ORACLE_MARKER):
            try:
                obj = json.loads(ln[len(_ORACLE_MARKER):])
                pairs = [(str(a), str(b)) for a, b in obj.get("oracle_pairs", [])]
                return BruteOracleResult(
                    sound=bool(obj.get("sound")) and len(pairs) > 0,
                    oracle_pairs=pairs,
                    samples_passed=int(obj.get("samples_passed", 0)),
                    samples_total=int(obj.get("samples_total", len(pinned_samples))),
                    error=str(obj.get("error", "")),
                    elapsed_ms=round(elapsed_ms, 2),
                )
            except Exception as exc:
                return BruteOracleResult(
                    sound=False,
                    samples_total=len(pinned_samples),
                    error=f"malformed oracle JSON: {exc}",
                    elapsed_ms=round(elapsed_ms, 2),
                )

    err_tail = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[-240:]
    return BruteOracleResult(
        sound=False,
        samples_total=len(pinned_samples),
        error=f"sandbox failure: {err_tail}",
        elapsed_ms=round(elapsed_ms, 2),
    )


def eval_candidate_on_oracle_pairs(
    solution_code: str,
    oracle_pairs: Sequence[tuple[str, str]],
    *,
    timeout_s: float = 18.0,
    per_case_timeout_s: int = 2,
) -> CandidateFuzzResult:
    """Evaluate a STDIN/STDOUT candidate script against verified brute-force ``(inp, exp)`` pairs."""
    total = len(oracle_pairs)
    if total == 0:
        return CandidateFuzzResult(passed=0, total=0, perfect=True)
    syn_err = _check_python_syntax(solution_code)
    if syn_err:
        return CandidateFuzzResult(passed=0, total=total, perfect=False, error=syn_err)

    pairs_list = [[str(inp), str(exp)] for inp, exp in oracle_pairs]
    harness = (
        _CAND_EVAL_HARNESS
        .replace("__SOLUTION_SRC_JSON__", json.dumps(solution_code))
        .replace("__PAIRS_JSON__", json.dumps(pairs_list))
        .replace("__PER_CASE_S__", str(max(1, int(per_case_timeout_s))))
        .replace("__EVAL_MARKER__", _EVAL_MARKER)
    )
    proc = apex_sandbox.execute(harness, timeout=timeout_s)

    for ln in reversed((proc.stdout or "").splitlines()):
        if ln.startswith(_EVAL_MARKER):
            try:
                obj = json.loads(ln[len(_EVAL_MARKER):])
                passed = int(obj.get("passed", 0))
                tot = int(obj.get("total", total))
                ce_raw = obj.get("ce")
                ce = (
                    Counterexample(
                        inp=str(ce_raw.get("inp", "")),
                        expected=str(ce_raw.get("expected", "")),
                        got=str(ce_raw.get("got", "")),
                        error=str(ce_raw.get("error", "")),
                    )
                    if isinstance(ce_raw, dict)
                    else None
                )
                return CandidateFuzzResult(
                    passed=passed,
                    total=tot,
                    perfect=(passed == tot and tot > 0),
                    minimal_ce=ce,
                    runtime_ms=float(obj.get("runtime_ms", 0.0)),
                    error=str(obj.get("error", "")),
                )
            except Exception as exc:
                return CandidateFuzzResult(passed=0, total=total, perfect=False, error=f"parse error: {exc}")

    err_tail = (proc.stderr or proc.stdout or f"exit={proc.returncode}").strip()[-240:]
    return CandidateFuzzResult(
        passed=0,
        total=total,
        perfect=False,
        minimal_ce=Counterexample(
            inp=pairs_list[0][0][:400],
            expected=_normalize_output(pairs_list[0][1])[:200],
            got="",
            error=err_tail,
        ),
        error=err_tail,
    )


def build_brute_fuzzer_prompt(problem: str, pinned_samples: Sequence[tuple[str, str]]) -> str:
    """Build prompt to synthesize a simple, rock-solid ``solve_brute(inp)`` + ``gen_tests()``."""
    sample_preview = ""
    for i, (inp, exp) in enumerate(pinned_samples[:3], 1):
        sample_preview += f"\n--- Sample {i} Input ---\n{inp[:400]}\n--- Sample {i} Expected ---\n{exp[:200]}\n"
    return (
        "Write a self-contained Python 3 differential fuzzer module with EXACTLY TWO functions:\n"
        "1. `def solve_brute(inp: str) -> str:` — a dead-simple, obviously correct brute-force / direct-simulation "
        "solver for small inputs (clarity > speed; MUST pass all official samples verbatim).\n"
        "2. `def gen_tests() -> list[str]:` — deterministically (seed=42) generate 25-35 SMALL valid test inputs "
        "covering edge cases (N=1, N=2, ties, zeros, min/max small bounds, tricky structures) where `solve_brute` finishes in <0.1s.\n"
        "Do NOT execute anything at import time. Output ONLY one fenced ```python``` block.\n"
        f"{sample_preview}\n"
        f"PROBLEM:\n{problem.strip()}\n"
    )


def build_counterexample_repair_prompt(
    problem: str,
    candidate_code: str,
    ce: Counterexample,
    *,
    mode: str = "surgical",
) -> str:
    """Build a targeted repair prompt grounded in a proven minimal counterexample."""
    detail = (
        f"PROVEN MINIMAL COUNTEREXAMPLE (from sample-verified brute-force oracle):\n"
        f"INPUT:\n{ce.inp}\n\n"
        f"EXPECTED OUTPUT:\n{ce.expected}\n\n"
        f"YOUR OUTPUT / ERROR:\n{ce.error if ce.error else ce.got}\n"
    )
    if mode == "rewrite":
        task = (
            "Your previous algorithm fails on this proven counterexample. Rethink the invariant/algorithm cleanly "
            "from first principles while keeping optimal time/space complexity for maximum constraints. "
            "Do NOT hardcode test inputs. Output ONLY one complete fenced ```python``` block."
        )
    else:
        task = (
            "Fix the exact boundary, indexing, or algorithmic bug exposed by this proven counterexample "
            "while preserving optimal time/space complexity for maximum constraints. "
            "Do NOT hardcode test inputs. Output ONLY one complete fenced ```python``` block."
        )
    return (
        f"PROBLEM:\n{problem.strip()}\n\n"
        f"PREVIOUS SOLUTION:\n```python\n{candidate_code[:7500]}\n```\n\n"
        f"{detail}\n"
        f"TASK: {task}\n"
    )


def build_inline_tir_repair_prompt(
    problem: str,
    candidate_code: str,
    sample_diffs: Sequence[dict[str, str]],
    *,
    stdin_mode: bool = True,
) -> str:
    """Build a zero-anchoring inline Wave-1 TIR repair prompt for a failing candidate."""
    diag_lines: list[str] = []
    for d in list(sample_diffs)[:3]:
        name = d.get("name", "sample")
        err = d.get("error", "")
        exp = d.get("expected", "")
        got = d.get("got", "")
        inp = d.get("inp", "")
        if err:
            diag_lines.append(f"FAILED {name}: {err[:350]}")
        else:
            block = f"FAILED {name}: expected={exp[:200]!r} got={got[:200]!r}"
            if inp:
                block += f"\nINPUT:\n{inp[:300]}"
            diag_lines.append(block)

    io_note = (
        "Complete standalone Python 3 STDIN/STDOUT script."
        if stdin_mode
        else "Complete Python 3 solution matching the required signature."
    )
    return (
        f"PROBLEM:\n{problem.strip()}\n\n"
        f"YOUR PREVIOUS IMPLEMENTATION:\n```python\n{candidate_code[:7500]}\n```\n\n"
        "EXECUTION FEEDBACK (YOUR OWN RUN ONLY):\n"
        + "\n\n".join(diag_lines)
        + f"\n\nTASK: Fix the exact algorithmic or implementation bug cleanly ({io_note} "
        "Do NOT hardcode sample outputs). Ensure optimal time/space complexity for maximum constraints. "
        "Output ONLY one complete fenced ```python``` block."
    )
