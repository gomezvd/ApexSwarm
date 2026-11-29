"""Unit & sandbox integration tests for ApexSwarm/scripts/apex_brute_fuzzer.py (Block 2)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import apex_brute_fuzzer as abf


GOOD_FUZZER = """
def solve_brute(inp: str) -> str:
    nums = list(map(int, inp.split()))
    return str(sum(nums))

def gen_tests():
    return [
        "1 2",
        "0 0 0",
        "-5 5",
        "10 20 30 40",
        "7",
    ]
"""

BAD_SAMPLE_FUZZER = """
def solve_brute(inp: str) -> str:
    nums = list(map(int, inp.split()))
    return str(sum(nums) + 1)  # Wrong on official samples!

def gen_tests():
    return ["1 2", "3 4"]
"""

CORRECT_SOLUTION = """
import sys
data = sys.stdin.buffer.read().split()
print(sum(int(x) for x in data))
"""

BUGGY_SOLUTION = """
import sys
# Bug: ignores negative numbers and fails on single-element input
nums = list(map(int, sys.stdin.read().split()))
print(sum(x for x in nums if x > 0))
"""


def test_sound_oracle_accepts_valid_fuzzer_and_generates_pairs():
    samples = [("1 2 3\n", "6"), ("10 20\n", "30")]
    res = abf.run_sound_brute_oracle(GOOD_FUZZER, samples, timeout_s=8.0)
    assert res.sound is True
    assert res.samples_passed == 2
    assert res.samples_total == 2
    assert len(res.oracle_pairs) == 5
    assert ("-5 5", "0") in res.oracle_pairs


def test_sound_oracle_rejects_fuzzer_failing_any_sample():
    samples = [("1 2 3\n", "6"), ("10 20\n", "30")]
    res = abf.run_sound_brute_oracle(BAD_SAMPLE_FUZZER, samples, timeout_s=8.0)
    assert res.sound is False
    assert res.oracle_pairs == []
    assert "mismatch" in res.error


def test_sound_oracle_rejects_syntax_error_and_empty_samples():
    res_syn = abf.run_sound_brute_oracle("def solve_brute(:\n", [("1", "1")])
    assert res_syn.sound is False
    assert "SyntaxError" in res_syn.error

    res_empty = abf.run_sound_brute_oracle(GOOD_FUZZER, [])
    assert res_empty.sound is False


def test_eval_candidate_passes_and_extracts_minimal_counterexample():
    samples = [("1 2 3\n", "6")]
    oracle = abf.run_sound_brute_oracle(GOOD_FUZZER, samples, timeout_s=8.0)
    assert oracle.sound is True

    # Correct candidate using sys.stdin.buffer.read() passes 100%
    ok_res = abf.eval_candidate_on_oracle_pairs(CORRECT_SOLUTION, oracle.oracle_pairs, timeout_s=8.0)
    assert ok_res.perfect is True
    assert ok_res.passed == len(oracle.oracle_pairs)
    assert ok_res.minimal_ce is None

    # Buggy candidate fails on "-5 5" -> minimal counterexample extracted cleanly
    bug_res = abf.eval_candidate_on_oracle_pairs(BUGGY_SOLUTION, oracle.oracle_pairs, timeout_s=8.0)
    assert bug_res.perfect is False
    assert bug_res.passed == len(oracle.oracle_pairs) - 1
    assert bug_res.minimal_ce is not None
    assert bug_res.minimal_ce.inp == "-5 5"
    assert bug_res.minimal_ce.expected == "0"
    assert bug_res.minimal_ce.got == "5"


def test_eval_candidate_handles_crash_and_system_exit():
    pairs = [("1 2", "3"), ("4 5", "9")]
    exit_zero_sol = "import sys\nprint(sum(map(int, sys.stdin.read().split())))\nsys.exit(0)\n"
    res_ok = abf.eval_candidate_on_oracle_pairs(exit_zero_sol, pairs, timeout_s=8.0)
    assert res_ok.perfect is True

    crash_sol = "1 / 0\n"
    res_crash = abf.eval_candidate_on_oracle_pairs(crash_sol, pairs, timeout_s=8.0)
    assert res_crash.perfect is False
    assert res_crash.minimal_ce is not None
    assert "ZeroDivisionError" in res_crash.minimal_ce.error


def test_prompt_builders():
    ce = abf.Counterexample(inp="-5 5", expected="0", got="5")
    p_fuzz = abf.build_brute_fuzzer_prompt("Sum integers.", [("1 2", "3")])
    assert "solve_brute" in p_fuzz and "gen_tests" in p_fuzz

    p_surg = abf.build_counterexample_repair_prompt("Sum integers.", BUGGY_SOLUTION, ce, mode="surgical")
    assert "PROVEN MINIMAL COUNTEREXAMPLE" in p_surg and "-5 5" in p_surg

    p_rew = abf.build_counterexample_repair_prompt("Sum integers.", BUGGY_SOLUTION, ce, mode="rewrite")
    assert "first principles" in p_rew

    p_tir = abf.build_inline_tir_repair_prompt(
        "Sum integers.",
        BUGGY_SOLUTION,
        [{"name": "sample_1", "inp": "-5 5", "expected": "0", "got": "5"}],
    )
    assert "EXECUTION FEEDBACK" in p_tir and "sample_1" in p_tir
