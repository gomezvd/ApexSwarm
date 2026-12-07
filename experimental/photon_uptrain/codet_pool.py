"""PhotonCodeTPool: 16-Lane Concurrent CodeT Test & Fuzzer Generator + Sandbox Filter."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
import textwrap
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import mlx.core as mx
from mlx_lm.models.cache import KVCache

from .model import (
    PHOTONUptrainLM,
    cache_active_nbytes,
    cache_allocated_nbytes,
    sample_next_tokens,
)


_BLOCKED_MODULES = frozenset(
    {
        "socket",
        "_socket",
        "ssl",
        "_ssl",
        "urllib",
        "http",
        "ftplib",
        "smtplib",
        "subprocess",
        "shutil",
        "ctypes",
        "_ctypes",
        "multiprocessing",
        "webbrowser",
        "pathlib",
    }
)

_BLOCKED_CALLS = frozenset({"eval", "exec", "compile", "__import__", "open", "input"})


@dataclass
class CodeTTask:
    name: str
    func_name: str
    reference_code: str
    buggy_variants: List[str] = field(default_factory=list)
    lane_hints: List[str] = field(default_factory=list)


@dataclass
class CandidateTestResult:
    lane_id: int
    raw_generation: str
    extracted_code: str
    raw_ast_valid: bool
    ast_valid: bool
    ast_error: str
    has_assertion: bool
    sandbox_passed: bool
    sandbox_error: str
    elapsed_ms: float
    unique_assertions: List[str] = field(default_factory=list)
    killed_mutants: int = 0
    killed_mutant_indices: List[int] = field(default_factory=list)


@dataclass
class CodeTPoolReport:
    task_name: str
    n_lanes: int
    recgen_stats: Dict[str, Any]
    candidates: List[CandidateTestResult]
    raw_ast_valid_count: int
    ast_valid_count: int
    ast_valid_rate: float
    passing_count: int
    passing_rate: float
    unique_edge_cases: List[str]
    mutants_killed: int
    mutants_total: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_name": self.task_name,
            "n_lanes": self.n_lanes,
            "recgen_stats": self.recgen_stats,
            "raw_ast_valid_count": self.raw_ast_valid_count,
            "ast_valid_count": self.ast_valid_count,
            "ast_valid_rate": round(self.ast_valid_rate, 4),
            "passing_count": self.passing_count,
            "passing_rate": round(self.passing_rate, 4),
            "unique_edge_cases_count": len(self.unique_edge_cases),
            "unique_edge_cases": self.unique_edge_cases[:32],
            "mutants_killed": self.mutants_killed,
            "mutants_total": self.mutants_total,
            "mutant_kill_rate": round(self.mutants_killed / max(self.mutants_total, 1), 4),
            "candidates": [asdict(c) for c in self.candidates],
        }


# 10 STRICTLY HELD-OUT benchmark tasks (3 realistic mutants each = 30 mutants total).
# None of these function names or implementations ever appear in uptraining!
SAMPLE_CODET_TASKS: List[CodeTTask] = [
    CodeTTask(
        name="clamp_value",
        func_name="clamp_value",
        reference_code=textwrap.dedent(
            """\
            def clamp_value(x: int, lo: int, hi: int) -> int:
                if lo > hi:
                    raise ValueError("lo must be <= hi")
                if x < lo:
                    return lo
                if x > hi:
                    return hi
                return x
            """
        ),
        buggy_variants=[
            # Mutant 0: forgets upper bound check
            textwrap.dedent(
                """\
                def clamp_value(x: int, lo: int, hi: int) -> int:
                    if lo > hi:
                        raise ValueError("lo must be <= hi")
                    return lo if x < lo else x
                """
            ),
            # Mutant 1: forgets lo > hi ValueError guard
            textwrap.dedent(
                """\
                def clamp_value(x: int, lo: int, hi: int) -> int:
                    return max(lo, min(x, hi))
                """
            ),
            # Mutant 2: forgets lower bound check
            textwrap.dedent(
                """\
                def clamp_value(x: int, lo: int, hi: int) -> int:
                    if lo > hi:
                        raise ValueError("lo must be <= hi")
                    return hi if x > hi else x
                """
            ),
        ],
        lane_hints=[
            "def test_clamp_basic():\n    assert clamp_value",
            "def test_clamp_lower_bound():\n    assert clamp_value",
            "def test_clamp_upper_bound():\n    assert clamp_value",
            "def test_clamp_negative():\n    assert clamp_value",
            "def test_clamp_zero():\n    assert clamp_value",
            "def test_clamp_equal_bounds():\n    assert clamp_value",
            "def test_clamp_invalid_bounds():\n    with pytest.raises(ValueError):\n        clamp_value",
            "def test_clamp_edge_cases():\n    assert clamp_value",
        ],
    ),
    CodeTTask(
        name="run_length_encode",
        func_name="run_length_encode",
        reference_code=textwrap.dedent(
            """\
            def run_length_encode(s: str) -> list[tuple[str, int]]:
                if not s:
                    return []
                out: list[tuple[str, int]] = []
                cur = s[0]
                count = 1
                for ch in s[1:]:
                    if ch == cur:
                        count += 1
                    else:
                        out.append((cur, count))
                        cur = ch
                        count = 1
                out.append((cur, count))
                return out
            """
        ),
        buggy_variants=[
            # Mutant 0: drops final run
            textwrap.dedent(
                """\
                def run_length_encode(s: str) -> list[tuple[str, int]]:
                    if not s:
                        return []
                    out = []
                    cur, count = s[0], 1
                    for ch in s[1:]:
                        if ch == cur:
                            count += 1
                        else:
                            out.append((cur, count))
                            cur, count = ch, 1
                    return out
                """
            ),
            # Mutant 1: crashes on empty string
            textwrap.dedent(
                """\
                def run_length_encode(s: str) -> list[tuple[str, int]]:
                    out = []
                    cur, count = s[0], 1
                    for ch in s[1:]:
                        if ch == cur:
                            count += 1
                        else:
                            out.append((cur, count))
                            cur, count = ch, 1
                    out.append((cur, count))
                    return out
                """
            ),
            # Mutant 2: starts count at 0 (off-by-one on runs)
            textwrap.dedent(
                """\
                def run_length_encode(s: str) -> list[tuple[str, int]]:
                    if not s:
                        return []
                    out = []
                    cur, count = s[0], 0
                    for ch in s[1:]:
                        if ch == cur:
                            count += 1
                        else:
                            out.append((cur, count))
                            cur, count = ch, 1
                    out.append((cur, count))
                    return out
                """
            ),
        ],
        lane_hints=[
            "def test_rle_basic():\n    assert run_length_encode",
            "def test_rle_empty():\n    assert run_length_encode",
            "def test_rle_single_char():\n    assert run_length_encode",
            "def test_rle_alternating():\n    assert run_length_encode",
            "def test_rle_repeated():\n    assert run_length_encode",
            "def test_rle_spaces():\n    assert run_length_encode",
            "def test_rle_digits():\n    assert run_length_encode",
            "def test_rle_edges():\n    assert run_length_encode",
        ],
    ),
    CodeTTask(
        name="merge_sorted_unique",
        func_name="merge_sorted_unique",
        reference_code=textwrap.dedent(
            """\
            def merge_sorted_unique(a: list[int], b: list[int]) -> list[int]:
                i = j = 0
                out: list[int] = []
                while i < len(a) and j < len(b):
                    if a[i] <= b[j]:
                        val = a[i]
                        i += 1
                    else:
                        val = b[j]
                        j += 1
                    if not out or out[-1] != val:
                        out.append(val)
                for tail in (a[i:], b[j:]):
                    for val in tail:
                        if not out or out[-1] != val:
                            out.append(val)
                return out
            """
        ),
        buggy_variants=[
            # Mutant 0: forgets deduplication
            textwrap.dedent(
                """\
                def merge_sorted_unique(a: list[int], b: list[int]) -> list[int]:
                    return sorted(a + b)
                """
            ),
            # Mutant 1: returns [] when either list is empty
            textwrap.dedent(
                """\
                def merge_sorted_unique(a: list[int], b: list[int]) -> list[int]:
                    if not a or not b:
                        return []
                    return sorted(set(a) | set(b))
                """
            ),
            # Mutant 2: returns intersection instead of union
            textwrap.dedent(
                """\
                def merge_sorted_unique(a: list[int], b: list[int]) -> list[int]:
                    return sorted(set(a) & set(b))
                """
            ),
        ],
        lane_hints=[
            "def test_merge_basic():\n    assert merge_sorted_unique",
            "def test_merge_empty():\n    assert merge_sorted_unique",
            "def test_merge_duplicates():\n    assert merge_sorted_unique",
            "def test_merge_negative():\n    assert merge_sorted_unique",
            "def test_merge_disjoint():\n    assert merge_sorted_unique",
            "def test_merge_identical():\n    assert merge_sorted_unique",
            "def test_merge_single():\n    assert merge_sorted_unique",
            "def test_merge_edges():\n    assert merge_sorted_unique",
        ],
    ),
    CodeTTask(
        name="safe_divide_list",
        func_name="safe_divide_list",
        reference_code=textwrap.dedent(
            """\
            def safe_divide_list(nums: list[float], denom: float) -> list[float]:
                if denom == 0:
                    raise ZeroDivisionError("division by zero")
                return [x / denom for x in nums]
            """
        ),
        buggy_variants=[
            # Mutant 0: floor division instead of float division
            textwrap.dedent(
                """\
                def safe_divide_list(nums: list[float], denom: float) -> list[float]:
                    if denom == 0:
                        raise ZeroDivisionError("division by zero")
                    return [x // denom for x in nums]
                """
            ),
            # Mutant 1: returns [] instead of raising ZeroDivisionError
            textwrap.dedent(
                """\
                def safe_divide_list(nums: list[float], denom: float) -> list[float]:
                    if denom == 0:
                        return []
                    return [x / denom for x in nums]
                """
            ),
            # Mutant 2: wrong sign (negates result)
            textwrap.dedent(
                """\
                def safe_divide_list(nums: list[float], denom: float) -> list[float]:
                    if denom == 0:
                        raise ZeroDivisionError("division by zero")
                    return [-x / denom for x in nums]
                """
            ),
        ],
        lane_hints=[
            "def test_safe_divide_basic():\n    assert safe_divide_list",
            "def test_safe_divide_empty():\n    assert safe_divide_list",
            "def test_safe_divide_negative():\n    assert safe_divide_list",
            "def test_safe_divide_float():\n    assert safe_divide_list",
            "def test_safe_divide_zero_raises():\n    with pytest.raises(ZeroDivisionError):\n        safe_divide_list",
            "def test_safe_divide_one():\n    assert safe_divide_list",
            "def test_safe_divide_zeros_num():\n    assert safe_divide_list",
            "def test_safe_divide_edges():\n    assert safe_divide_list",
        ],
    ),
    CodeTTask(
        name="longest_increasing_run",
        func_name="longest_increasing_run",
        reference_code=textwrap.dedent(
            """\
            def longest_increasing_run(nums: list[int]) -> int:
                if not nums:
                    return 0
                best = 1
                cur = 1
                for i in range(1, len(nums)):
                    if nums[i] > nums[i - 1]:
                        cur += 1
                        if cur > best:
                            best = cur
                    else:
                        cur = 1
                return best
            """
        ),
        buggy_variants=[
            # Mutant 0: uses >= instead of strict >
            textwrap.dedent(
                """\
                def longest_increasing_run(nums: list[int]) -> int:
                    if not nums:
                        return 0
                    best = 1
                    cur = 1
                    for i in range(1, len(nums)):
                        if nums[i] >= nums[i - 1]:
                            cur += 1
                            if cur > best:
                                best = cur
                        else:
                            cur = 1
                    return best
                """
            ),
            # Mutant 1: returns 1 instead of 0 for empty list
            textwrap.dedent(
                """\
                def longest_increasing_run(nums: list[int]) -> int:
                    best = 1
                    cur = 1
                    for i in range(1, len(nums)):
                        if nums[i] > nums[i - 1]:
                            cur += 1
                            best = max(best, cur)
                        else:
                            cur = 1
                    return best
                """
            ),
            # Mutant 2: only updates best on reset (misses run at end of list)
            textwrap.dedent(
                """\
                def longest_increasing_run(nums: list[int]) -> int:
                    if not nums:
                        return 0
                    best = 1
                    cur = 1
                    for i in range(1, len(nums)):
                        if nums[i] > nums[i - 1]:
                            cur += 1
                        else:
                            best = max(best, cur)
                            cur = 1
                    return best
                """
            ),
        ],
        lane_hints=[
            "def test_inc_run_basic():\n    assert longest_increasing_run",
            "def test_inc_run_empty():\n    assert longest_increasing_run",
            "def test_inc_run_single():\n    assert longest_increasing_run",
            "def test_inc_run_equal_values():\n    assert longest_increasing_run",
            "def test_inc_run_strictly_ascending():\n    assert longest_increasing_run",
            "def test_inc_run_descending():\n    assert longest_increasing_run",
            "def test_inc_run_negative():\n    assert longest_increasing_run",
            "def test_inc_run_edges():\n    assert longest_increasing_run",
        ],
    ),
    CodeTTask(
        name="word_wrap",
        func_name="word_wrap",
        reference_code=textwrap.dedent(
            """\
            def word_wrap(text: str, width: int) -> list[str]:
                if width <= 0:
                    raise ValueError("width must be positive")
                words = text.split()
                if not words:
                    return []
                lines: list[str] = [words[0]]
                for word in words[1:]:
                    if len(lines[-1]) + 1 + len(word) <= width:
                        lines[-1] = f"{lines[-1]} {word}"
                    else:
                        lines.append(word)
                return lines
            """
        ),
        buggy_variants=[
            # Mutant 0: strict < instead of <= width (off-by-one)
            textwrap.dedent(
                """\
                def word_wrap(text: str, width: int) -> list[str]:
                    if width <= 0:
                        raise ValueError("width must be positive")
                    words = text.split()
                    if not words:
                        return []
                    lines = [words[0]]
                    for word in words[1:]:
                        if len(lines[-1]) + 1 + len(word) < width:
                            lines[-1] = f"{lines[-1]} {word}"
                        else:
                            lines.append(word)
                    return lines
                """
            ),
            # Mutant 1: returns [] instead of raising ValueError on width <= 0
            textwrap.dedent(
                """\
                def word_wrap(text: str, width: int) -> list[str]:
                    if width <= 0:
                        return []
                    words = text.split()
                    if not words:
                        return []
                    lines = [words[0]]
                    for word in words[1:]:
                        if len(lines[-1]) + 1 + len(word) <= width:
                            lines[-1] = f"{lines[-1]} {word}"
                        else:
                            lines.append(word)
                    return lines
                """
            ),
            # Mutant 2: puts every word on its own line
            textwrap.dedent(
                """\
                def word_wrap(text: str, width: int) -> list[str]:
                    if width <= 0:
                        raise ValueError("width must be positive")
                    return text.split()
                """
            ),
        ],
        lane_hints=[
            "def test_word_wrap_basic():\n    assert word_wrap",
            "def test_word_wrap_empty():\n    assert word_wrap",
            "def test_word_wrap_exact_width():\n    assert word_wrap",
            "def test_word_wrap_single_word():\n    assert word_wrap",
            "def test_word_wrap_invalid_width():\n    with pytest.raises(ValueError):\n        word_wrap",
            "def test_word_wrap_wide():\n    assert word_wrap",
            "def test_word_wrap_spaces():\n    assert word_wrap",
            "def test_word_wrap_edges():\n    assert word_wrap",
        ],
    ),
    CodeTTask(
        name="interval_intersection",
        func_name="interval_intersection",
        reference_code=textwrap.dedent(
            """\
            def interval_intersection(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int] | None:
                if a[0] > a[1] or b[0] > b[1]:
                    raise ValueError("invalid interval")
                lo = max(a[0], b[0])
                hi = min(a[1], b[1])
                if lo > hi:
                    return None
                return (lo, hi)
            """
        ),
        buggy_variants=[
            # Mutant 0: rejects touching boundary intervals (lo >= hi)
            textwrap.dedent(
                """\
                def interval_intersection(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int] | None:
                    if a[0] > a[1] or b[0] > b[1]:
                        raise ValueError("invalid interval")
                    lo = max(a[0], b[0])
                    hi = min(a[1], b[1])
                    if lo >= hi:
                        return None
                    return (lo, hi)
                """
            ),
            # Mutant 1: skips invalid interval check
            textwrap.dedent(
                """\
                def interval_intersection(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int] | None:
                    lo = max(a[0], b[0])
                    hi = min(a[1], b[1])
                    return None if lo > hi else (lo, hi)
                """
            ),
            # Mutant 2: returns bounding box instead of intersection
            textwrap.dedent(
                """\
                def interval_intersection(a: tuple[int, int], b: tuple[int, int]) -> tuple[int, int] | None:
                    if a[0] > a[1] or b[0] > b[1]:
                        raise ValueError("invalid interval")
                    return (min(a[0], b[0]), max(a[1], b[1]))
                """
            ),
        ],
        lane_hints=[
            "def test_interval_overlap():\n    assert interval_intersection",
            "def test_interval_disjoint():\n    assert interval_intersection",
            "def test_interval_touching():\n    assert interval_intersection",
            "def test_interval_contained():\n    assert interval_intersection",
            "def test_interval_negative():\n    assert interval_intersection",
            "def test_interval_identical():\n    assert interval_intersection",
            "def test_interval_invalid():\n    with pytest.raises(ValueError):\n        interval_intersection",
            "def test_interval_edges():\n    assert interval_intersection",
        ],
    ),
    CodeTTask(
        name="caesar_shift",
        func_name="caesar_shift",
        reference_code=textwrap.dedent(
            """\
            def caesar_shift(text: str, shift: int) -> str:
                out: list[str] = []
                for ch in text:
                    if "a" <= ch <= "z":
                        out.append(chr((ord(ch) - ord("a") + shift) % 26 + ord("a")))
                    elif "A" <= ch <= "Z":
                        out.append(chr((ord(ch) - ord("A") + shift) % 26 + ord("A")))
                    else:
                        out.append(ch)
                return "".join(out)
            """
        ),
        buggy_variants=[
            # Mutant 0: forgets modulo wrap on alphabet
            textwrap.dedent(
                """\
                def caesar_shift(text: str, shift: int) -> str:
                    out = []
                    for ch in text:
                        if "a" <= ch <= "z":
                            out.append(chr(ord(ch) + shift))
                        elif "A" <= ch <= "Z":
                            out.append(chr(ord(ch) + shift))
                        else:
                            out.append(ch)
                    return "".join(out)
                """
            ),
            # Mutant 1: lowercases uppercase letters
            textwrap.dedent(
                """\
                def caesar_shift(text: str, shift: int) -> str:
                    out = []
                    for ch in text.lower():
                        if "a" <= ch <= "z":
                            out.append(chr((ord(ch) - ord("a") + shift) % 26 + ord("a")))
                        else:
                            out.append(ch)
                    return "".join(out)
                """
            ),
            # Mutant 2: wrong direction (subtracts shift)
            textwrap.dedent(
                """\
                def caesar_shift(text: str, shift: int) -> str:
                    out = []
                    for ch in text:
                        if "a" <= ch <= "z":
                            out.append(chr((ord(ch) - ord("a") - shift) % 26 + ord("a")))
                        elif "A" <= ch <= "Z":
                            out.append(chr((ord(ch) - ord("A") - shift) % 26 + ord("A")))
                        else:
                            out.append(ch)
                    return "".join(out)
                """
            ),
        ],
        lane_hints=[
            "def test_caesar_basic():\n    assert caesar_shift",
            "def test_caesar_wrap():\n    assert caesar_shift",
            "def test_caesar_uppercase():\n    assert caesar_shift",
            "def test_caesar_negative():\n    assert caesar_shift",
            "def test_caesar_zero():\n    assert caesar_shift",
            "def test_caesar_punctuation():\n    assert caesar_shift",
            "def test_caesar_empty():\n    assert caesar_shift",
            "def test_caesar_edges():\n    assert caesar_shift",
        ],
    ),
    CodeTTask(
        name="second_largest",
        func_name="second_largest",
        reference_code=textwrap.dedent(
            """\
            def second_largest(nums: list[int]) -> int | None:
                unique = sorted(set(nums))
                if len(unique) < 2:
                    return None
                return unique[-2]
            """
        ),
        buggy_variants=[
            # Mutant 0: forgets deduplication
            textwrap.dedent(
                """\
                def second_largest(nums: list[int]) -> int | None:
                    if len(nums) < 2:
                        return None
                    return sorted(nums)[-2]
                """
            ),
            # Mutant 1: crashes on empty or single-element list
            textwrap.dedent(
                """\
                def second_largest(nums: list[int]) -> int | None:
                    return sorted(set(nums))[-2]
                """
            ),
            # Mutant 2: returns largest instead of second largest
            textwrap.dedent(
                """\
                def second_largest(nums: list[int]) -> int | None:
                    unique = sorted(set(nums))
                    if len(unique) < 2:
                        return None
                    return unique[-1]
                """
            ),
        ],
        lane_hints=[
            "def test_second_largest_basic():\n    assert second_largest",
            "def test_second_largest_empty():\n    assert second_largest",
            "def test_second_largest_single():\n    assert second_largest",
            "def test_second_largest_duplicates():\n    assert second_largest",
            "def test_second_largest_all_equal():\n    assert second_largest",
            "def test_second_largest_negative():\n    assert second_largest",
            "def test_second_largest_two_items():\n    assert second_largest",
            "def test_second_largest_edges():\n    assert second_largest",
        ],
    ),
    CodeTTask(
        name="parse_key_values",
        func_name="parse_key_values",
        reference_code=textwrap.dedent(
            """\
            def parse_key_values(text: str) -> dict[str, str]:
                result: dict[str, str] = {}
                for part in text.split(";"):
                    item = part.strip()
                    if not item:
                        continue
                    if "=" not in item:
                        raise ValueError(f"missing '=' in {item}")
                    key, val = item.split("=", 1)
                    key = key.strip()
                    if not key:
                        raise ValueError("empty key")
                    result[key] = val.strip()
                return result
            """
        ),
        buggy_variants=[
            # Mutant 0: fails on empty segments / trailing semicolon
            textwrap.dedent(
                """\
                def parse_key_values(text: str) -> dict[str, str]:
                    result = {}
                    for part in text.split(";"):
                        key, val = part.split("=", 1)
                        result[key.strip()] = val.strip()
                    return result
                """
            ),
            # Mutant 1: does not strip whitespace around keys/values
            textwrap.dedent(
                """\
                def parse_key_values(text: str) -> dict[str, str]:
                    result = {}
                    for part in text.split(";"):
                        if not part.strip():
                            continue
                        if "=" not in part:
                            raise ValueError("missing '='")
                        key, val = part.split("=", 1)
                        if not key.strip():
                            raise ValueError("empty key")
                        result[key] = val
                    return result
                """
            ),
            # Mutant 2: ignores invalid segments instead of raising ValueError
            textwrap.dedent(
                """\
                def parse_key_values(text: str) -> dict[str, str]:
                    result = {}
                    for part in text.split(";"):
                        item = part.strip()
                        if "=" not in item:
                            continue
                        key, val = item.split("=", 1)
                        key = key.strip()
                        if key:
                            result[key] = val.strip()
                    return result
                """
            ),
        ],
        lane_hints=[
            "def test_parse_kv_basic():\n    assert parse_key_values",
            "def test_parse_kv_empty():\n    assert parse_key_values",
            "def test_parse_kv_spaces():\n    assert parse_key_values",
            "def test_parse_kv_trailing_semi():\n    assert parse_key_values",
            "def test_parse_kv_equals_in_val():\n    assert parse_key_values",
            "def test_parse_kv_invalid():\n    with pytest.raises(ValueError):\n        parse_key_values",
            "def test_parse_kv_empty_key():\n    with pytest.raises(ValueError):\n        parse_key_values",
            "def test_parse_kv_edges():\n    assert parse_key_values",
        ],
    ),
]

HELD_OUT_FUNC_NAMES: frozenset[str] = frozenset(t.func_name for t in SAMPLE_CODET_TASKS)


def _strip_code_fences(text: str) -> str:
    if "```" not in text:
        return text
    parts = text.split("```")
    if len(parts) >= 2:
        body = parts[1]
        if body.startswith("python"):
            body = body[len("python") :]
        return body.strip("\r\n")
    return text.replace("```", "")


def extract_test_snippet(raw_continuation: str, hint_prefix: str = "") -> Tuple[str, bool]:
    cleaned = _strip_code_fences(raw_continuation)
    combined = f"{hint_prefix}{cleaned}"
    # Trim cleanly before any subsequent top-level def/class so each lane yields 1 focused test
    raw_lines = combined.splitlines()
    scoped: List[str] = []
    for idx, ln in enumerate(raw_lines):
        if idx > 0 and (ln.startswith("def ") or ln.startswith("class ")):
            break
        scoped.append(ln)
    scoped_src = "\n".join(scoped).strip()
    try:
        ast.parse(scoped_src)
        return scoped_src, True
    except SyntaxError:
        pass

    for end in range(len(scoped) - 1, 0, -1):
        candidate = "\n".join(scoped[:end]).strip()
        if not candidate:
            continue
        try:
            ast.parse(candidate)
            return candidate, False
        except SyntaxError:
            continue
    return scoped_src, False


def validate_test_ast(code: str, target_func: Optional[str] = None) -> Tuple[bool, str, bool, List[str]]:
    if not code or not code.strip():
        return False, "empty snippet", False, []
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return False, f"SyntaxError: {exc.msg} (line {exc.lineno})", False, []

    assertions: List[str] = []
    calls_target = target_func is None

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0]
                if root in _BLOCKED_MODULES:
                    return False, f"blocked import: {alias.name}", False, []
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0]
            if mod in _BLOCKED_MODULES:
                return False, f"blocked import-from: {node.module}", False, []
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                if node.func.id in _BLOCKED_CALLS:
                    return False, f"blocked call: {node.func.id}", False, []
                if target_func and node.func.id == target_func:
                    calls_target = True
        elif isinstance(node, ast.Assert):
            try:
                assertions.append(ast.unparse(node).strip())
            except Exception:
                assertions.append(ast.dump(node))
        elif isinstance(node, ast.With):
            for item in node.items:
                ctx_src = ast.unparse(item.context_expr) if hasattr(ast, "unparse") else ""
                if "raises" in ctx_src:
                    try:
                        assertions.append(ast.unparse(node).strip())
                    except Exception:
                        assertions.append(ctx_src)

    has_assertion = len(assertions) > 0 and calls_target
    if not assertions:
        return True, "no assert or pytest.raises found", False, []
    if not calls_target:
        return True, f"test does not call {target_func}", False, []
    return True, "", has_assertion, assertions


_SANDBOX_DRIVER = r"""
import builtins, json, sys

class _RaisesCtx:
    def __init__(self, expected):
        self.expected = expected
    def __enter__(self):
        return self
    def __exit__(self, exc_type, exc_val, exc_tb):
        if exc_type is None:
            raise AssertionError(f"Did not raise {self.expected}")
        return issubclass(exc_type, self.expected)

class _MiniPytest:
    @staticmethod
    def raises(expected):
        return _RaisesCtx(expected)
    @staticmethod
    def approx(val, rel=1e-6, abs=1e-12):
        class _Approx:
            def __eq__(self, other):
                return builtins.abs(other - val) <= max(rel * max(builtins.abs(val), builtins.abs(other)), abs)
        return _Approx()

_BLOCKED = {
    "socket", "_socket", "ssl", "_ssl", "urllib", "http", "ftplib",
    "smtplib", "subprocess", "shutil", "ctypes", "_ctypes", "multiprocessing",
    "webbrowser",
}
_orig_import = builtins.__import__
def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "pytest":
        return _MiniPytest
    root = (name or "").split(".")[0]
    if name in _BLOCKED or root in _BLOCKED:
        raise ImportError(f"Sandbox blocked module: {name}")
    return _orig_import(name, globals, locals, fromlist, level)

builtins.__import__ = _safe_import

try:
    import resource
    resource.setrlimit(resource.RLIMIT_CPU, (2, 2))
except Exception:
    pass

payload = json.loads(sys.stdin.read())
ref_code = payload["reference_code"]
test_code = payload["test_code"]
ns = {"pytest": _MiniPytest}
try:
    exec(compile(ref_code, "<reference>", "exec"), ns)
    exec(compile(test_code, "<candidate_test>", "exec"), ns)
    ran = 0
    for k, v in list(ns.items()):
        if k.startswith("test_") and callable(v):
            v()
            ran += 1
    print(json.dumps({"passed": True, "tests_run": ran, "error": ""}))
except Exception as exc:
    print(json.dumps({"passed": False, "tests_run": 0, "error": f"{type(exc).__name__}: {exc}"}))
"""


def run_test_in_sandbox(
    reference_code: str,
    test_code: str,
    timeout: float = 3.0,
) -> Tuple[bool, str, float]:
    t0 = time.perf_counter()
    payload = json.dumps({"reference_code": reference_code, "test_code": test_code})
    try:
        proc = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _SANDBOX_DRIVER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=timeout,
            env={"PATH": "", "PYTHONNOUSERSITE": "1"},
        )
    except subprocess.TimeoutExpired:
        return False, f"TimeoutExpired ({timeout:.1f}s)", (time.perf_counter() - t0) * 1000.0
    except Exception as exc:
        return False, f"SandboxLaunchError: {exc}", (time.perf_counter() - t0) * 1000.0

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    stdout = (proc.stdout or "").strip().splitlines()
    if not stdout:
        err = (proc.stderr or "").strip()[:200] or f"exit_code={proc.returncode}"
        return False, err, elapsed_ms
    try:
        res = json.loads(stdout[-1])
        return bool(res.get("passed", False)), str(res.get("error", "")), elapsed_ms
    except json.JSONDecodeError:
        return False, f"Unparseable sandbox output: {stdout[-1][:120]}", elapsed_ms


def _build_lane_prompts(task: CodeTTask, n_lanes: int) -> Tuple[List[str], List[str]]:
    base = f"{task.reference_code.strip()}\n\nimport pytest\n\n"
    hints = task.lane_hints or [f"def test_{task.func_name}():\n    assert {task.func_name}"]
    prompts: List[str] = []
    used_hints: List[str] = []
    for i in range(n_lanes):
        hint = hints[i % len(hints)]
        prompts.append(base + hint)
        used_hints.append(hint)
    return prompts, used_hints


def _verify_candidates(
    texts: List[str],
    hints: List[str],
    task: CodeTTask,
    sandbox_timeout: float,
    max_workers: int,
) -> Tuple[List[CandidateTestResult], List[str], set[int]]:
    def _verify_one(lane_id: int) -> CandidateTestResult:
        raw_text = texts[lane_id]
        hint = hints[lane_id]
        extracted, raw_valid = extract_test_snippet(raw_text, hint_prefix=hint)
        ast_valid, ast_err, has_assert, assertions = validate_test_ast(
            extracted, target_func=task.func_name
        )
        if not ast_valid or not has_assert:
            return CandidateTestResult(
                lane_id=lane_id,
                raw_generation=raw_text,
                extracted_code=extracted,
                raw_ast_valid=raw_valid,
                ast_valid=ast_valid,
                ast_error=ast_err,
                has_assertion=has_assert,
                sandbox_passed=False,
                sandbox_error=ast_err or "skipped (invalid AST or no assertion)",
                elapsed_ms=0.0,
                unique_assertions=assertions,
                killed_mutants=0,
                killed_mutant_indices=[],
            )

        passed, err, elapsed_ms = run_test_in_sandbox(
            task.reference_code, extracted, timeout=sandbox_timeout
        )
        killed_idx: List[int] = []
        if passed and task.buggy_variants:
            for m_idx, mutant in enumerate(task.buggy_variants):
                m_passed, _, _ = run_test_in_sandbox(mutant, extracted, timeout=sandbox_timeout)
                if not m_passed:
                    killed_idx.append(m_idx)

        return CandidateTestResult(
            lane_id=lane_id,
            raw_generation=raw_text,
            extracted_code=extracted,
            raw_ast_valid=raw_valid,
            ast_valid=ast_valid,
            ast_error="",
            has_assertion=has_assert,
            sandbox_passed=passed,
            sandbox_error=err,
            elapsed_ms=round(elapsed_ms, 2),
            unique_assertions=assertions,
            killed_mutants=len(killed_idx),
            killed_mutant_indices=killed_idx,
        )

    n = len(texts)
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, n))) as ex:
        futures = [ex.submit(_verify_one, i) for i in range(n)]
        results = [f.result() for f in futures]

    unique_edges: List[str] = []
    seen_edges: set[str] = set()
    killed_mutant_indices: set[int] = set()
    for res in results:
        if res.sandbox_passed:
            for a in res.unique_assertions:
                if a not in seen_edges:
                    seen_edges.add(a)
                    unique_edges.append(a)
            for idx in res.killed_mutant_indices:
                killed_mutant_indices.add(idx)

    return results, unique_edges, killed_mutant_indices


class PhotonCodeTPool:
    """16-lane concurrent CodeT test & fuzzer generator backed by PHOTONUptrainLM RecGen."""

    def __init__(
        self,
        model: PHOTONUptrainLM,
        tokenizer: Any,
        sandbox_timeout: float = 3.0,
        max_workers: int = 8,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.sandbox_timeout = float(sandbox_timeout)
        self.max_workers = int(max_workers)

    def _build_lane_prompts(self, task: CodeTTask, n_lanes: int) -> Tuple[List[str], List[str]]:
        return _build_lane_prompts(task, n_lanes)

    def generate_and_verify(
        self,
        task: CodeTTask,
        n_lanes: int = 16,
        max_new_tokens: int = 64,
        temperature: float = 0.55,
        top_p: float = 0.92,
        top_k: int = 32,
        seed: int = 42,
    ) -> CodeTPoolReport:
        t_wall0 = time.perf_counter()
        prompts, hints = _build_lane_prompts(task, n_lanes=n_lanes)
        batch = self.model.generate_batch_recgen(
            prompts=prompts,
            tokenizer=self.tokenizer,
            n_lanes=n_lanes,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
        )

        t_sb0 = time.perf_counter()
        results, unique_edges, killed_set = _verify_candidates(
            batch.texts, hints, task, self.sandbox_timeout, self.max_workers
        )
        sandbox_sec = time.perf_counter() - t_sb0
        wall_sec = time.perf_counter() - t_wall0

        raw_ast_cnt = sum(1 for r in results if r.raw_ast_valid)
        ast_cnt = sum(1 for r in results if r.ast_valid and r.has_assertion)
        pass_cnt = sum(1 for r in results if r.sandbox_passed)

        recgen_stats = {
            "n_lanes": batch.n_lanes,
            "prompt_len_aligned": batch.prompt_len_aligned,
            "kv_cache_len": batch.kv_cache_len,
            "kv_cache_active_mb": round(batch.kv_cache_active_bytes / 1e6, 4),
            "kv_cache_allocated_mb": round(batch.kv_cache_allocated_bytes / 1e6, 4),
            "prefill_seconds": round(batch.prefill_seconds, 4),
            "decode_seconds": round(batch.decode_seconds, 4),
            "sandbox_seconds": round(sandbox_sec, 4),
            "wall_seconds": round(wall_sec, 4),
            "total_new_tokens": batch.total_new_tokens,
            "agg_tok_per_sec": round(batch.agg_tok_per_sec, 1),
            "peak_memory_mb": round(batch.peak_memory_bytes / 1e6, 1),
        }

        return CodeTPoolReport(
            task_name=task.name,
            n_lanes=batch.n_lanes,
            recgen_stats=recgen_stats,
            candidates=results,
            raw_ast_valid_count=raw_ast_cnt,
            ast_valid_count=ast_cnt,
            ast_valid_rate=ast_cnt / max(batch.n_lanes, 1),
            passing_count=pass_cnt,
            passing_rate=pass_cnt / max(batch.n_lanes, 1),
            unique_edge_cases=unique_edges,
            mutants_killed=len(killed_set),
            mutants_total=len(task.buggy_variants),
        )


class VanillaCodeTPool:
    """Head-to-head Vanilla Qwen2.5-Coder-0.5B N-lane CodeT pool for apples-to-apples comparison."""

    def __init__(
        self,
        vanilla_model: Any,
        tokenizer: Any,
        sandbox_timeout: float = 3.0,
        max_workers: int = 8,
    ) -> None:
        self.model = vanilla_model
        self.tokenizer = tokenizer
        self.sandbox_timeout = float(sandbox_timeout)
        self.max_workers = int(max_workers)

    def generate_and_verify(
        self,
        task: CodeTTask,
        n_lanes: int = 16,
        max_new_tokens: int = 64,
        temperature: float = 0.55,
        top_p: float = 0.92,
        top_k: int = 32,
        seed: int = 42,
    ) -> CodeTPoolReport:
        t_wall0 = time.perf_counter()
        mx.random.seed(int(seed))
        prompts, hints = _build_lane_prompts(task, n_lanes=n_lanes)
        encoded = [self.tokenizer.encode(p) for p in prompts]
        max_len = max(max(len(e) for e in encoded), 1)
        nl_ids = self.tokenizer.encode("\n")
        pad_id = int(nl_ids[-1]) if nl_ids else 0
        ids = mx.array([[pad_id] * (max_len - len(e)) + list(e) for e in encoded], dtype=mx.int32)

        cache = [KVCache() for _ in range(len(self.model.model.layers))]
        mx.reset_peak_memory()
        mx.synchronize()

        t0 = time.perf_counter()
        logits = self.model(ids, cache=cache)
        next_tok = sample_next_tokens(logits[:, -1, :], temperature=temperature, top_p=top_p, top_k=top_k)
        mx.eval(next_tok, *[c.keys for c in cache], *[c.values for c in cache])
        mx.synchronize()
        prefill_sec = time.perf_counter() - t0

        generated = [next_tok]
        t1 = time.perf_counter()
        for _ in range(max_new_tokens - 1):
            step_logits = self.model(next_tok[:, None], cache=cache)
            next_tok = sample_next_tokens(
                step_logits[:, -1, :], temperature=temperature, top_p=top_p, top_k=top_k
            )
            mx.eval(next_tok)
            generated.append(next_tok)
        mx.synchronize()
        decode_sec = time.perf_counter() - t1

        all_toks = mx.stack(generated, axis=1)
        mx.eval(all_toks)
        texts = [self.tokenizer.decode(row) for row in all_toks.tolist()]

        active_b = cache_active_nbytes(cache)
        alloc_b = cache_allocated_nbytes(cache)
        kv_len = int(cache[0].offset)
        peak_b = int(mx.get_peak_memory())
        del cache, generated, logits
        mx.clear_cache()

        t_sb0 = time.perf_counter()
        results, unique_edges, killed_set = _verify_candidates(
            texts, hints, task, self.sandbox_timeout, self.max_workers
        )
        sandbox_sec = time.perf_counter() - t_sb0
        wall_sec = time.perf_counter() - t_wall0

        raw_ast_cnt = sum(1 for r in results if r.raw_ast_valid)
        ast_cnt = sum(1 for r in results if r.ast_valid and r.has_assertion)
        pass_cnt = sum(1 for r in results if r.sandbox_passed)
        total_new = int(n_lanes * max_new_tokens)

        stats = {
            "n_lanes": n_lanes,
            "prompt_len_aligned": int(max_len),
            "kv_cache_len": kv_len,
            "kv_cache_active_mb": round(active_b / 1e6, 4),
            "kv_cache_allocated_mb": round(alloc_b / 1e6, 4),
            "prefill_seconds": round(prefill_sec, 4),
            "decode_seconds": round(decode_sec, 4),
            "sandbox_seconds": round(sandbox_sec, 4),
            "wall_seconds": round(wall_sec, 4),
            "total_new_tokens": total_new,
            "agg_tok_per_sec": round(total_new / max(decode_sec, 1e-9), 1),
            "peak_memory_mb": round(peak_b / 1e6, 1),
        }

        return CodeTPoolReport(
            task_name=task.name,
            n_lanes=n_lanes,
            recgen_stats=stats,
            candidates=results,
            raw_ast_valid_count=raw_ast_cnt,
            ast_valid_count=ast_cnt,
            ast_valid_rate=ast_cnt / max(n_lanes, 1),
            passing_count=pass_cnt,
            passing_rate=pass_cnt / max(n_lanes, 1),
            unique_edge_cases=unique_edges,
            mutants_killed=len(killed_set),
            mutants_total=len(task.buggy_variants),
        )
