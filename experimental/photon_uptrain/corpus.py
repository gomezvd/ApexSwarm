"""Leak-free, 100%-verified Python function + pytest CodeT corpus builder for PHOTON-Uptrain v2.

Combines three strictly leak-checked sources:
  1. Verified programmatic generator across 48 diverse algorithmic/string/math/parsing/data-structure
     families with randomized function aliases, parameter names, and live Python execution verifying
     100% of assertions & pytest.raises blocks (~2,800 examples).
  2. Optional teacher-distilled Python function + pytest examples from live local qwen35-9b
     (http://127.0.0.1:18923, enable_thinking=False), every example AST-checked & executed in an
     isolated Python -I -B sandbox (only 100%-passing examples kept).
  3. Real ApexSwarm `tests/*.py` patterns (strictly excluding `test_photon_uptrain.py` and any
     held-out benchmark function names).

Strict 3-way split:
  - Train families / teacher tasks
  - Unseen Val families / teacher tasks
  - 10 Held-out CodeT benchmark functions (`HELD_OUT_FUNC_NAMES` in `codet_pool.py`) — 0% overlap!
"""

from __future__ import annotations

import ast
import glob
import json
import os
import random
import textwrap
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from .codet_pool import HELD_OUT_FUNC_NAMES, run_test_in_sandbox, validate_test_ast


_BLOCKED_LEAK_TOKENS: Tuple[str, ...] = tuple(sorted(HELD_OUT_FUNC_NAMES)) + (
    "rle_encode",
    "clamp_int",
    "clamp_num",
    "safe_div_list",
    "caesar_cipher",
    "second_max",
    "parse_kv",
)


def is_leak_free(text: str) -> bool:
    low = text.lower()
    for tok in _BLOCKED_LEAK_TOKENS:
        if tok in low:
            return False
    return True


# --------------------------------------------------------------------------- #
# Helper to execute a generated function + inputs in Python & emit 100%-verified pytest code
# --------------------------------------------------------------------------- #
def _format_verified_example(
    func_name: str,
    func_src: str,
    test_groups: List[Tuple[str, List[Tuple[str, Tuple[Any, ...], Optional[type]]]]],
) -> Optional[str]:
    """Execute func_src on every test case in test_groups and emit verified pytest code.

    Each item in test_groups is (test_suffix, [(case_note, args_tuple, expected_exc_or_None), ...]).
    """
    if not is_leak_free(func_src) or not is_leak_free(func_name):
        return None
    ns: Dict[str, Any] = {}
    try:
        exec(compile(func_src, "<gen>", "exec"), ns)
    except Exception:
        return None
    fn = ns.get(func_name)
    if not callable(fn):
        return None

    blocks: List[str] = [func_src.strip(), "", "import pytest", ""]
    total_asserts = 0

    for suffix, cases in test_groups:
        for c_idx, (_, args, expect_exc) in enumerate(cases):
            args_repr = ", ".join(repr(a) for a in args)
            t_name = f"test_{func_name}_{suffix}" if c_idx == 0 else f"test_{func_name}_{suffix}_{c_idx + 1}"
            if expect_exc is not None:
                try:
                    fn(*args)
                    continue
                except expect_exc:
                    blocks.append(
                        f"def {t_name}():\n"
                        f"    with pytest.raises({expect_exc.__name__}):\n"
                        f"        {func_name}({args_repr})"
                    )
                    blocks.append("")
                    total_asserts += 1
                except Exception:
                    continue
            else:
                try:
                    res = fn(*args)
                except Exception:
                    continue
                if isinstance(res, float):
                    if res != res or abs(res) == float("inf"):
                        continue
                    res_repr = repr(round(res, 6)) if abs(res - round(res, 6)) < 1e-9 else repr(res)
                    if res != eval(res_repr):
                        stmt = f"assert {func_name}({args_repr}) == pytest.approx({res:.6f})"
                    else:
                        stmt = f"assert {func_name}({args_repr}) == {res_repr}"
                elif res is True or res is False or res is None:
                    stmt = f"assert {func_name}({args_repr}) is {res!r}"
                else:
                    stmt = f"assert {func_name}({args_repr}) == {res!r}"
                blocks.append(f"def {t_name}():\n    {stmt}")
                blocks.append("")
                total_asserts += 1

    if total_asserts < 3:
        return None

    full_src = "\n".join(blocks).strip() + "\n"
    try:
        ast.parse(full_src)
    except SyntaxError:
        return None

    # Execute generated tests directly in-process with lightweight pytest shim to guarantee 100% pass!
    class _Raises:
        def __init__(self, exc):
            self.exc = exc
        def __enter__(self):
            return self
        def __exit__(self, et, ev, tb):
            if et is None:
                raise AssertionError(f"Did not raise {self.exc}")
            return issubclass(et, self.exc)

    class _MiniPytest:
        raises = staticmethod(lambda e: _Raises(e))
        @staticmethod
        def approx(v, rel=1e-6, abs=1e-12):
            class _A:
                def __eq__(self, o):
                    return builtins_abs(o - v) <= max(rel * max(builtins_abs(v), builtins_abs(o)), abs)
            return _A()

    builtins_abs = abs
    check_ns: Dict[str, Any] = {"pytest": _MiniPytest}
    try:
        # Remove `import pytest` line for fast in-process verification
        exec_src = full_src.replace("import pytest\n", "")
        exec(compile(exec_src, "<verify>", "exec"), check_ns)
        ran = 0
        for k, v in list(check_ns.items()):
            if k.startswith("test_") and callable(v):
                v()
                ran += 1
        if ran == 0:
            return None
    except Exception:
        return None

    return full_src


# --------------------------------------------------------------------------- #
# 48 Diverse Algorithmic / String / Math / Parsing / Data-Structure Families
# --------------------------------------------------------------------------- #
def _rand_ints(rng: random.Random, lo: int = -12, hi: int = 20, k_min: int = 2, k_max: int = 6) -> List[int]:
    return [rng.randint(lo, hi) for _ in range(rng.randint(k_min, k_max))]


def _rand_words(rng: random.Random, k_min: int = 2, k_max: int = 5) -> List[str]:
    vocab = [
        "alpha", "beta", "gamma", "delta", "echo", "foxtrot", "code", "test", "data",
        "node", "tree", "edge", "path", "sort", "hash", "list", "grid", "byte", "flux",
        "zero", "unit", "core", "fast", "loop", "item", "pair", "span", "rank", "peak",
    ]
    return [rng.choice(vocab) for _ in range(rng.randint(k_min, k_max))]


def _build_family_generators() -> List[Tuple[str, Callable[[random.Random], Optional[str]]]]:
    """Return 48 distinct family generators; each produces a freshly parametrized verified example."""
    fams: List[Tuple[str, Callable[[random.Random], Optional[str]]]] = []

    # 1. gcd
    def gen_gcd(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["compute_gcd", "find_gcd", "gcd_ints", "euclid_gcd", "greatest_divisor"])
        src = textwrap.dedent(f"""\
            def {fn}(a: int, b: int) -> int:
                a, b = abs(a), abs(b)
                while b:
                    a, b = b, a % b
                return a
        """)
        a, b = rng.randint(4, 60), rng.randint(4, 60)
        p = rng.choice([3, 5, 7, 11, 13])
        return _format_verified_example(fn, src, [
            ("basic", [("", (a, b), None), ("", (p * rng.randint(2, 6), p * rng.randint(2, 6)), None)]),
            ("edges", [("", (0, 0), None), ("", (0, rng.randint(1, 20)), None), ("", (-a, b), None)]),
        ])
    fams.append(("gcd", gen_gcd))

    # 2. lcm
    def gen_lcm(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["compute_lcm", "least_multiple", "lcm_pair", "find_lcm"])
        src = textwrap.dedent(f"""\
            def {fn}(a: int, b: int) -> int:
                if a == 0 or b == 0:
                    return 0
                x, y = abs(a), abs(b)
                while y:
                    x, y = y, x % y
                return abs(a * b) // x
        """)
        a, b = rng.randint(2, 18), rng.randint(2, 18)
        return _format_verified_example(fn, src, [
            ("basic", [("", (a, b), None), ("", (a, a), None)]),
            ("edges", [("", (0, b), None), ("", (-a, b), None), ("", (1, b), None)]),
        ])
    fams.append(("lcm", gen_lcm))

    # 3. is_prime
    def gen_is_prime(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["is_prime", "check_prime", "is_prime_num", "prime_test"])
        src = textwrap.dedent(f"""\
            def {fn}(n: int) -> bool:
                if n < 2:
                    return False
                if n == 2:
                    return True
                if n % 2 == 0:
                    return False
                d = 3
                while d * d <= n:
                    if n % d == 0:
                        return False
                    d += 2
                return True
        """)
        p = rng.choice([2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37])
        c = rng.choice([4, 6, 9, 12, 15, 21, 25, 27, 33, 35])
        return _format_verified_example(fn, src, [
            ("primes", [("", (p,), None), ("", (2,), None)]),
            ("composites", [("", (c,), None), ("", (1,), None)]),
            ("edges", [("", (0,), None), ("", (-rng.randint(1, 10),), None)]),
        ])
    fams.append(("is_prime", gen_is_prime))

    # 4. prime_factors
    def gen_prime_factors(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["prime_factors", "factorize_int", "get_prime_factors"])
        src = textwrap.dedent(f"""\
            def {fn}(n: int) -> list[int]:
                if n <= 0:
                    raise ValueError("n must be positive")
                factors: list[int] = []
                d = 2
                while d * d <= n:
                    while n % d == 0:
                        factors.append(d)
                        n //= d
                    d += 1
                if n > 1:
                    factors.append(n)
                return factors
        """)
        x = rng.randint(6, 90)
        p = rng.choice([7, 11, 13, 17, 19])
        return _format_verified_example(fn, src, [
            ("basic", [("", (x,), None), ("", (p,), None)]),
            ("edges", [("", (1,), None)]),
            ("errors", [("", (0,), ValueError), ("", (-rng.randint(1, 9),), ValueError)]),
        ])
    fams.append(("prime_factors", gen_prime_factors))

    # 5. fibonacci
    def gen_fib(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["fibonacci", "fib_number", "nth_fibonacci", "calc_fib"])
        src = textwrap.dedent(f"""\
            def {fn}(n: int) -> int:
                if n < 0:
                    raise ValueError("n must be non-negative")
                a, b = 0, 1
                for _ in range(n):
                    a, b = b, a + b
                return a
        """)
        k = rng.randint(3, 12)
        return _format_verified_example(fn, src, [
            ("basic", [("", (k,), None), ("", (k + 1,), None)]),
            ("base", [("", (0,), None), ("", (1,), None)]),
            ("negative", [("", (-rng.randint(1, 5),), ValueError)]),
        ])
    fams.append(("fibonacci", gen_fib))

    # 6. digital_root
    def gen_digroot(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["digital_root", "digit_sum_root", "reduce_digits"])
        src = textwrap.dedent(f"""\
            def {fn}(n: int) -> int:
                if n < 0:
                    raise ValueError("n must be non-negative")
                while n >= 10:
                    n = sum(int(ch) for ch in str(n))
                return n
        """)
        x = rng.randint(15, 9999)
        return _format_verified_example(fn, src, [
            ("basic", [("", (x,), None), ("", (rng.randint(10, 99),), None)]),
            ("edges", [("", (0,), None), ("", (rng.randint(1, 9),), None)]),
            ("errors", [("", (-rng.randint(1, 20),), ValueError)]),
        ])
    fams.append(("digital_root", gen_digroot))

    # 7. factorial
    def gen_fact(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["factorial", "compute_factorial", "fact_n"])
        src = textwrap.dedent(f"""\
            def {fn}(n: int) -> int:
                if n < 0:
                    raise ValueError("negative input")
                out = 1
                for i in range(2, n + 1):
                    out *= i
                return out
        """)
        k = rng.randint(2, 8)
        return _format_verified_example(fn, src, [
            ("basic", [("", (k,), None), ("", (k + 1,), None)]),
            ("base", [("", (0,), None), ("", (1,), None)]),
            ("errors", [("", (-1,), ValueError), ("", (-rng.randint(2, 6),), ValueError)]),
        ])
    fams.append(("factorial", gen_fact))

    # 8. collatz_steps
    def gen_collatz(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["collatz_steps", "hailstone_steps", "steps_to_one"])
        src = textwrap.dedent(f"""\
            def {fn}(n: int) -> int:
                if n <= 0:
                    raise ValueError("n must be positive")
                steps = 0
                while n != 1:
                    n = n // 2 if n % 2 == 0 else 3 * n + 1
                    steps += 1
                return steps
        """)
        x = rng.randint(2, 20)
        return _format_verified_example(fn, src, [
            ("basic", [("", (x,), None), ("", (rng.randint(3, 15),), None)]),
            ("base", [("", (1,), None)]),
            ("errors", [("", (0,), ValueError), ("", (-3,), ValueError)]),
        ])
    fams.append(("collatz_steps", gen_collatz))

    # 9. sum_divisors
    def gen_sum_div(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["sum_proper_divisors", "proper_divisor_sum", "aliquot_sum"])
        src = textwrap.dedent(f"""\
            def {fn}(n: int) -> int:
                if n <= 1:
                    return 0
                total = 1
                d = 2
                while d * d <= n:
                    if n % d == 0:
                        total += d
                        if d * d != n:
                            total += n // d
                    d += 1
                return total
        """)
        x = rng.choice([6, 12, 16, 20, 24, 28, 30, 36])
        p = rng.choice([5, 7, 11, 13, 17])
        return _format_verified_example(fn, src, [
            ("basic", [("", (x,), None), ("", (p,), None)]),
            ("edges", [("", (1,), None), ("", (0,), None), ("", (-4,), None)]),
        ])
    fams.append(("sum_divisors", gen_sum_div))

    # 10. power_int
    def gen_power_int(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["int_power", "fast_pow", "pow_nonneg"])
        src = textwrap.dedent(f"""\
            def {fn}(base: int, exp: int) -> int:
                if exp < 0:
                    raise ValueError("exp must be non-negative")
                result = 1
                while exp > 0:
                    if exp % 2 == 1:
                        result *= base
                    base *= base
                    exp //= 2
                return result
        """)
        b = rng.randint(-5, 6)
        e = rng.randint(1, 5)
        return _format_verified_example(fn, src, [
            ("basic", [("", (b, e), None), ("", (abs(b) + 2, 3), None)]),
            ("zero_exp", [("", (b, 0), None), ("", (0, 3), None)]),
            ("errors", [("", (2, -1), ValueError)]),
        ])
    fams.append(("power_int", gen_power_int))

    # 11. prefix_sums
    def gen_prefix_sums(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["prefix_sums", "cumulative_sum", "running_total", "scan_sums"])
        src = textwrap.dedent(f"""\
            def {fn}(nums: list[int]) -> list[int]:
                total = 0
                out: list[int] = []
                for x in nums:
                    total += x
                    out.append(total)
                return out
        """)
        arr = _rand_ints(rng, -8, 12, 3, 5)
        return _format_verified_example(fn, src, [
            ("basic", [("", (arr,), None), ("", (_rand_ints(rng, 1, 9, 2, 4),), None)]),
            ("edges", [("", ([],), None), ("", ([rng.randint(-5, 5)],), None)]),
        ])
    fams.append(("prefix_sums", gen_prefix_sums))

    # 12. running_max
    def gen_running_max(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["running_max", "prefix_max", "cumulative_max", "scan_peak"])
        src = textwrap.dedent(f"""\
            def {fn}(nums: list[int]) -> list[int]:
                if not nums:
                    return []
                best = nums[0]
                out: list[int] = []
                for x in nums:
                    if x > best:
                        best = x
                    out.append(best)
                return out
        """)
        arr = _rand_ints(rng, -10, 15, 3, 6)
        return _format_verified_example(fn, src, [
            ("basic", [("", (arr,), None)]),
            ("edges", [("", ([],), None), ("", ([rng.randint(-9, 9)],), None), ("", ([-5, -2, -8, -1],), None)]),
        ])
    fams.append(("running_max", gen_running_max))

    # 13. rotate_right
    def gen_rotate(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["rotate_right", "shift_list_right", "cyclic_shift"])
        src = textwrap.dedent(f"""\
            def {fn}(seq: list, k: int) -> list:
                if not seq:
                    return []
                shift = k % len(seq)
                if shift == 0:
                    return list(seq)
                return seq[-shift:] + seq[:-shift]
        """)
        arr = _rand_ints(rng, 0, 9, 4, 6)
        k = rng.randint(1, 5)
        return _format_verified_example(fn, src, [
            ("basic", [("", (arr, k), None), ("", (arr, len(arr)), None)]),
            ("edges", [("", ([], 3), None), ("", ([7], 10), None), ("", (arr, -1), None)]),
        ])
    fams.append(("rotate_right", gen_rotate))

    # 14. chunk_list
    def gen_chunk_list(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["chunk_list", "batch_items", "split_into_chunks", "group_by_size"])
        src = textwrap.dedent(f"""\
            def {fn}(seq: list, size: int) -> list[list]:
                if size <= 0:
                    raise ValueError("size must be positive")
                return [seq[i : i + size] for i in range(0, len(seq), size)]
        """)
        arr = list(range(1, rng.randint(5, 8)))
        sz = rng.randint(2, 3)
        return _format_verified_example(fn, src, [
            ("basic", [("", (arr, sz), None), ("", (arr[:4], 2), None)]),
            ("edges", [("", ([], 3), None), ("", (arr[:2], 10), None)]),
            ("errors", [("", (arr[:3], 0), ValueError), ("", (arr[:3], -2), ValueError)]),
        ])
    fams.append(("chunk_list", gen_chunk_list))

    # 15. dedupe_preserve_order
    def gen_dedupe(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["dedupe_preserve_order", "unique_ordered", "remove_duplicates_keep_first"])
        src = textwrap.dedent(f"""\
            def {fn}(items: list) -> list:
                seen = set()
                out = []
                for x in items:
                    if x not in seen:
                        seen.add(x)
                        out.append(x)
                return out
        """)
        base = [rng.randint(1, 4) for _ in range(rng.randint(5, 7))]
        return _format_verified_example(fn, src, [
            ("basic", [("", (base,), None), ("", (["b", "a", "b", "c", "a"],), None)]),
            ("edges", [("", ([],), None), ("", ([5, 5, 5],), None)]),
        ])
    fams.append(("dedupe_preserve_order", gen_dedupe))

    # 16. flatten_nested
    def gen_flatten(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["flatten_nested", "deep_flatten", "unnest_list"])
        src = textwrap.dedent(f"""\
            def {fn}(items: list) -> list:
                out = []
                for elem in items:
                    if isinstance(elem, list):
                        out.extend({fn}(elem))
                    else:
                        out.append(elem)
                return out
        """)
        a, b, c, d = [rng.randint(1, 9) for _ in range(4)]
        return _format_verified_example(fn, src, [
            ("basic", [("", ([a, [b, [c]], d],), None), ("", ([[a], [b, c]],), None)]),
            ("edges", [("", ([],), None), ("", ([[], [[]]],), None)]),
        ])
    fams.append(("flatten_nested", gen_flatten))

    # 17. binary_search
    def gen_bsearch(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["binary_search", "find_sorted_index", "bisect_exact"])
        src = textwrap.dedent(f"""\
            def {fn}(nums: list[int], target: int) -> int:
                lo, hi = 0, len(nums) - 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if nums[mid] == target:
                        return mid
                    if nums[mid] < target:
                        lo = mid + 1
                    else:
                        hi = mid - 1
                return -1
        """)
        arr = sorted(set(rng.randint(-10, 20) for _ in range(7)))
        if len(arr) < 3:
            arr = [1, 3, 5, 7, 9]
        miss = arr[0] - 1
        return _format_verified_example(fn, src, [
            ("found", [("", (arr, arr[len(arr) // 2]), None), ("", (arr, arr[0]), None), ("", (arr, arr[-1]), None)]),
            ("missing_and_edges", [("", (arr, miss), None), ("", ([], 0), None), ("", ([arr[0]], arr[0]), None)]),
        ])
    fams.append(("binary_search", gen_bsearch))

    # 18. two_sum_indices
    def gen_twosum(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["two_sum_indices", "find_pair_sum", "pair_indices_for_sum"])
        src = textwrap.dedent(f"""\
            def {fn}(nums: list[int], target: int) -> tuple[int, int] | None:
                seen: dict[int, int] = {{}}
                for i, x in enumerate(nums):
                    need = target - x
                    if need in seen:
                        return (seen[need], i)
                    seen[x] = i
                return None
        """)
        arr = [rng.randint(-5, 12) for _ in range(4)]
        tgt = arr[0] + arr[-1]
        return _format_verified_example(fn, src, [
            ("found", [("", (arr, tgt), None), ("", ([3, 3], 6), None)]),
            ("edges", [("", ([], 5), None), ("", ([5], 10), None), ("", ([1, 2, 3], 99), None)]),
        ])
    fams.append(("two_sum_indices", gen_twosum))

    # 19. sliding_window_sum
    def gen_win_sum(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["window_sums", "sliding_sums", "rolling_window_sum"])
        src = textwrap.dedent(f"""\
            def {fn}(nums: list[int], k: int) -> list[int]:
                if k <= 0:
                    raise ValueError("k must be positive")
                if k > len(nums):
                    return []
                cur = sum(nums[:k])
                out = [cur]
                for i in range(k, len(nums)):
                    cur += nums[i] - nums[i - k]
                    out.append(cur)
                return out
        """)
        arr = _rand_ints(rng, -4, 10, 4, 6)
        return _format_verified_example(fn, src, [
            ("basic", [("", (arr, 2), None), ("", (arr, 3), None)]),
            ("edges", [("", ([], 2), None), ("", (arr[:2], 5), None)]),
            ("errors", [("", (arr, 0), ValueError), ("", (arr, -1), ValueError)]),
        ])
    fams.append(("sliding_window_sum", gen_win_sum))

    # 20. moving_average
    def gen_movavg(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["moving_average", "rolling_mean", "window_average"])
        src = textwrap.dedent(f"""\
            def {fn}(values: list[float], window: int) -> list[float]:
                if window <= 0:
                    raise ValueError("window must be positive")
                if window > len(values):
                    return []
                cur = sum(values[:window])
                out = [cur / window]
                for i in range(window, len(values)):
                    cur += values[i] - values[i - window]
                    out.append(cur / window)
                return out
        """)
        vals = [float(rng.randint(1, 10) * 2) for _ in range(4)]
        return _format_verified_example(fn, src, [
            ("basic", [("", (vals, 2), None), ("", (vals[:3], 1), None)]),
            ("edges", [("", ([], 2), None), ("", (vals[:1], 3), None)]),
            ("errors", [("", (vals, 0), ValueError), ("", (vals, -2), ValueError)]),
        ])
    fams.append(("moving_average", gen_movavg))

    # 21. partition_by_sign
    def gen_partition_sign(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["partition_by_sign", "split_neg_nonneg", "group_by_sign"])
        src = textwrap.dedent(f"""\
            def {fn}(nums: list[int]) -> tuple[list[int], list[int], list[int]]:
                neg = [x for x in nums if x < 0]
                zeros = [x for x in nums if x == 0]
                pos = [x for x in nums if x > 0]
                return (neg, zeros, pos)
        """)
        arr = _rand_ints(rng, -5, 5, 4, 6)
        return _format_verified_example(fn, src, [
            ("basic", [("", (arr,), None), ("", ([-2, 0, 3, -1, 0],), None)]),
            ("edges", [("", ([],), None), ("", ([0, 0],), None)]),
        ])
    fams.append(("partition_by_sign", gen_partition_sign))

    # 22. interleave_lists
    def gen_interleave(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["interleave_lists", "zip_alternating", "alternate_merge"])
        src = textwrap.dedent(f"""\
            def {fn}(a: list, b: list) -> list:
                out = []
                n = min(len(a), len(b))
                for i in range(n):
                    out.append(a[i])
                    out.append(b[i])
                out.extend(a[n:])
                out.extend(b[n:])
                return out
        """)
        a = _rand_ints(rng, 1, 9, 2, 4)
        b = _rand_ints(rng, 10, 19, 1, 3)
        return _format_verified_example(fn, src, [
            ("basic", [("", (a, b), None), ("", (a[:2], b[:2]), None)]),
            ("edges", [("", ([], b), None), ("", (a, []), None), ("", ([], []), None)]),
        ])
    fams.append(("interleave_lists", gen_interleave))

    # 23. safe_pop_n
    def gen_popn(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["split_prefix", "take_drop", "safe_pop_n"])
        src = textwrap.dedent(f"""\
            def {fn}(items: list, n: int) -> tuple[list, list]:
                if n < 0:
                    raise ValueError("n must be non-negative")
                return items[:n], items[n:]
        """)
        arr = _rand_ints(rng, 1, 9, 3, 5)
        return _format_verified_example(fn, src, [
            ("basic", [("", (arr, 2), None), ("", (arr, len(arr) + 2), None)]),
            ("edges", [("", ([], 0), None), ("", (arr, 0), None)]),
            ("errors", [("", (arr, -1), ValueError)]),
        ])
    fams.append(("safe_pop_n", gen_popn))

    # 24. count_vowels
    def gen_vowels(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["count_vowels", "vowel_count", "num_vowels"])
        src = textwrap.dedent(f"""\
            def {fn}(text: str) -> int:
                return sum(1 for ch in text.lower() if ch in "aeiou")
        """)
        w = " ".join(_rand_words(rng, 1, 3))
        return _format_verified_example(fn, src, [
            ("basic", [("", (w,), None), ("", (w.upper(),), None)]),
            ("edges", [("", ("",), None), ("", ("bcdfg123",), None)]),
        ])
    fams.append(("count_vowels", gen_vowels))

    # 25. is_palindrome
    def gen_pal(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["is_palindrome", "check_palindrome", "alnum_palindrome"])
        src = textwrap.dedent(f"""\
            def {fn}(s: str) -> bool:
                cleaned = [c.lower() for c in s if c.isalnum()]
                return cleaned == cleaned[::-1]
        """)
        p = rng.choice(["racecar", "level", "madam", "A man, a plan, a canal: Panama", "No lemon, no melon"])
        np = rng.choice(["hello", "python", "world", "ab12"])
        return _format_verified_example(fn, src, [
            ("valid", [("", (p,), None), ("", ("",), None), ("", ("a",), None)]),
            ("invalid", [("", (np,), None), ("", ("0P",), None)]),
        ])
    fams.append(("is_palindrome", gen_pal))

    # 26. normalize_whitespace
    def gen_norm_ws(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["normalize_whitespace", "collapse_spaces", "clean_spaces"])
        src = textwrap.dedent(f"""\
            def {fn}(text: str) -> str:
                return " ".join(text.split())
        """)
        ws = _rand_words(rng, 2, 4)
        s = "  " + "   \t ".join(ws) + " \n "
        return _format_verified_example(fn, src, [
            ("basic", [("", (s,), None), ("", (ws[0],), None)]),
            ("edges", [("", ("",), None), ("", ("   \t\n ",), None)]),
        ])
    fams.append(("normalize_whitespace", gen_norm_ws))

    # 27. reverse_words
    def gen_rev_words(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["reverse_words", "flip_word_order", "invert_sentence"])
        src = textwrap.dedent(f"""\
            def {fn}(text: str) -> str:
                return " ".join(reversed(text.split()))
        """)
        ws = _rand_words(rng, 2, 4)
        return _format_verified_example(fn, src, [
            ("basic", [("", (" ".join(ws),), None), ("", ("  " + "  ".join(ws[:2]) + " ",), None)]),
            ("edges", [("", ("",), None), ("", (ws[0],), None)]),
        ])
    fams.append(("reverse_words", gen_rev_words))

    # 28. snake_to_camel
    def gen_snake_camel(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["snake_to_camel", "to_camel_case", "convert_snake_camel"])
        src = textwrap.dedent(f"""\
            def {fn}(name: str) -> str:
                parts = [p for p in name.split("_") if p]
                if not parts:
                    return ""
                return parts[0].lower() + "".join(p.capitalize() for p in parts[1:])
        """)
        ws = _rand_words(rng, 2, 3)
        return _format_verified_example(fn, src, [
            ("basic", [("", ("_".join(ws),), None), ("", ("_".join(ws[:2]),), None)]),
            ("edges", [("", ("",), None), ("", ("___",), None), ("", (ws[0],), None)]),
        ])
    fams.append(("snake_to_camel", gen_snake_camel))

    # 29. camel_to_snake
    def gen_camel_snake(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["camel_to_snake", "to_snake_case", "split_camel"])
        src = textwrap.dedent(f"""\
            def {fn}(name: str) -> str:
                out: list[str] = []
                for i, ch in enumerate(name):
                    if ch.isupper() and i > 0:
                        out.append("_")
                    out.append(ch.lower())
                return "".join(out)
        """)
        ws = _rand_words(rng, 2, 3)
        camel = ws[0] + "".join(w.capitalize() for w in ws[1:])
        pascal = "".join(w.capitalize() for w in ws[:2])
        return _format_verified_example(fn, src, [
            ("basic", [("", (camel,), None), ("", (pascal,), None)]),
            ("edges", [("", ("",), None), ("", (ws[0],), None)]),
        ])
    fams.append(("camel_to_snake", gen_camel_snake))

    # 30. is_anagram
    def gen_anagram(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["is_anagram", "check_anagram", "same_letters"])
        src = textwrap.dedent(f"""\
            def {fn}(a: str, b: str) -> bool:
                ca = sorted(ch.lower() for ch in a if ch.isalnum())
                cb = sorted(ch.lower() for ch in b if ch.isalnum())
                return ca == cb
        """)
        pairs = [("listen", "silent"), ("earth", "heart"), ("Dormitory", "Dirty room"), ("triangle", "integral")]
        p1, p2 = rng.choice(pairs)
        return _format_verified_example(fn, src, [
            ("true", [("", (p1, p2), None), ("", ("", ""), None)]),
            ("false", [("", (p1, p1 + "x"), None), ("", ("abc", "abd"), None)]),
        ])
    fams.append(("is_anagram", gen_anagram))

    # 31. truncate_ellipsis
    def gen_trunc(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["truncate_text", "ellipsis_clip", "shorten_str"])
        src = textwrap.dedent(f"""\
            def {fn}(text: str, max_len: int) -> str:
                if max_len < 0:
                    raise ValueError("max_len must be non-negative")
                if len(text) <= max_len:
                    return text
                if max_len <= 3:
                    return text[:max_len]
                return text[: max_len - 3] + "..."
        """)
        s = " ".join(_rand_words(rng, 2, 3))
        return _format_verified_example(fn, src, [
            ("basic", [("", (s, 7), None), ("", (s, len(s) + 5), None)]),
            ("edges", [("", (s, 3), None), ("", ("", 5), None), ("", (s, 0), None)]),
            ("errors", [("", (s, -1), ValueError)]),
        ])
    fams.append(("truncate_ellipsis", gen_trunc))

    # 32. is_balanced_brackets
    def gen_brackets(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["is_balanced_brackets", "valid_brackets", "check_parens"])
        src = textwrap.dedent(f"""\
            def {fn}(text: str) -> bool:
                pairs = {{")": "(", "]": "[", "}}": "{{"}}
                stack: list[str] = []
                for ch in text:
                    if ch in "([{{":
                        stack.append(ch)
                    elif ch in pairs:
                        if not stack or stack.pop() != pairs[ch]:
                            return False
                return not stack
        """)
        good = rng.choice(["()[]{}", "([{}])", "a(b[c]d)e", "{[()]}"])
        bad = rng.choice(["([)]", "((())", "}{", "[}"])
        return _format_verified_example(fn, src, [
            ("valid", [("", (good,), None), ("", ("",), None)]),
            ("invalid", [("", (bad,), None), ("", ("(",), None), ("", (")",), None)]),
        ])
    fams.append(("is_balanced_brackets", gen_brackets))

    # 33. parse_semver
    def gen_semver(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["parse_semver", "decode_version", "parse_version_tuple"])
        src = textwrap.dedent(f"""\
            def {fn}(version: str) -> tuple[int, int, int]:
                parts = version.strip().lstrip("v").split(".")
                if len(parts) != 3:
                    raise ValueError("invalid semver")
                nums = tuple(int(p) for p in parts)
                if any(n < 0 for n in nums):
                    raise ValueError("negative version")
                return nums
        """)
        a, b, c = rng.randint(0, 9), rng.randint(0, 20), rng.randint(0, 30)
        return _format_verified_example(fn, src, [
            ("basic", [("", (f"{a}.{b}.{c}",), None), ("", (f"v{a}.{b}.{c}",), None), ("", (f" {a}.{b}.{c} ",), None)]),
            ("errors", [("", ("1.2",), ValueError), ("", ("1.-2.3",), ValueError), ("", ("",), ValueError)]),
        ])
    fams.append(("parse_semver", gen_semver))

    # 34. roman_to_int
    def gen_roman(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["roman_to_int", "decode_roman", "parse_roman"])
        src = textwrap.dedent(f"""\
            def {fn}(s: str) -> int:
                vals = {{"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}}
                if not s:
                    raise ValueError("empty numeral")
                total = 0
                prev = 0
                for ch in reversed(s.upper()):
                    if ch not in vals:
                        raise ValueError("invalid char")
                    v = vals[ch]
                    total += -v if v < prev else v
                    prev = v
                return total
        """)
        r1 = rng.choice(["III", "IV", "IX", "XIV", "XLII", "XCIX", "MCMXCIV"])
        r2 = rng.choice(["iv", "xii", "lviii", "cd"])
        return _format_verified_example(fn, src, [
            ("basic", [("", (r1,), None), ("", (r2,), None)]),
            ("errors", [("", ("",), ValueError), ("", ("XYZ",), ValueError)]),
        ])
    fams.append(("roman_to_int", gen_roman))

    # 35. parse_csv_ints
    def gen_csv_ints(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["parse_csv_ints", "decode_int_csv", "split_csv_numbers"])
        src = textwrap.dedent(f"""\
            def {fn}(raw: str) -> list[int]:
                if not raw.strip():
                    return []
                out: list[int] = []
                for part in raw.split(","):
                    tok = part.strip()
                    if not tok:
                        raise ValueError("empty entry")
                    out.append(int(tok))
                return out
        """)
        nums = _rand_ints(rng, -10, 30, 2, 4)
        s = ", ".join(str(x) for x in nums)
        return _format_verified_example(fn, src, [
            ("basic", [("", (s,), None), ("", (str(nums[0]),), None)]),
            ("edges", [("", ("",), None), ("", ("   ",), None)]),
            ("errors", [("", ("1, , 3",), ValueError), ("", ("1, abc",), ValueError)]),
        ])
    fams.append(("parse_csv_ints", gen_csv_ints))

    # 36. parse_duration_sec
    def gen_duration(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["parse_duration_sec", "duration_to_seconds", "decode_duration"])
        src = textwrap.dedent(f"""\
            def {fn}(spec: str) -> int:
                s = spec.strip().lower()
                if len(s) < 2:
                    raise ValueError("invalid duration")
                unit = s[-1]
                mult = {{"s": 1, "m": 60, "h": 3600}}.get(unit)
                if mult is None:
                    raise ValueError("unknown unit")
                val = int(s[:-1])
                if val < 0:
                    raise ValueError("negative duration")
                return val * mult
        """)
        n = rng.randint(1, 15)
        return _format_verified_example(fn, src, [
            ("basic", [("", (f"{n}s",), None), ("", (f"{n}m",), None), ("", (f"{rng.randint(1, 4)}h",), None)]),
            ("edges", [("", ("0s",), None), ("", (f" {n}M ",), None)]),
            ("errors", [("", ("",), ValueError), ("", ("10d",), ValueError), ("", ("-5s",), ValueError)]),
        ])
    fams.append(("parse_duration_sec", gen_duration))

    # 37. parse_hex_rgb
    def gen_hex_rgb(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["parse_hex_rgb", "hex_to_rgb", "decode_color_hex"])
        src = textwrap.dedent(f"""\
            def {fn}(code: str) -> tuple[int, int, int]:
                s = code.strip().lstrip("#")
                if len(s) != 6:
                    raise ValueError("expected 6 hex digits")
                return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        """)
        c1 = f"#{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}{rng.randint(0, 255):02x}"
        return _format_verified_example(fn, src, [
            ("basic", [("", (c1,), None), ("", ("#000000",), None), ("", ("ffffff",), None)]),
            ("errors", [("", ("#fff",), ValueError), ("", ("#zzzzzz",), ValueError)]),
        ])
    fams.append(("parse_hex_rgb", gen_hex_rgb))

    # 38. invert_mapping
    def gen_invert(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["invert_mapping", "reverse_dict", "group_keys_by_val"])
        src = textwrap.dedent(f"""\
            def {fn}(mapping: dict[str, int]) -> dict[int, list[str]]:
                inv: dict[int, list[str]] = {{}}
                for k, v in mapping.items():
                    inv.setdefault(v, []).append(k)
                for v in inv:
                    inv[v].sort()
                return inv
        """)
        keys = ["a", "b", "c", "d"]
        mp = {k: rng.randint(1, 2) for k in keys[: rng.randint(3, 4)]}
        return _format_verified_example(fn, src, [
            ("basic", [("", (mp,), None)]),
            ("edges", [("", ({},), None), ("", ({"z": 0, "a": 0},), None)]),
        ])
    fams.append(("invert_mapping", gen_invert))

    # 39. top_k_frequent
    def gen_topk(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["top_k_frequent", "most_common_k", "rank_top_k"])
        src = textwrap.dedent(f"""\
            def {fn}(items: list[str], k: int) -> list[str]:
                if k <= 0:
                    return []
                counts: dict[str, int] = {{}}
                for x in items:
                    counts[x] = counts.get(x, 0) + 1
                ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
                return [item for item, _ in ranked[:k]]
        """)
        pool = ["a", "b", "c", "d"]
        items = [rng.choice(pool) for _ in range(7)]
        return _format_verified_example(fn, src, [
            ("basic", [("", (items, 2), None), ("", (items, 10), None)]),
            ("edges", [("", ([], 3), None), ("", (items, 0), None), ("", (items, -1), None)]),
        ])
    fams.append(("top_k_frequent", gen_topk))

    # 40. merge_dicts_sum
    def gen_merge_sum(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["merge_dicts_sum", "add_counters", "combine_counts"])
        src = textwrap.dedent(f"""\
            def {fn}(a: dict[str, int], b: dict[str, int]) -> dict[str, int]:
                out = dict(a)
                for k, v in b.items():
                    out[k] = out.get(k, 0) + v
                return out
        """)
        d1 = {"x": rng.randint(1, 5), "y": rng.randint(1, 5)}
        d2 = {"y": rng.randint(1, 5), "z": rng.randint(-3, 5)}
        return _format_verified_example(fn, src, [
            ("basic", [("", (d1, d2), None)]),
            ("edges", [("", ({}, d2), None), ("", (d1, {}), None), ("", ({}, {}), None)]),
        ])
    fams.append(("merge_dicts_sum", gen_merge_sum))

    # 41. matrix_transpose
    def gen_transpose(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["matrix_transpose", "transpose_grid", "flip_rows_cols"])
        src = textwrap.dedent(f"""\
            def {fn}(grid: list[list[int]]) -> list[list[int]]:
                if not grid:
                    return []
                cols = len(grid[0])
                if any(len(row) != cols for row in grid):
                    raise ValueError("ragged matrix")
                return [[grid[r][c] for r in range(len(grid))] for c in range(cols)]
        """)
        g = [[rng.randint(1, 9) for _ in range(3)] for _ in range(2)]
        return _format_verified_example(fn, src, [
            ("basic", [("", (g,), None), ("", ([[5]],), None)]),
            ("edges", [("", ([],), None), ("", ([[], []],), None)]),
            ("errors", [("", ([[1, 2], [3]],), ValueError)]),
        ])
    fams.append(("matrix_transpose", gen_transpose))

    # 42. matrix_trace
    def gen_trace(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["matrix_trace", "diagonal_sum", "square_trace"])
        src = textwrap.dedent(f"""\
            def {fn}(grid: list[list[int]]) -> int:
                n = len(grid)
                if any(len(row) != n for row in grid):
                    raise ValueError("matrix must be square")
                return sum(grid[i][i] for i in range(n))
        """)
        n = rng.choice([2, 3])
        g = [[rng.randint(-5, 9) for _ in range(n)] for _ in range(n)]
        return _format_verified_example(fn, src, [
            ("basic", [("", (g,), None), ("", ([[7]],), None)]),
            ("edges", [("", ([],), None)]),
            ("errors", [("", ([[1, 2, 3], [4, 5, 6]],), ValueError)]),
        ])
    fams.append(("matrix_trace", gen_trace))

    # 43. symmetric_diff_sorted
    def gen_symdiff(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["symmetric_diff_sorted", "xor_lists_sorted", "exclusive_elements"])
        src = textwrap.dedent(f"""\
            def {fn}(a: list[int], b: list[int]) -> list[int]:
                return sorted(set(a) ^ set(b))
        """)
        a = _rand_ints(rng, 1, 8, 3, 5)
        b = _rand_ints(rng, 1, 8, 3, 5)
        return _format_verified_example(fn, src, [
            ("basic", [("", (a, b), None), ("", (a, a), None)]),
            ("edges", [("", ([], b), None), ("", ([], []), None)]),
        ])
    fams.append(("symmetric_diff_sorted", gen_symdiff))

    # 44. merge_intervals (disjoint from interval_intersection!)
    def gen_merge_iv(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["merge_intervals", "coalesce_ranges", "union_spans"])
        src = textwrap.dedent(f"""\
            def {fn}(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
                if not intervals:
                    return []
                ordered = sorted(intervals)
                merged = [ordered[0]]
                for start, end in ordered[1:]:
                    prev_s, prev_e = merged[-1]
                    if start <= prev_e:
                        merged[-1] = (prev_s, max(prev_e, end))
                    else:
                        merged.append((start, end))
                return merged
        """)
        s1 = rng.randint(1, 5)
        ivs = [(s1, s1 + 3), (s1 + 2, s1 + 6), (s1 + 8, s1 + 10)]
        return _format_verified_example(fn, src, [
            ("basic", [("", (ivs,), None), ("", ([(1, 4), (4, 5)],), None)]),
            ("edges", [("", ([],), None), ("", ([(5, 5)],), None)]),
        ])
    fams.append(("merge_intervals", gen_merge_iv))

    # 45. weighted_average
    def gen_wavg(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["weighted_average", "weighted_mean", "calc_weighted_avg"])
        src = textwrap.dedent(f"""\
            def {fn}(values: list[float], weights: list[float]) -> float:
                if len(values) != len(weights) or not values:
                    raise ValueError("mismatched or empty inputs")
                total_w = sum(weights)
                if total_w == 0:
                    raise ZeroDivisionError("zero total weight")
                return sum(v * w for v, w in zip(values, weights)) / total_w
        """)
        v = [float(rng.randint(2, 10) * 2) for _ in range(3)]
        w = [1.0, 2.0, 1.0]
        return _format_verified_example(fn, src, [
            ("basic", [("", (v, w), None), ("", ([10.0], [2.0]), None)]),
            ("errors", [("", ([], []), ValueError), ("", ([1.0, 2.0], [1.0]), ValueError), ("", ([1.0, 2.0], [1.0, -1.0]), ZeroDivisionError)]),
        ])
    fams.append(("weighted_average", gen_wavg))

    # 46. dot_product
    def gen_dot(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["dot_product", "inner_product", "vec_dot"])
        src = textwrap.dedent(f"""\
            def {fn}(a: list[int], b: list[int]) -> int:
                if len(a) != len(b):
                    raise ValueError("vectors must have equal length")
                return sum(x * y for x, y in zip(a, b))
        """)
        n = rng.randint(2, 4)
        a = [rng.randint(-5, 6) for _ in range(n)]
        b = [rng.randint(-5, 6) for _ in range(n)]
        return _format_verified_example(fn, src, [
            ("basic", [("", (a, b), None), ("", ([0] * n, b), None)]),
            ("edges", [("", ([], []), None)]),
            ("errors", [("", ([1, 2], [1]), ValueError)]),
        ])
    fams.append(("dot_product", gen_dot))

    # 47. count_inversions_adjacent (count descents)
    def gen_descents(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["count_descents", "num_drops", "count_decreases"])
        src = textwrap.dedent(f"""\
            def {fn}(nums: list[int]) -> int:
                return sum(1 for i in range(1, len(nums)) if nums[i] < nums[i - 1])
        """)
        arr = _rand_ints(rng, -5, 10, 3, 6)
        return _format_verified_example(fn, src, [
            ("basic", [("", (arr,), None), ("", ([5, 4, 3, 2],), None)]),
            ("edges", [("", ([],), None), ("", ([7],), None), ("", ([1, 1, 2, 3],), None)]),
        ])
    fams.append(("count_descents", gen_descents))

    # 48. find_peaks
    def gen_peaks(rng: random.Random) -> Optional[str]:
        fn = rng.choice(["find_peak_indices", "local_maxima_indices", "strict_peaks"])
        src = textwrap.dedent(f"""\
            def {fn}(nums: list[int]) -> list[int]:
                return [
                    i for i in range(1, len(nums) - 1)
                    if nums[i] > nums[i - 1] and nums[i] > nums[i + 1]
                ]
        """)
        arr = _rand_ints(rng, -4, 12, 4, 7)
        return _format_verified_example(fn, src, [
            ("basic", [("", (arr,), None), ("", ([1, 5, 2, 6, 3],), None)]),
            ("edges", [("", ([],), None), ("", ([1, 2],), None), ("", ([3, 3, 3],), None)]),
        ])
    fams.append(("find_peaks", gen_peaks))

    return fams


# --------------------------------------------------------------------------- #
# Teacher-distilled novel functions via live local qwen35-9b (127.0.0.1:18923)
# --------------------------------------------------------------------------- #
_TEACHER_TOPICS: List[Tuple[str, str]] = [
    ("is_power_of_two", "check whether an integer n is a power of two (n > 0 and n & (n-1) == 0)"),
    ("sum_even_squares", "return sum of squares of even integers in a list"),
    ("count_char_freq", "return a dict mapping each non-space lowercased character to its frequency"),
    ("longest_common_prefix", "return longest common prefix string among a list of strings ('' if empty)"),
    ("remove_adjacent_dupes", "collapse consecutive duplicate characters in a string into a single character"),
    ("is_subsequence", "check whether string s is a subsequence of string t"),
    ("find_missing_number", "given a list of n distinct ints from 0..n with one missing, return the missing int"),
    ("rotate_matrix_90", "rotate an n x n matrix 90 degrees clockwise (raise ValueError if not square)"),
    ("spiral_order_2d", "return elements of a 2D list in clockwise spiral order"),
    ("evaluate_rpn", "evaluate a Reverse Polish Notation expression list of tokens (+, -, *, //) raising ValueError on invalid"),
    ("compress_ranges", "summarize a sorted list of unique ints into compact range strings like '1-3' or '5'"),
    ("title_case_smart", "title-case words except small stopwords ('a','an','the','of','in') unless first word"),
    ("median_value", "compute the median float of a non-empty list of numbers, raising ValueError if empty"),
    ("mode_smallest", "return the most frequent int in a non-empty list (smallest on tie), raising ValueError if empty"),
    ("variance_pop", "compute population variance of a non-empty list of floats, raising ValueError if empty"),
    ("argmax_index", "return the first index of the maximum value in a non-empty list, raising ValueError if empty"),
    ("argmin_index", "return the first index of the minimum value in a non-empty list, raising ValueError if empty"),
    ("cumsum_reset_zero", "compute running sum of ints that resets to 0 whenever a 0 is encountered"),
    ("max_subarray_sum", "Kadane algorithm returning max contiguous subarray sum (raise ValueError on empty list)"),
    ("product_except_self", "return list where output[i] is product of all elements except nums[i]"),
    ("move_zeros_end", "return a new list with all 0s moved to the end while preserving non-zero order"),
    ("pair_sum_count", "count unique value pairs (a, b) with a <= b in list summing to target"),
    ("has_duplicate_within_k", "return True if any equal elements appear within index distance <= k"),
    ("sort_by_length_alpha", "sort list of strings by (len(s), s)"),
    ("group_anagrams_sorted", "group strings that are anagrams into sorted lists of sorted groups"),
    ("first_unique_char", "return index of first non-repeating character in string, or -1 if none"),
    ("hamming_distance_str", "compute Hamming distance between two equal-length strings, raising ValueError on mismatch"),
    ("levenshtein_dist", "compute Levenshtein edit distance between two short strings"),
    ("is_isomorphic_str", "return True if two strings are character-isomorphic"),
    ("word_pattern_match", "check if space-separated words follow a single-char pattern string"),
    ("extract_integers", "extract all signed integers from an arbitrary text string in order"),
    ("count_words_min_len", "count whitespace-separated words with length >= min_len (raise ValueError if min_len < 0)"),
    ("pad_left_zeros", "left-pad a non-negative integer string with zeros to width (raise ValueError if width < 0)"),
    ("strip_html_tags", "remove simple <...> tags from a string without regex"),
    ("escape_csv_field", "quote a CSV string field if it contains comma, quote, or newline"),
    ("parse_bool_flag", "parse 'true'/'yes'/'1'/'on' -> True and 'false'/'no'/'0'/'off' -> False else raise ValueError"),
    ("format_mm_ss", "format non-negative total seconds as 'MM:SS', raising ValueError if negative"),
    ("parse_mm_ss", "parse 'MM:SS' into total seconds, raising ValueError on bad format or seconds >= 60"),
    ("is_valid_ipv4", "check if string is a valid dotted IPv4 address (4 octets 0..255, no leading zeros)"),
    ("mask_email_user", "mask email local part keeping first char and domain (raise ValueError if invalid)"),
    ("flatten_dict_dots", "flatten nested dict[str, Any] joining keys with '.'"),
    ("deep_get_path", "retrieve nested dict value along list of keys with default fallback"),
    ("filter_dict_keys", "return new dict keeping only keys present in allowed set"),
    ("diff_dicts", "return (added_keys, removed_keys, changed_keys) sorted lists between two dicts"),
    ("remap_dict_keys", "rename keys in a dict according to a key_map dict"),
    ("histogram_bins", "count how many values fall into each half-open bin defined by sorted edges"),
    ("bucket_by_parity", "split integers into {'even': [...], 'odd': [...]} preserving order"),
    ("transpose_dict_list", "convert list of dicts with shared keys into dict of lists"),
    ("polynomial_eval", "evaluate polynomial coefficients [c0, c1, c2, ...] at x using Horner's rule"),
    ("tribonacci_n", "compute nth Tribonacci number (0, 0, 1, 1, 2, 4, ...), raising ValueError if n < 0"),
    ("pascal_row", "return nth row (0-indexed) of Pascal's triangle, raising ValueError if n < 0"),
    ("is_perfect_square", "return True iff integer n >= 0 is a perfect square"),
    ("integer_sqrt_floor", "compute floor(sqrt(n)) for n >= 0 using binary search, raising ValueError if n < 0"),
    ("base_convert_str", "convert non-negative int n to string in base 2..16, raising ValueError on invalid args"),
    ("from_binary_str", "parse binary string (optional '0b' prefix) to int, raising ValueError on invalid chars"),
    ("count_set_bits", "count 1-bits in non-negative integer n, raising ValueError if n < 0"),
    ("reverse_bits_8", "reverse the 8 bits of an integer in 0..255, raising ValueError if out of range"),
    ("manhattan_distance", "compute Manhattan distance between two equal-dim integer tuples, raising ValueError on mismatch"),
    ("chebyshev_distance", "compute Chebyshev distance between two equal-dim integer tuples, raising ValueError on mismatch"),
    ("bounding_box_2d", "given non-empty list of (x, y) points return (min_x, min_y, max_x, max_y), raising ValueError if empty"),
    ("is_monotonic_list", "return True if list of ints is non-decreasing or non-increasing"),
    ("strictly_alternating_signs", "return True if consecutive non-zero numbers alternate signs (False if any 0)"),
    ("find_equilibrium_index", "return first index where sum of left elements equals sum of right elements, or -1"),
    ("min_jumps_greedy", "return True if you can reach last index where nums[i] is max jump length"),
    ("stock_max_profit", "return maximum single buy-then-sell profit from list of prices (0 if none)"),
    ("can_partition_equal_halves", "return True if list of non-negative ints can be split into two equal-sum subsets"),
    ("unique_paths_grid", "count grid paths from top-left to bottom-right in m x n grid, raising ValueError if m<=0 or n<=0"),
    ("coin_change_min", "return fewest coins needed to make amount (or -1 if impossible; raise ValueError if amount < 0)"),
    ("decode_rle_pairs", "expand list of (char, count) pairs back to string (raise ValueError if count < 0)"),
    ("zigzag_concat", "interleave characters of string across k zigzag rows (raise ValueError if k <= 0)"),
    ("count_substrings_overlap", "count overlapping occurrences of non-empty needle in haystack (raise ValueError if empty needle)"),
    ("replace_nth_occurrence", "replace only the nth (1-based) occurrence of old with new in text"),
    ("longest_word_tie_first", "return the longest word in text (first on tie), or '' if no words"),
    ("char_frequency_top", "return most frequent non-space char (lex smallest on tie), or None if none"),
    ("is_valid_identifier_ascii", "check if string is a non-empty ASCII Python identifier (letters/digits/_, not starting with digit)"),
    ("split_balanced_commas", "split string by top-level commas ignoring commas inside parentheses"),
    ("parse_range_spec", "parse '1,3-5,8' into sorted list of ints, raising ValueError on invalid range"),
    ("normalize_posix_path", "simplify a POSIX path resolving '.' and '..' components"),
    ("semver_compare", "compare two 'M.m.p' version strings returning -1, 0, or 1"),
    ("luhn_checksum_valid", "validate a digit string using Luhn checksum algorithm (False if non-digits or len < 2)"),
    ("isbn10_valid", "validate a 10-character ISBN-10 string (ignoring hyphens)"),
    ("rle_bit_runs", "return list of consecutive 1-bit run lengths in a binary string"),
    ("sparse_dot_product", "compute dot product of two sparse dict[int, float] vectors"),
    ("normalize_l1_vec", "normalize list of non-negative floats to sum to 1.0, raising ValueError if sum <= 0"),
    ("softmax_stable_list", "compute numerically stable softmax over non-empty list of floats, raising ValueError if empty"),
    ("cosine_sim_vecs", "compute cosine similarity of two equal-length non-zero float vectors, raising ValueError otherwise"),
    ("pairwise_diffs", "return list of consecutive differences [nums[i] - nums[i-1]]"),
    ("cumulative_products", "return list of running products of integers"),
    ("window_max_vals", "return sliding window maxima for window k > 0 (raise ValueError if k <= 0)"),
    ("window_min_vals", "return sliding window minima for window k > 0 (raise ValueError if k <= 0)"),
    ("kth_smallest_unique", "return 1-indexed kth smallest unique int in list, raising ValueError if k out of range"),
    ("partition_pivot", "partition list into (less, equal, greater) relative to pivot"),
    ("merge_k_sorted_lists", "merge a list of sorted integer lists into one sorted list"),
    ("insert_sorted_pos", "return insertion index to keep sorted list sorted (leftmost)"),
    ("count_occurrences_sorted", "count occurrences of target in a sorted list using binary search"),
    ("find_rotation_point", "find index of minimum element in a rotated strictly-increasing list (raise ValueError if empty)"),
    ("is_heap_min", "return True if list satisfies binary min-heap property"),
    ("bfs_shortest_hops", "given unweighted adjacency dict, start, goal return shortest hop count or -1"),
    ("has_cycle_directed", "given adjacency dict return True if directed graph contains a cycle"),
    ("topo_sort_lex", "return lexicographically smallest topological order of DAG, raising ValueError if cyclic"),
]


def _query_teacher_one(
    func_name: str,
    desc: str,
    endpoint: str,
    model_id: str,
    timeout: float = 35.0,
) -> Optional[Dict[str, Any]]:
    prompt = (
        f"Write a clean, self-contained Python function `{func_name}` that implements: {desc}.\n"
        f"Then write `import pytest` followed by 4 concise `def test_{func_name}_...():` functions "
        f"(EXACTLY 1 crisp `assert` or `with pytest.raises(...)` statement per test function) covering basic, empty/zero, "
        f"boundary, and error cases.\n"
        f"Rules: pure Python stdlib only (no external packages, no I/O, no randomness), exact valid Python syntax, "
        f"NO markdown fences, NO prose explanations."
    )
    payload = {
        "model": model_id,
        "messages": [
            {"role": "system", "content": "Output ONLY valid executable Python code. No markdown, no comments outside code."},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": 520,
        "temperature": 0.45,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None

    content = (data.get("choices", [{}])[0].get("message", {}).get("content") or "").strip()
    if not content:
        return None
    # Strip markdown fences if any
    if "```" in content:
        parts = content.split("```")
        if len(parts) >= 2:
            body = parts[1]
            if body.startswith("python"):
                body = body[6:]
            content = body.strip()

    if not is_leak_free(content):
        return None

    ok, _, has_a, asserts = validate_test_ast(content, target_func=func_name)
    if not ok or not has_a or len(asserts) < 3:
        return None

    # Split cleanly into reference_code (everything before first `def test_`) and test_code
    lines = content.splitlines()
    split_idx = None
    for i, ln in enumerate(lines):
        if ln.startswith("def test_"):
            split_idx = i
            break
    if split_idx is None or split_idx < 2:
        return None
    ref_code = "\n".join(lines[:split_idx]).strip()
    test_code = "\n".join(lines[split_idx:]).strip()
    if f"def {func_name}(" not in ref_code:
        return None

    passed, _, _ = run_test_in_sandbox(ref_code, test_code, timeout=3.0)
    if not passed:
        return None

    return {
        "family": f"teacher_{func_name}",
        "source": "teacher_qwen35_9b",
        "code": content.strip() + "\n",
    }


def build_verified_codet_dataset(
    output_jsonl: Path,
    repo_root: Path,
    per_family_count: int = 60,
    use_teacher: bool = True,
    teacher_endpoint: str = "http://127.0.0.1:18923/v1/chat/completions",
    teacher_model: str = "qwen35-9b",
    teacher_workers: int = 4,
    seed: int = 1337,
) -> Dict[str, Any]:
    """Generate, execute-verify, leak-check, and save the full v2 CodeT corpus."""
    rng = random.Random(seed)
    families = _build_family_generators()
    fam_names = [name for name, _ in families]
    rng.shuffle(fam_names)
    fam_map = dict(families)

    # Strictly unseen family split: 8 families for val, 40 families for train
    val_families = set(fam_names[:8])
    train_families = set(fam_names[8:])

    records: List[Dict[str, Any]] = []
    prog_train = 0
    prog_val = 0

    for fam_name, gen_fn in families:
        split = "val" if fam_name in val_families else "train"
        target_n = 16 if split == "val" else per_family_count
        seen_hashes: set[str] = set()
        attempts = 0
        made = 0
        while made < target_n and attempts < target_n * 4:
            attempts += 1
            code = gen_fn(rng)
            if code is None or code in seen_hashes:
                continue
            if not is_leak_free(code):
                continue
            seen_hashes.add(code)
            records.append({
                "split": split,
                "source": "programmatic_verified",
                "family": fam_name,
                "code": code,
            })
            made += 1
            if split == "train":
                prog_train += 1
            else:
                prog_val += 1

    # Source B: Teacher-distilled examples from live qwen35-9b (sandbox-verified!)
    teacher_train = 0
    teacher_val = 0
    if use_teacher:
        topics = list(_TEACHER_TOPICS)
        rng.shuffle(topics)
        t0 = time.perf_counter()
        teacher_ok: List[Dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=teacher_workers) as ex:
            futs = [
                ex.submit(_query_teacher_one, fn, desc, teacher_endpoint, teacher_model)
                for fn, desc in topics
            ]
            for fut in as_completed(futs):
                rec = fut.result()
                if rec is not None:
                    teacher_ok.append(rec)
        # Split teacher problems 85% train / 15% val
        n_tval = max(4, int(len(teacher_ok) * 0.15)) if teacher_ok else 0
        for idx, rec in enumerate(teacher_ok):
            rec["split"] = "val" if idx < n_tval else "train"
            records.append(rec)
            if rec["split"] == "train":
                teacher_train += 1
            else:
                teacher_val += 1
        print(
            f"[Corpus] Teacher qwen35-9b verified: {len(teacher_ok)}/{len(topics)} passed sandbox "
            f"(train={teacher_train}, val={teacher_val}) in {time.perf_counter() - t0:.1f}s",
            flush=True,
        )

    # Source C: Clean repo tests/*.py (strictly excluding test_photon_uptrain & held-out funcs)
    repo_train = 0
    repo_val = 0
    test_files = sorted(
        Path(p)
        for p in glob.glob(str(repo_root / "tests" / "*.py"))
        if "photon_uptrain" not in os.path.basename(p)
    )
    rng.shuffle(test_files)
    n_rval = max(1, len(test_files) // 6) if test_files else 0
    for idx, p in enumerate(test_files):
        try:
            txt = p.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(txt.strip()) < 100 or not is_leak_free(txt):
            continue
        split = "val" if idx < n_rval else "train"
        records.append({
            "split": split,
            "source": "repo_tests",
            "family": p.stem,
            "code": txt,
        })
        if split == "train":
            repo_train += 1
        else:
            repo_val += 1

    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with output_jsonl.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")

    summary = {
        "output_path": str(output_jsonl),
        "total_records": len(records),
        "programmatic_train": prog_train,
        "programmatic_val": prog_val,
        "programmatic_train_families": len(train_families),
        "programmatic_val_families": len(val_families),
        "teacher_train": teacher_train,
        "teacher_val": teacher_val,
        "repo_train": repo_train,
        "repo_val": repo_val,
        "held_out_blocked": sorted(HELD_OUT_FUNC_NAMES),
        "leak_free_verified": True,
    }
    print(f"[Corpus] Summary: {json.dumps(summary, indent=2)}", flush=True)
    return summary


if __name__ == "__main__":
    build_verified_codet_dataset(
        output_jsonl=Path("output/photon_uptrain/codet_corpus_v2.jsonl"),
        repo_root=Path("."),
        per_family_count=75,
        use_teacher=True,
    )
