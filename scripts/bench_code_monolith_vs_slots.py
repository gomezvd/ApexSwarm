#!/usr/bin/env python3
"""Head-to-Head Benchmark: 8-Lane Monolithic CodeT vs 8-Lane `ComponentSwarm`.

Evaluates complex multi-subsystem Python 3.12 engineering tasks (~250-400 lines)
against strict 15-assertion hidden reference test suites in `apex_sandbox`:

  1. `mini_sql_engine`  — SQL lexer/parser + 3-valued NULL boolean evaluator +
                          INNER/LEFT JOIN + GROUP BY / HAVING / aggregates / ORDER BY / LIMIT.
  2. `bytecode_vm_gc`   — Lexical compiler + stack bytecode VM (closures, upvalues,
                          recursion, arrays/maps) + mark-and-sweep cycle-collecting GC.
  3. `rigid2d_physics`  — 2D spatial hash broadphase + SAT/circle/AABB manifold
                          narrowphase + sequential impulse velocity/position solver.

Compares:
  - **Method A (`monolith_8lanes`)**: 8 parallel monolithic lanes (`max_tokens=4096`,
    `reasoning_effort="low"`) scored via self-generated sandbox check + CodeT consensus.
  - **Method B (`component_swarm_8lanes`)**: `ComponentSwarm(lanes=8, reasoning_effort="low")`.

Persists detailed metrics and generated artifacts to:
  `output/apex_swarm/code_monolith_vs_slots/summary.json`
"""

from __future__ import annotations

import argparse
import ast
import asyncio
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import sys
import time
from typing import Any

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

from apex_component_swarm import (  # noqa: E402
    BackendChatFn,
    ComponentSwarm,
    _add_usage,
    _extract_choice_content,
    _new_usage,
    make_http_backend_chat,
    run_sandbox_test_harness,
    strip_main_guard,
)
from swarm_code_utils import (  # noqa: E402
    extract_code_block,
    is_valid_python_syntax,
)

VALID_METHODS: tuple[str, ...] = ("monolith_8lanes", "component_swarm_8lanes")

MONOLITH_SYSTEM_PROMPT = (
    "You are a Principal Python 3.12 Systems Engineer. "
    "Implement the complete, self-contained Python 3.12 module specified by the user using ONLY "
    "the Python standard library. Include a concise `if __name__ == '__main__':` self-test block "
    "at the bottom with `assert` checks covering core and edge cases. "
    "Output a single ```python ... ``` block."
)


BENCHMARK_TASKS: dict[str, dict[str, str]] = {
    "mini_sql_engine": {
        "title": "In-Memory Relational SQL Engine (Parser + 3VL + Joins + Grouping)",
        "prompt": """Implement a self-contained Python 3.12 in-memory relational SQL engine exposing `class MiniSQLEngine`:

Public API:
- `MiniSQLEngine()`:
  - `create_table(self, name: str, columns: list[str], rows: list[dict[str, Any]] | None = None) -> None`
    Creates a table (table names are case-insensitive; preserve declared column names). If `rows` is provided, insert copies of each row dict, filling omitted declared columns with `None`.
  - `insert(self, table: str, row: dict[str, Any]) -> None`
    Appends one row dict to `table`, filling omitted declared columns with `None` (raises `KeyError` or `ValueError` if table does not exist).
  - `execute(self, sql: str) -> list[dict[str, Any]]`
    Parses and executes a `SELECT` query (with optional trailing `;`) and returns a list of result dicts.

Required SQL Features & Exact Semantics:
1. Clauses (case-insensitive keywords):
   `SELECT [DISTINCT] <select_list> FROM <table> [AS <alias>] ([INNER] JOIN | LEFT [OUTER] JOIN <table> [AS <alias>] ON <cond>)* [WHERE <cond>] [GROUP BY <expr>, ...] [HAVING <cond>] [ORDER BY <expr> [ASC|DESC], ...] [LIMIT <int> [OFFSET <int>]]`
2. Literals & Identifiers:
   - Integers, floats, single-quoted strings `'...'` (with SQL `''` escaped single quote -> `'`), `NULL`, `TRUE`, `FALSE`.
   - Unquoted identifiers (`col`) and qualified column references (`table_or_alias.col`).
   - Output dict keys in `SELECT`:
     * `SELECT *`: includes all columns in join order using bare column name if unique across joined tables, else `alias_or_table.col`.
     * `SELECT expr AS alias`: key MUST be `alias`.
     * `SELECT tbl.col` or `SELECT col` without `AS`: key is bare `col`.
3. Expressions & SQL Three-Valued Logic (`TRUE`, `FALSE`, `UNKNOWN`):
   - Arithmetic `+`, `-`, `*`, `/` (`/` performs float division; if either operand is `None`, arithmetic returns `None`), unary `-`, parentheses `(...)`.
   - Comparisons: `=`, `!=`, `<>`, `<`, `<=`, `>`, `>=`. If EITHER operand is `None` (`NULL`), every comparison returns `UNKNOWN` (never `TRUE` and never `FALSE`!).
   - `expr IS NULL` -> `TRUE` iff `expr is None`, else `FALSE`. `expr IS NOT NULL` -> `TRUE` iff `expr is not None`, else `FALSE`.
   - Boolean operators with strict SQL precedence (`NOT` > `AND` > `OR`, overridable by parentheses):
     * `NOT TRUE -> FALSE`, `NOT FALSE -> TRUE`, `NOT UNKNOWN -> UNKNOWN`
     * `FALSE AND UNKNOWN -> FALSE`, `TRUE AND UNKNOWN -> UNKNOWN`, `UNKNOWN AND UNKNOWN -> UNKNOWN`
     * `TRUE OR UNKNOWN -> TRUE`, `FALSE OR UNKNOWN -> UNKNOWN`, `UNKNOWN OR UNKNOWN -> UNKNOWN`
   - `WHERE`, `ON`, and `HAVING` retain ONLY rows/groups where the predicate evaluates to `TRUE` (`FALSE` and `UNKNOWN` are excluded).
4. Joins:
   - Support chaining 1 or more `INNER JOIN` / `JOIN` and `LEFT JOIN` / `LEFT OUTER JOIN` clauses across 2 or 3+ tables.
   - `LEFT JOIN` emits 1 row padded with `None` for all right-table columns whenever zero right rows satisfy the `ON` condition (`TRUE`).
5. Grouping & Aggregates:
   - `COUNT(*)` counts all rows in the group (returns `0` on empty input).
   - `COUNT(expr)` counts non-`None` values of `expr` (returns `0` if none).
   - `SUM(expr)`, `AVG(expr)` (float), `MIN(expr)`, `MAX(expr)` ignore `None` values and return `None` when zero non-`None` values exist.
   - Aggregate `SELECT` WITHOUT `GROUP BY` over an empty filtered result set MUST still return 1 summary row (e.g. `[{'cnt': 0, 'total': None}]`).
   - `GROUP BY` coalesces `None` group keys together into a single `None` group (standard SQL `GROUP BY` behavior).
   - `HAVING` supports arbitrary boolean combinations (`AND`/`OR`/`NOT`) over aggregate calls (even aggregates not repeated in `SELECT`) and `GROUP BY` columns.
6. `DISTINCT`, `ORDER BY`, `LIMIT` / `OFFSET`:
   - `ORDER BY` supports multiple keys (`ASC` default, or `DESC`), referencing either `SELECT` aliases or source columns/expressions.
   - `NULL` (`None`) ordering rule: `None` sorts LAST in `ASC` (`NULLS LAST`) and FIRST in `DESC` (`NULLS FIRST`).
   - `LIMIT n` and optional `OFFSET m` slice the ordered result rows.""",
        "hidden_tests": """
def _make_sample_db():
    db = MiniSQLEngine()
    db.create_table(
        "users",
        ["id", "name", "dept", "salary"],
        [
            {"id": 1, "name": "Alice", "dept": "Eng", "salary": 120},
            {"id": 2, "name": "Bob", "dept": "Eng", "salary": 90},
            {"id": 3, "name": "Cara", "dept": "Sales", "salary": 110},
            {"id": 4, "name": "Dan", "dept": "Sales", "salary": None},
            {"id": 5, "name": "O'Reilly", "dept": None, "salary": 80},
        ],
    )
    db.create_table(
        "orders",
        ["id", "user_id", "amount", "status"],
        [
            {"id": 101, "user_id": 1, "amount": 50, "status": "paid"},
            {"id": 102, "user_id": 1, "amount": 150, "status": "paid"},
            {"id": 103, "user_id": 2, "amount": 40, "status": "pending"},
            {"id": 104, "user_id": 3, "amount": 200, "status": "paid"},
            {"id": 105, "user_id": 3, "amount": None, "status": "paid"},
        ],
    )
    db.create_table(
        "payments",
        ["order_id", "method", "fee"],
        [
            {"order_id": 101, "method": "card", "fee": 2},
            {"order_id": 104, "method": "wire", "fee": 5},
        ],
    )
    return db

def check_01_basic_select_arithmetic_and_escaped_quote():
    db = _make_sample_db()
    rows = db.execute("SELECT name, salary * 2 + 10 AS comp FROM users WHERE name = 'O''Reilly';")
    assert rows == [{"name": "O'Reilly", "comp": 170}]

def check_02_boolean_precedence_not_and_or():
    db = _make_sample_db()
    # Precedence: dept = 'Eng' AND NOT salary = 90 binds tighter than OR
    rows = db.execute(
        "SELECT id FROM users WHERE id = 3 OR dept = 'Eng' AND NOT salary = 90 ORDER BY id ASC"
    )
    assert [r["id"] for r in rows] == [1, 3]
    rows_paren = db.execute(
        "SELECT id FROM users WHERE (id = 3 OR dept = 'Eng') AND NOT salary = 90 ORDER BY id ASC"
    )
    assert [r["id"] for r in rows_paren] == [1, 3]

def check_03_three_valued_null_comparisons_and_not():
    db = _make_sample_db()
    # Dan has salary=None: both `salary != 120` and `NOT (salary = 120)` are UNKNOWN -> excluded!
    r1 = db.execute("SELECT id FROM users WHERE salary != 120 ORDER BY id ASC")
    assert [r["id"] for r in r1] == [2, 3, 5]
    r2 = db.execute("SELECT id FROM users WHERE NOT (salary = 120) ORDER BY id ASC")
    assert [r["id"] for r in r2] == [2, 3, 5]

def check_04_three_valued_or_and_is_null():
    db = _make_sample_db()
    # Dan (id=4, salary=None): TRUE OR UNKNOWN -> TRUE; FALSE OR UNKNOWN -> UNKNOWN (excluded)
    r_true = db.execute("SELECT id FROM users WHERE id = 4 AND (TRUE OR salary = 999)")
    assert [r["id"] for r in r_true] == [4]
    r_false = db.execute("SELECT id FROM users WHERE id = 4 AND (FALSE OR salary = 999)")
    assert r_false == []
    r_null = db.execute("SELECT id FROM users WHERE salary IS NULL OR dept IS NULL ORDER BY id ASC")
    assert [r["id"] for r in r_null] == [4, 5]

def check_05_inner_join_with_aliases():
    db = _make_sample_db()
    rows = db.execute(
        "SELECT u.name AS uname, o.id AS oid FROM users AS u "
        "INNER JOIN orders AS o ON u.id = o.user_id "
        "WHERE o.status = 'paid' AND o.amount IS NOT NULL ORDER BY o.id ASC"
    )
    assert rows == [
        {"uname": "Alice", "oid": 101},
        {"uname": "Alice", "oid": 102},
        {"uname": "Cara", "oid": 104},
    ]

def check_06_multi_table_chained_left_joins():
    db = _make_sample_db()
    rows = db.execute(
        "SELECT u.name AS name, o.id AS oid, p.method AS method "
        "FROM users u "
        "LEFT JOIN orders o ON u.id = o.user_id AND o.status = 'paid' "
        "LEFT JOIN payments p ON o.id = p.order_id "
        "WHERE u.id <= 4 "
        "ORDER BY u.id ASC, o.id ASC"
    )
    assert rows == [
        {"name": "Alice", "oid": 101, "method": "card"},
        {"name": "Alice", "oid": 102, "method": None},
        {"name": "Bob", "oid": None, "method": None},
        {"name": "Cara", "oid": 104, "method": "wire"},
        {"name": "Cara", "oid": 105, "method": None},
        {"name": "Dan", "oid": None, "method": None},
    ]

def check_07_left_join_on_vs_where_filtering():
    db = _make_sample_db()
    # Unmatched left join rows have o.id IS NULL
    unmatched = db.execute(
        "SELECT u.id AS uid FROM users u LEFT JOIN orders o ON u.id = o.user_id "
        "WHERE o.id IS NULL ORDER BY u.id ASC"
    )
    assert [r["uid"] for r in unmatched] == [4, 5]

def check_08_group_by_with_null_group_coalescing():
    db = _make_sample_db()
    rows = db.execute(
        "SELECT dept, COUNT(*) AS n, COUNT(salary) AS n_sal "
        "FROM users GROUP BY dept ORDER BY dept ASC"
    )
    # NULL dept sorts LAST in ASC
    assert rows == [
        {"dept": "Eng", "n": 2, "n_sal": 2},
        {"dept": "Sales", "n": 2, "n_sal": 1},
        {"dept": None, "n": 1, "n_sal": 1},
    ]

def check_09_aggregates_ignore_nulls():
    db = _make_sample_db()
    rows = db.execute(
        "SELECT COUNT(*) AS c_all, COUNT(amount) AS c_amt, SUM(amount) AS s_amt, "
        "AVG(amount) AS a_amt, MIN(amount) AS min_amt, MAX(amount) AS max_amt "
        "FROM orders WHERE user_id = 3"
    )
    assert len(rows) == 1
    r = rows[0]
    assert r["c_all"] == 2 and r["c_amt"] == 1
    assert r["s_amt"] == 200 and abs(r["a_amt"] - 200.0) < 1e-9
    assert r["min_amt"] == 200 and r["max_amt"] == 200

def check_10_global_aggregate_on_empty_filtered_rows():
    db = _make_sample_db()
    rows = db.execute(
        "SELECT COUNT(*) AS cnt, SUM(salary) AS total, AVG(salary) AS mean_sal "
        "FROM users WHERE 1 = 0"
    )
    assert rows == [{"cnt": 0, "total": None, "mean_sal": None}]

def check_11_group_by_having_boolean_aggregates():
    db = _make_sample_db()
    rows = db.execute(
        "SELECT user_id, SUM(amount) AS total "
        "FROM orders "
        "GROUP BY user_id "
        "HAVING COUNT(*) >= 2 AND SUM(amount) >= 200 "
        "ORDER BY user_id ASC"
    )
    assert rows == [
        {"user_id": 1, "total": 200},
        {"user_id": 3, "total": 200},
    ]

def check_12_select_distinct_with_nulls():
    db = _make_sample_db()
    db.insert("users", {"id": 6, "name": "Eve", "dept": None, "salary": 75})
    rows = db.execute("SELECT DISTINCT dept FROM users ORDER BY dept ASC")
    assert rows == [{"dept": "Eng"}, {"dept": "Sales"}, {"dept": None}]

def check_13_order_by_multi_key_and_null_direction():
    db = _make_sample_db()
    asc_rows = db.execute("SELECT id, salary FROM users ORDER BY salary ASC, id ASC")
    assert [r["id"] for r in asc_rows] == [5, 2, 3, 1, 4]
    desc_rows = db.execute("SELECT id, salary FROM users ORDER BY salary DESC, id ASC")
    assert [r["id"] for r in desc_rows] == [4, 1, 3, 2, 5]

def check_14_limit_and_offset():
    db = _make_sample_db()
    rows = db.execute("SELECT id FROM users ORDER BY id ASC LIMIT 2 OFFSET 2")
    assert rows == [{"id": 3}, {"id": 4}]

def check_15_end_to_end_analytical_pipeline():
    db = _make_sample_db()
    rows = db.execute(
        "SELECT u.dept AS dept, COUNT(o.id) AS order_cnt, SUM(o.amount) AS rev "
        "FROM users u "
        "LEFT JOIN orders o ON u.id = o.user_id "
        "WHERE u.dept IS NOT NULL "
        "GROUP BY u.dept "
        "HAVING COUNT(o.id) >= 2 "
        "ORDER BY rev DESC, dept ASC "
        "LIMIT 5"
    )
    assert rows == [
        {"dept": "Eng", "order_cnt": 3, "rev": 240},
        {"dept": "Sales", "order_cnt": 2, "rev": 200},
    ]
""",
    },
    "bytecode_vm_gc": {
        "title": "Lexical Stack Bytecode Compiler + VM + Mark-and-Sweep Tracing GC",
        "prompt": """Implement a self-contained Python 3.12 bytecode compiler, stack-based virtual machine, and mark-and-sweep tracing garbage collector exposing `class VirtualMachine`:

Public API:
- `VirtualMachine(*, gc_threshold: int = 64, max_heap_objects: int = 10000)`
  - `gc_threshold`: when heap allocations since the last GC reach `gc_threshold`, automatically run a mark-and-sweep GC cycle before completing allocation.
  - `max_heap_objects`: if live heap objects exceed `max_heap_objects`, first run `collect_garbage()`; if live heap objects STILL exceed `max_heap_objects`, raise `MemoryError("Heap limit exceeded")`.
- `run(self, source: str) -> Any`
  Compiles `source` into stack bytecode (not `eval`/`exec` or AST-walking!), executes it in the VM's persistent global state, and returns the Python-native value of the last executed top-level statement (`let`/`fn`/`while` without expression value return `None`; expression statements and `if` blocks return their last evaluated value):
  - Primitives convert directly to `int`, `float`, `bool`, `str`, `None`.
  - Heap arrays/maps convert to Python `list`/`dict` (handling cyclic graphs safely by returning `"[...]"` / `"{...}"` placeholder if self-referential on conversion).
  - Returning a closure at top level returns a string starting with `"<fn"`.
- `collect_garbage(self) -> int`
  Performs an immediate stop-the-world **Mark-and-Sweep Tracing GC** starting from all VM roots (globals, operand stack, active call frames, open/closed upvalues of reachable closures) and sweeps unreachable heap objects (including arbitrary reference cycles!). Returns the integer count of freed heap objects in this pass.
- `heap_stats(self) -> dict[str, int]`
  Returns a dict with exact keys:
  - `"live_objects"`: currently live managed heap objects (every runtime Array, Map, and Closure instance MUST be allocated on the managed heap; primitives `int`/`float`/`bool`/`str`/`nil` are unboxed values).
  - `"total_allocated"`: cumulative managed heap objects allocated since VM initialization.
  - `"total_freed"`: cumulative managed heap objects swept by GC.
  - `"gc_runs"`: total GC cycles executed (automatic + manual).

Language Grammar & Semantics:
- Comments: `// ...` to end of line. Statements may end with optional `;` or newline.
- Literals: `int` (`42`), `float` (`3.5`), `"string"` (supports `\\n`, `\\t`, `\\"`), `true`, `false`, `nil` (`None`), array `[e1, e2, ...]`, map `{"k": v1, ...}` (note: `{ ... }` at statement start is a lexical block; in expression position `( { ... } )`, `let m = {};`, `return {"a": 1};`, `[{}]`, it is a map literal).
- Declarations & Statements:
  - `let x = expr;` (declares lexical variable in current block/function scope; `let x;` defaults to `nil`).
  - `x = expr;` (assigns to nearest enclosing lexical variable `x` or global `x`; raises `NameError` if `x` was never declared).
  - `target[idx] = expr;` (mutates heap array element at integer index or heap map entry at key).
  - `fn name(a, b) { ... }` (declares named function in current scope and binds it so recursion works) and first-class expression `fn(a, b) { ... }`. Implicitly returns `nil` if execution reaches `}` without `return`.
  - `return expr;` and `return;` (returns `nil`).
  - `if (cond) { ... } else if (cond2) { ... } else { ... }` and `while (cond) { ... }` and nested `{ ... }` lexical blocks.
  - Truthiness: ONLY `false` and `nil` are falsy; `0`, `""`, `[]`, `{}` are truthy (or `false`/`nil` falsy — tests use explicit booleans in conditions and `&&`/`||`).
- Operators (standard precedence):
  - Postfix call `f(a, b)` and index `x[k]` (chainable: `make(1)(2)`, `grid[1][0]`). Out-of-bounds array index (support `0 <= i < n` and negative `-n <= i < 0`) raises `IndexError`; missing map key raises `KeyError`.
  - Unary `-x`, `!x`.
  - Multiplicative `*`, `/` (float division), `%`.
  - Additive `+` (numeric addition OR string concatenation `"a" + "b"`), `-`.
  - Relational `<`, `<=`, `>`, `>=` and equality `==`, `!=`.
  - Short-circuit logical `&&` and `||` (must NOT evaluate RHS when short-circuited!).
- Built-in global functions:
  - `len(x)` -> `int` length of `str`, array, or map.
  - `push(arr, val)` -> appends `val` to heap array `arr` in-place and returns new `int` length.
  - `keys(map_obj)` -> allocates and returns a new heap array containing `map_obj`'s keys in insertion order.""",
        "hidden_tests": """
def check_01_arithmetic_precedence_and_strings():
    vm = VirtualMachine()
    assert vm.run("2 + 3 * 4 - (10 / 4)") == 11.5
    assert vm.run("-5 + 17 % 5") == -3
    assert vm.run('"hello" + " " + "world"') == "hello world"
    assert vm.run("!(3 > 5) && (4 <= 4)") is True

def check_02_short_circuit_and_or():
    vm = VirtualMachine()
    res = vm.run('''
        let side = 0;
        fn bump() { side = side + 1; return true; }
        let a = false && bump();
        let b = true || bump();
        side;
    ''')
    assert res == 0

def check_03_lexical_block_shadowing():
    vm = VirtualMachine()
    res = vm.run('''
        let x = 10;
        let inner_seen = 0;
        {
            let x = 25;
            {
                x = x + 5;
            }
            inner_seen = x;
        }
        [x, inner_seen];
    ''')
    assert res == [10, 30]

def check_04_control_flow_if_else_while():
    vm = VirtualMachine()
    res = vm.run('''
        let i = 1;
        let acc = 0;
        while (i <= 15) {
            if (i % 15 == 0) {
                acc = acc + 100;
            } else if (i % 3 == 0) {
                acc = acc + 10;
            } else {
                acc = acc + 1;
            }
            i = i + 1;
        }
        acc;
    ''')
    # 1..15: one 15 (+100), four multiples of 3 (3,6,9,12 -> +40), ten others (+10) = 150
    assert res == 150

def check_05_recursive_functions():
    vm = VirtualMachine()
    res = vm.run('''
        fn fib(n) {
            if (n <= 1) { return n; }
            return fib(n - 1) + fib(n - 2);
        }
        fib(10);
    ''')
    assert res == 55

def check_06_curried_first_class_closures():
    vm = VirtualMachine()
    res = vm.run('''
        fn make_linear(a) {
            return fn(b) {
                return fn(x) {
                    return a * x + b;
                };
            };
        }
        make_linear(3)(7)(5);
    ''')
    assert res == 22

def check_07_shared_mutable_upvalues_across_sibling_closures():
    vm = VirtualMachine()
    res = vm.run('''
        fn make_account(initial) {
            let bal = initial;
            let deposit = fn(x) { bal = bal + x; return bal; };
            let withdraw = fn(x) { bal = bal - x; return bal; };
            return {"dep": deposit, "wd": withdraw};
        }
        let acc = make_account(100);
        let r1 = acc["dep"](50);
        let r2 = acc["wd"](35);
        let r3 = acc["dep"](5);
        [r1, r2, r3];
    ''')
    assert res == [150, 115, 120]

def check_08_arrays_push_negative_index_and_nested_mutation():
    vm = VirtualMachine()
    res = vm.run('''
        let mat = [[1, 2], [3, 4]];
        push(mat, [5, 6]);
        mat[1][0] = 99;
        [len(mat), mat[1][0], mat[-1][1]];
    ''')
    assert res == [3, 99, 6]

def check_09_maps_keys_and_mutation():
    vm = VirtualMachine()
    res = vm.run('''
        let m = {"alpha": 1, "beta": [10, 20]};
        m["gamma"] = 3;
        m["beta"][1] = 25;
        let ks = keys(m);
        [len(m), ks, m["beta"][1], m["gamma"]];
    ''')
    assert res == [3, ["alpha", "beta", "gamma"], 25, 3]

def check_10_gc_sweeps_unreachable_temporaries():
    vm = VirtualMachine(gc_threshold=1000)
    base = vm.heap_stats()["live_objects"]
    vm.run('''
        let i = 0;
        while (i < 20) {
            let tmp = [i, i + 1, {"k": i}];
            i = i + 1;
        }
    ''')
    freed = vm.collect_garbage()
    after = vm.heap_stats()
    assert freed >= 40
    assert after["live_objects"] == base
    assert after["total_freed"] >= 40
    assert after["gc_runs"] >= 1

def check_11_gc_collects_multi_node_reference_cycles():
    vm = VirtualMachine(gc_threshold=1000)
    base = vm.heap_stats()["live_objects"]
    vm.run('''
        {
            let a = [];
            let b = {"next": a};
            let c = [b];
            push(a, c);
        }
    ''')
    freed = vm.collect_garbage()
    assert freed >= 3
    assert vm.heap_stats()["live_objects"] == base

def check_12_gc_stress_during_active_call_stack_and_closures():
    vm = VirtualMachine(gc_threshold=4, max_heap_objects=500)
    res = vm.run('''
        fn build_sum(n) {
            let keep = [10, 20, 30];
            let i = 0;
            while (i < n) {
                let garbage_cycle = [];
                push(garbage_cycle, garbage_cycle);
                keep[0] = keep[0] + 1;
                i = i + 1;
            }
            return keep[0] + keep[1] + keep[2];
        }
        build_sum(25);
    ''')
    stats = vm.heap_stats()
    assert res == 85
    assert stats["gc_runs"] >= 5
    assert stats["total_freed"] >= 20

def check_13_closure_captured_heap_retained_then_swept():
    vm = VirtualMachine(gc_threshold=1000)
    base = vm.heap_stats()["live_objects"]
    vm.run('''
        let holder = nil;
        {
            let secret = [7, 8, 9];
            holder = fn() { return secret[1]; };
        }
    ''')
    vm.collect_garbage()
    assert vm.run("holder()") == 8
    assert vm.heap_stats()["live_objects"] > base
    vm.run("holder = nil;")
    freed = vm.collect_garbage()
    assert freed >= 2
    assert vm.heap_stats()["live_objects"] == base

def check_14_max_heap_objects_limit_raises_memory_error():
    vm = VirtualMachine(gc_threshold=4, max_heap_objects=8)
    # Unreachable allocations stay under limit thanks to automatic GC
    assert vm.run("let i = 0; while (i < 20) { let t = [i]; i = i + 1; } i;") == 20
    # Retaining >8 live arrays in a global root must raise MemoryError
    raised = False
    try:
        vm.run("let leak = []; let j = 0; while (j < 20) { push(leak, [j]); j = j + 1; }")
    except MemoryError:
        raised = True
    assert raised is True

def check_15_runtime_errors_name_index_key():
    vm = VirtualMachine()
    for snippet, exc_cls in (
        ("unknown_var + 1;", NameError),
        ("let a = [1, 2]; a[5];", IndexError),
        ('let m = {"x": 1}; m["missing"];', KeyError),
    ):
        caught = False
        try:
            vm.run(snippet)
        except exc_cls:
            caught = True
        assert caught, f"Expected {exc_cls.__name__} for {snippet}"
""",
    },
    "rigid2d_physics": {
        "title": "2D Spatial-Hash + SAT/Circle Narrowphase + Sequential Impulse Physics Engine",
        "prompt": """Implement a deterministic, self-contained Python 3.12 2D translational rigid-body physics engine (zero angular rotation / locked orientation) supporting `"circle"`, `"aabb"`, and convex `"polygon"` shapes.

Required Public Classes & Functions:
1. `Vec2(x: float = 0.0, y: float = 0.0)`:
   - Attributes `.x: float`, `.y: float`.
   - Supports `v1 + v2`, `v1 - v2`, `v * scalar`, `scalar * v`, `-v`, `.dot(other) -> float`, `.length() -> float`, `.normalized() -> Vec2` (returns `Vec2(0.0, 0.0)` when length < 1e-12).
2. `Body(...)`:
   ```python
   Body(
       id: int,
       shape: str,  # "circle", "aabb", or "polygon"
       position: tuple[float, float] | Vec2,
       velocity: tuple[float, float] | Vec2 = (0.0, 0.0),
       mass: float = 1.0,
       restitution: float = 0.5,
       friction: float = 0.2,
       is_static: bool = False,
       radius: float = 0.0,  # used when shape == "circle"
       half_extents: tuple[float, float] = (0.5, 0.5),  # (hx, hy) when shape == "aabb"
       vertices: list[tuple[float, float]] | None = None,  # local CCW convex vertices when shape == "polygon"
   )
   ```
   - Coerces `position` and `velocity` into `Vec2` attributes (`body.position.x`, `body.velocity.y`, etc.).
   - `body.inv_mass: float` is `0.0` if `is_static or mass <= 0.0` else `1.0 / float(mass)`. Static bodies ALWAYS keep `inv_mass == 0.0` and never move under gravity or impulses.
   - `body.world_aabb() -> tuple[float, float, float, float]` returning `(min_x, min_y, max_x, max_y)`.
   - `body.world_vertices() -> list[Vec2]` for `"aabb"` (4 CCW corners) and `"polygon"` (`position + local_v`).
3. `SpatialHashGrid(cell_size: float = 2.0)`:
   - `clear() -> None`
   - `insert(body_id: int, aabb: tuple[float, float, float, float]) -> None`
   - `query_pairs() -> set[tuple[int, int]]`: returns deduplicated canonical `(min_id, max_id)` candidate pairs sharing at least one spatial hash cell (`min_id != max_id`).
4. `ContactManifold`:
   - Attributes: `body_a: int`, `body_b: int`, `normal: Vec2` (unit vector pointing from `body_a` toward `body_b`!), `penetration: float` (`> 0.0` strictly when overlapping), `contact_point: Vec2`.
5. `detect_collision(body_a: Body, body_b: Body) -> ContactManifold | None`:
   - Returns `None` if separated or merely touching (`penetration <= 0.0`), and also `None` when BOTH bodies are static? Wait: `detect_collision(a, b)` itself is pure geometry and MUST compute the `ContactManifold` whenever shapes overlap (`penetration > 0.0`) regardless of `is_static`; the solver skips impulse application when `a.inv_mass + b.inv_mass == 0.0`!
   - Must support all pair combinations of `"circle"`, `"aabb"`, and convex `"polygon"`:
     * Circle-Circle: exact center distance, unit `normal` from A to B (fallback `Vec2(1.0, 0.0)` if concentric), `penetration = (r_a + r_b) - dist`.
     * AABB-AABB: minimum overlap axis X or Y, unit `normal` pointing from A to B.
     * Convex Polygon-Polygon & AABB-Polygon: Separating Axis Theorem (SAT) across face normals of both shapes, selecting minimum overlap axis with `normal` oriented from A's centroid/position toward B's.
     * Circle-AABB & Circle-Polygon: closest point on AABB / polygon edges (handling both interior, edge face, and Voronoi vertex/corner contacts!) with unit `normal` from A toward B.
6. `PhysicsWorld(gravity: tuple[float, float] | Vec2 = (0.0, -9.81), cell_size: float = 4.0, solver_iterations: int = 10)`:
   - `add_body(body: Body) -> Body`
   - `get_body(body_id: int) -> Body`
   - `step(dt: float) -> list[ContactManifold]`:
     1) Integrate gravity into dynamic velocities (`v += gravity * dt` for `inv_mass > 0`).
     2) Integrate velocities into dynamic positions (`pos += v * dt`) OR detect/solve contacts cleanly with semi-implicit Euler + sequential impulse solver over `solver_iterations`:
        - Combined restitution `e = min(a.restitution, b.restitution)` (for low closing speed `-(v_rel . n) < 2 * |gravity| * dt` when gravity != 0, clamp `e = 0.0` or standard restitution threshold so resting stacks settle cleanly, while preserving full `e` when `gravity == (0, 0)` or fast impacts!).
        - Combined friction `mu = math.sqrt(max(0.0, a.friction) * max(0.0, b.friction))`.
        - Use accumulated normal impulse clamping (`j_n_acc = max(0.0, j_n_old + dj_n)`) and Coulomb tangent impulse clamping (`-mu * j_n_acc <= j_t_acc <= mu * j_n_acc`) across `solver_iterations` so multi-body chains (Newton's cradle) and stacks converge accurately!
        - Apply positional penetration correction (`percent = 0.8`, `slop = 0.005`) weighted by `inv_mass` so resting bodies never sink into static floors.
     3) Return the list of active `ContactManifold`s detected during this step.
   - `total_momentum() -> Vec2`: sum of `mass * velocity` over all dynamic (`inv_mass > 0`) bodies.
   - `total_kinetic_energy() -> float`: sum of `0.5 * mass * (vx^2 + vy^2)` over all dynamic (`inv_mass > 0`) bodies.""",
        "hidden_tests": """
import math

def check_01_spatial_hash_broadphase_scaling_and_dedup():
    grid = SpatialHashGrid(cell_size=2.0)
    for i in range(40):
        grid.insert(i, (i * 10.0, 0.0, i * 10.0 + 1.0, 1.0))
    assert grid.query_pairs() == set()
    grid.insert(100, (-0.5, -0.5, 10.5, 1.5))  # overlaps bodies 0 and 1 across multiple cells
    pairs = grid.query_pairs()
    assert pairs == {(0, 100), (1, 100)}

def check_02_narrowphase_circle_circle():
    a = Body(id=1, shape="circle", position=(0.0, 0.0), radius=1.0)
    b = Body(id=2, shape="circle", position=(1.5, 0.0), radius=1.0)
    m = detect_collision(a, b)
    assert m is not None
    assert abs(m.penetration - 0.5) < 1e-6
    assert abs(m.normal.x - 1.0) < 1e-6 and abs(m.normal.y) < 1e-6
    c = Body(id=3, shape="circle", position=(2.5, 0.0), radius=1.0)
    assert detect_collision(a, c) is None

def check_03_narrowphase_aabb_aabb():
    a = Body(id=1, shape="aabb", position=(0.0, 0.0), half_extents=(1.0, 2.0))
    b = Body(id=2, shape="aabb", position=(1.7, 0.2), half_extents=(1.0, 2.0))
    m = detect_collision(a, b)
    assert m is not None
    assert abs(m.penetration - 0.3) < 1e-6
    assert abs(m.normal.x - 1.0) < 1e-6 and abs(m.normal.y) < 1e-6

def check_04_narrowphase_circle_aabb_face_and_voronoi_corner():
    box = Body(id=1, shape="aabb", position=(0.0, 0.0), half_extents=(1.0, 1.0))
    # Corner contact near (1, 1): center at (1.6, 1.6), dist to (1,1) = sqrt(0.72) ~= 0.8485 < r=1.0
    circ = Body(id=2, shape="circle", position=(1.6, 1.6), radius=1.0)
    m = detect_collision(box, circ)
    assert m is not None
    expected_pen = 1.0 - math.hypot(0.6, 0.6)
    inv_sqrt2 = 1.0 / math.sqrt(2.0)
    assert abs(m.penetration - expected_pen) < 1e-5
    assert abs(m.normal.x - inv_sqrt2) < 1e-4 and abs(m.normal.y - inv_sqrt2) < 1e-4

def check_05_narrowphase_convex_polygon_sat():
    diamond_a = Body(
        id=1, shape="polygon", position=(0.0, 0.0),
        vertices=[(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)],
    )
    diamond_b = Body(
        id=2, shape="polygon", position=(1.2, 0.0),
        vertices=[(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)],
    )
    m = detect_collision(diamond_a, diamond_b)
    assert m is not None and m.penetration > 0.1
    assert m.normal.x > 0.5  # normal points generally from A (+0) toward B (+1.2)
    diamond_far = Body(
        id=3, shape="polygon", position=(2.5, 0.0),
        vertices=[(1.0, 0.0), (0.0, 1.0), (-1.0, 0.0), (0.0, -1.0)],
    )
    assert detect_collision(diamond_a, diamond_far) is None

def check_06_elastic_equal_mass_head_on_velocity_swap():
    w = PhysicsWorld(gravity=(0.0, 0.0), solver_iterations=12)
    b1 = w.add_body(Body(id=1, shape="circle", position=(-1.05, 0.0), velocity=(4.0, 0.0), mass=1.0, restitution=1.0, friction=0.0, radius=1.0))
    b2 = w.add_body(Body(id=2, shape="circle", position=(1.05, 0.0), velocity=(-2.0, 0.0), mass=1.0, restitution=1.0, friction=0.0, radius=1.0))
    for _ in range(15):
        w.step(0.01)
    assert abs(b1.velocity.x - (-2.0)) < 1e-3
    assert abs(b2.velocity.x - 4.0) < 1e-3

def check_07_elastic_unequal_mass_momentum_and_energy_conservation():
    w = PhysicsWorld(gravity=(0.0, 0.0), solver_iterations=12)
    b1 = w.add_body(Body(id=1, shape="circle", position=(-1.05, 0.0), velocity=(4.0, 0.0), mass=3.0, restitution=1.0, friction=0.0, radius=1.0))
    b2 = w.add_body(Body(id=2, shape="circle", position=(1.05, 0.0), velocity=(0.0, 0.0), mass=1.0, restitution=1.0, friction=0.0, radius=1.0))
    p0 = w.total_momentum()
    k0 = w.total_kinetic_energy()
    for _ in range(15):
        w.step(0.01)
    p1 = w.total_momentum()
    k1 = w.total_kinetic_energy()
    assert abs(p1.x - p0.x) < 1e-4 and abs(p1.y - p0.y) < 1e-4
    assert abs(k1 - k0) < 1e-3
    assert abs(b1.velocity.x - 2.0) < 1e-2 and abs(b2.velocity.x - 6.0) < 1e-2

def check_08_oblique_2d_elastic_collision_conservation():
    w = PhysicsWorld(gravity=(0.0, 0.0), solver_iterations=12)
    w.add_body(Body(id=1, shape="circle", position=(-1.2, 0.5), velocity=(5.0, 0.0), mass=2.0, restitution=1.0, friction=0.0, radius=1.0))
    w.add_body(Body(id=2, shape="circle", position=(1.2, -0.3), velocity=(-1.0, 1.0), mass=1.5, restitution=1.0, friction=0.0, radius=1.0))
    p0 = w.total_momentum()
    k0 = w.total_kinetic_energy()
    for _ in range(25):
        w.step(0.01)
    p1 = w.total_momentum()
    k1 = w.total_kinetic_energy()
    assert abs(p1.x - p0.x) < 1e-4 and abs(p1.y - p0.y) < 1e-4
    assert abs(k1 - k0) / k0 < 1e-2

def check_09_inelastic_collision_dissipates_energy_conserves_momentum():
    w = PhysicsWorld(gravity=(0.0, 0.0), solver_iterations=12)
    b1 = w.add_body(Body(id=1, shape="aabb", position=(-1.05, 0.0), velocity=(4.0, 0.0), mass=2.0, restitution=0.0, friction=0.0, half_extents=(1.0, 1.0)))
    b2 = w.add_body(Body(id=2, shape="aabb", position=(1.05, 0.0), velocity=(-2.0, 0.0), mass=2.0, restitution=0.0, friction=0.0, half_extents=(1.0, 1.0)))
    p0 = w.total_momentum()
    k0 = w.total_kinetic_energy()
    for _ in range(15):
        w.step(0.01)
    p1 = w.total_momentum()
    k1 = w.total_kinetic_energy()
    assert abs(p1.x - p0.x) < 1e-4
    assert k1 < 0.35 * k0
    assert abs(b1.velocity.x - 1.0) < 5e-2 and abs(b2.velocity.x - 1.0) < 5e-2

def check_10_static_floor_bounce_vs_inelastic_settle():
    w_bounce = PhysicsWorld(gravity=(0.0, -10.0), solver_iterations=12)
    w_bounce.add_body(Body(id=1, shape="aabb", position=(0.0, -1.0), is_static=True, restitution=0.8, friction=0.0, half_extents=(10.0, 1.0)))
    ball = w_bounce.add_body(Body(id=2, shape="circle", position=(0.0, 3.0), velocity=(0.0, 0.0), mass=1.0, restitution=0.8, friction=0.0, radius=0.5))
    saw_upward = False
    for _ in range(90):
        w_bounce.step(0.01)
        if ball.velocity.y > 1.5:
            saw_upward = True
    assert saw_upward is True

def check_11_coulomb_friction_decelerates_sliding_block():
    def _slide(mu: float) -> float:
        w = PhysicsWorld(gravity=(0.0, -10.0), solver_iterations=12)
        w.add_body(Body(id=1, shape="aabb", position=(0.0, -1.0), is_static=True, restitution=0.0, friction=mu, half_extents=(20.0, 1.0)))
        blk = w.add_body(Body(id=2, shape="aabb", position=(0.0, 0.5), velocity=(5.0, 0.0), mass=1.0, restitution=0.0, friction=mu, half_extents=(0.5, 0.5)))
        for _ in range(25):
            w.step(0.02)
        return blk.velocity.x

    vx_smooth = _slide(0.0)
    vx_rough = _slide(0.5)
    assert abs(vx_smooth - 5.0) < 1e-3
    assert 0.0 <= vx_rough < 3.5

def check_12_inclined_polygon_ramp_deflects_circle():
    w = PhysicsWorld(gravity=(0.0, -9.81), solver_iterations=12)
    w.add_body(Body(
        id=1, shape="polygon", position=(0.0, 0.0), is_static=True, restitution=0.5, friction=0.0,
        vertices=[(0.0, 0.0), (4.0, 0.0), (0.0, 4.0)],
    ))
    c = w.add_body(Body(id=2, shape="circle", position=(1.5, 3.3), velocity=(0.0, 0.0), mass=1.0, restitution=0.5, friction=0.0, radius=0.4))
    for _ in range(50):
        w.step(0.01)
    assert c.velocity.x > 0.3
    assert not math.isnan(c.position.x) and not math.isnan(c.position.y)

def check_13_newtons_cradle_three_ball_impulse_transfer():
    w = PhysicsWorld(gravity=(0.0, 0.0), solver_iterations=20)
    b1 = w.add_body(Body(id=1, shape="circle", position=(-2.05, 0.0), velocity=(5.0, 0.0), mass=1.0, restitution=1.0, friction=0.0, radius=1.0))
    b2 = w.add_body(Body(id=2, shape="circle", position=(0.0, 0.0), velocity=(0.0, 0.0), mass=1.0, restitution=1.0, friction=0.0, radius=1.0))
    b3 = w.add_body(Body(id=3, shape="circle", position=(2.001, 0.0), velocity=(0.0, 0.0), mass=1.0, restitution=1.0, friction=0.0, radius=1.0))
    for _ in range(20):
        w.step(0.005)
    assert b3.velocity.x > 4.2
    assert abs(b1.velocity.x) < 0.8 and abs(b2.velocity.x) < 0.8

def check_14_three_box_vertical_stack_stability():
    w = PhysicsWorld(gravity=(0.0, -9.81), solver_iterations=16)
    w.add_body(Body(id=0, shape="aabb", position=(0.0, -1.0), is_static=True, restitution=0.0, friction=0.6, half_extents=(10.0, 1.0)))
    boxes = [
        w.add_body(Body(id=i + 1, shape="aabb", position=(0.0, 0.5 + i * 1.01), mass=1.0, restitution=0.0, friction=0.6, half_extents=(0.5, 0.5)))
        for i in range(3)
    ]
    for _ in range(60):
        w.step(1.0 / 60.0)
    assert boxes[0].position.y > 0.42
    assert boxes[1].position.y > boxes[0].position.y + 0.85
    assert boxes[2].position.y > boxes[1].position.y + 0.85

def check_15_static_vs_static_never_moves():
    w = PhysicsWorld(gravity=(0.0, -9.81), solver_iterations=10)
    s1 = w.add_body(Body(id=1, shape="aabb", position=(0.0, 0.0), is_static=True, half_extents=(1.0, 1.0)))
    s2 = w.add_body(Body(id=2, shape="aabb", position=(0.5, 0.5), is_static=True, half_extents=(1.0, 1.0)))
    w.step(0.05)
    assert (s1.position.x, s1.position.y) == (0.0, 0.0)
    assert (s2.position.x, s2.position.y) == (0.5, 0.5)
    assert (s1.velocity.x, s1.velocity.y) == (0.0, 0.0)
""",
    },
}


def extract_main_self_tests(code: str) -> str:
    """Extract body of `if __name__ == '__main__':` block from a monolithic candidate for CodeT scoring."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return ""
    blocks: list[str] = []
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
                segs = [ast.get_source_segment(code, stmt) for stmt in node.body]
                body_src = "\n".join(s for s in segs if s)
                if body_src.strip():
                    blocks.append(body_src)
    return "\n".join(blocks).strip()


def count_nonempty_code_lines(code: str) -> int:
    return sum(1 for ln in (code or "").splitlines() if ln.strip())


async def run_monolith_8lanes(
    *,
    backend_chat: BackendChatFn,
    model: str,
    prompt: str,
    lanes: int = 8,
    max_tokens: int = 20480,
    reasoning_effort: str = "low",
) -> dict[str, Any]:
    """Method A: `lanes` parallel monolithic lanes + sandbox self-test & CodeT cross-consensus."""
    t0 = time.perf_counter()
    usage = _new_usage()
    temps = (0.2, 0.3, 0.4, 0.5, 0.5, 0.6, 0.65, 0.7)

    reqs = [
        {
            "model": model,
            "messages": [
                {"role": "system", "content": MONOLITH_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            "max_tokens": max_tokens,
            "temperature": temps[i % len(temps)],
            "reasoning_effort": reasoning_effort,
            "thinking_token_budget": 512,
        }
        for i in range(lanes)
    ]
    responses = await asyncio.gather(*(backend_chat(r) for r in reqs))

    candidates: list[dict[str, Any]] = []
    peer_suites: list[str] = []
    for idx, resp in enumerate(responses):
        _add_usage(usage, resp.get("usage") if isinstance(resp, Mapping) else None)
        raw_txt, fin = _extract_choice_content(resp)
        full_code = extract_code_block(raw_txt, "python")
        self_test = extract_main_self_tests(full_code)
        module_code = strip_main_guard(full_code)
        ast_ok = is_valid_python_syntax(module_code)
        if ast_ok and self_test and is_valid_python_syntax(self_test) and self_test not in peer_suites:
            peer_suites.append(self_test)
        candidates.append(
            {
                "lane_idx": idx,
                "code": module_code,
                "self_test": self_test,
                "ast_ok": ast_ok,
                "clean_stop": fin == "stop",
                "peer_passed": 0,
                "own_ok": False,
            }
        )

    valid_cands = [c for c in candidates if c["ast_ok"] and c["code"].strip()]
    if valid_cands:
        # Run CodeT candidate x peer-self-test matrix concurrently in `apex_sandbox`
        eval_jobs: list[tuple[int, int, Any]] = []
        for c_i, cand in enumerate(valid_cands):
            if peer_suites:
                for s_i, suite in enumerate(peer_suites):
                    eval_jobs.append(
                        (
                            c_i,
                            s_i,
                            asyncio.to_thread(
                                run_sandbox_test_harness,
                                cand["code"],
                                suite,
                                timeout=2.5,
                            ),
                        )
                    )
            else:
                eval_jobs.append(
                    (
                        c_i,
                        -1,
                        asyncio.to_thread(
                            run_sandbox_test_harness,
                            cand["code"],
                            "",
                            timeout=2.5,
                        ),
                    )
                )
        eval_outs = await asyncio.gather(*(job[2] for job in eval_jobs))
        for (c_i, s_i, _), (p_cnt, t_cnt, no_err, _, _, _) in zip(eval_jobs, eval_outs, strict=True):
            cand = valid_cands[c_i]
            if no_err and p_cnt >= t_cnt:
                cand["peer_passed"] += p_cnt
                if s_i >= 0 and peer_suites[s_i] == cand["self_test"]:
                    cand["own_ok"] = True
            elif s_i == -1 and no_err:
                cand["own_ok"] = True

        valid_cands.sort(
            key=lambda c: (
                int(c["peer_passed"]),
                int(c["own_ok"]),
                int(c["clean_stop"]),
                count_nonempty_code_lines(c["code"]),
            ),
            reverse=True,
        )
        best_code = valid_cands[0]["code"]
        selected_meta = {
            "selected_lane": valid_cands[0]["lane_idx"],
            "valid_lanes": len(valid_cands),
            "peer_suites_count": len(peer_suites),
            "best_peer_passed": valid_cands[0]["peer_passed"],
        }
    else:
        best_code = candidates[0]["code"] if candidates else ""
        selected_meta = {"selected_lane": 0, "valid_lanes": 0, "peer_suites_count": 0, "best_peer_passed": 0}

    return {
        "code": best_code,
        "usage": usage,
        "wall_sec": round(time.perf_counter() - t0, 3),
        "meta": selected_meta,
    }


def _make_dry_run_backend_chat() -> BackendChatFn:
    """Offline mock backend for fast `--dry-run` CLI smoke verification (`0` network calls)."""

    async def _mock(payload: dict[str, Any]) -> dict[str, Any]:
        msgs = payload.get("messages") or []
        sys_txt = str((msgs[0] or {}).get("content") or "") if msgs else ""
        usr_txt = str((msgs[-1] or {}).get("content") or "") if msgs else ""
        if "Principal Python Systems Architect" in sys_txt:
            content = (
                "```python\n"
                "from typing import Any\n\n"
                "# === BEGIN_COMPONENT:CORE_A ===\n"
                "def _helper_a(x: Any) -> Any:\n"
                "    raise NotImplementedError\n"
                "# === END_COMPONENT:CORE_A ===\n\n"
                "# === BEGIN_COMPONENT:CORE_B ===\n"
                "def _helper_b(x: Any) -> Any:\n"
                "    raise NotImplementedError\n"
                "# === END_COMPONENT:CORE_B ===\n\n"
                "# === BEGIN_COMPONENT:CORE_C ===\n"
                "class MiniSQLEngine:\n"
                "    pass\n"
                "class VirtualMachine:\n"
                "    pass\n"
                "class PhysicsWorld:\n"
                "    pass\n"
                "# === END_COMPONENT:CORE_C ===\n"
                "```\n\n"
                "```json\n"
                '{"decomposable": true, "components": ["CORE_A", "CORE_B", "CORE_C"], '
                '"unit_tests": {"CORE_A": "assert _helper_a(1) == 1", "CORE_B": "assert _helper_b(2) == 2", "CORE_C": "assert True"}, '
                '"integration_tests": "assert _helper_a(3) == 3"}\n'
                "```"
            )
        elif "[COMPONENT ASSIGNMENT: CORE_A]" in usr_txt:
            content = "```python\ndef _helper_a(x):\n    return x\n```"
        elif "[COMPONENT ASSIGNMENT: CORE_B]" in usr_txt:
            content = "```python\ndef _helper_b(x):\n    return x\n```"
        else:
            content = (
                "```python\n"
                "class MiniSQLEngine:\n    pass\n"
                "class VirtualMachine:\n    pass\n"
                "class PhysicsWorld:\n    pass\n"
                "```"
            )
        return {
            "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 300, "completion_tokens": 120, "total_tokens": 420},
        }

    return _mock


async def _evaluate_cell(
    *,
    task_id: str,
    task_spec: dict[str, str],
    method: str,
    backend_chat: BackendChatFn,
    model: str,
    lanes: int,
    reasoning_effort: str,
    out_dir: Path,
    backend_url: str | None = None,
) -> dict[str, Any]:
    prompt = task_spec["prompt"]
    hidden_tests = task_spec["hidden_tests"]
    cell_dir = out_dir / task_id / method
    cell_dir.mkdir(parents=True, exist_ok=True)

    if method == "monolith_8lanes":
        gen = await run_monolith_8lanes(
            backend_chat=backend_chat,
            model=model,
            prompt=prompt,
            lanes=lanes,
            max_tokens=20480,
            reasoning_effort=reasoning_effort,
        )
        code = gen["code"]
        usage = gen["usage"]
        wall_sec = gen["wall_sec"]
        meta = gen["meta"]
    elif method == "component_swarm_8lanes":
        swarm = ComponentSwarm(
            backend_chat=backend_chat,
            backend_url=backend_url,
            model=model,
            lanes=lanes,
            reasoning_effort=reasoning_effort,
        )
        res = await swarm.solve_detailed(prompt)
        code = res.code
        usage = res.usage
        wall_sec = res.wall_sec
        meta = {
            "decomposable": res.decomposable,
            "components": res.components,
            "selected_variants": res.selected_variants,
            "repaired_component": res.repaired_component,
            "integration_passed": res.integration_passed,
            "integration_total": res.integration_total,
            "combinations_tested": res.combinations_tested,
            "wave_stats": res.wave_stats,
        }
    else:
        raise ValueError(f"Unknown method: {method}")

    (cell_dir / "solution.py").write_text(code or "# empty\n", encoding="utf-8")

    passed, total, no_stderr, stderr_txt, failing_expr, eval_ms = await asyncio.to_thread(
        run_sandbox_test_harness,
        code,
        hidden_tests,
        timeout=8.0,
    )
    code_lines = count_nonempty_code_lines(code)
    return {
        "task_id": task_id,
        "title": task_spec["title"],
        "method": method,
        "hidden_tests_passed": passed,
        "hidden_tests_total": total,
        "hidden_pass_rate": round(passed / max(1, total), 4),
        "all_hidden_passed": bool(no_stderr and passed >= total and total > 0),
        "wall_sec": wall_sec,
        "prompt_tokens": int(usage.get("prompt_tokens", 0)),
        "completion_tokens": int(usage.get("completion_tokens", 0)),
        "total_tokens": int(usage.get("total_tokens", 0)),
        "code_lines": code_lines,
        "eval_ms": round(eval_ms, 2),
        "failing_expr": failing_expr,
        "stderr_head": (stderr_txt or "")[:500],
        "meta": meta,
    }


def _aggregate_by_method(rows: Sequence[dict[str, Any]], methods: Sequence[str]) -> dict[str, Any]:
    agg: dict[str, Any] = {}
    for m in methods:
        m_rows = [r for r in rows if r["method"] == m]
        if not m_rows:
            continue
        p_sum = sum(int(r["hidden_tests_passed"]) for r in m_rows)
        t_sum = sum(int(r["hidden_tests_total"]) for r in m_rows)
        n = len(m_rows)
        agg[m] = {
            "tasks": n,
            "tasks_100pct": sum(1 for r in m_rows if r["all_hidden_passed"]),
            "hidden_tests_passed": p_sum,
            "hidden_tests_total": t_sum,
            "hidden_pass_rate": round(p_sum / max(1, t_sum), 4),
            "mean_wall_sec": round(sum(float(r["wall_sec"]) for r in m_rows) / n, 3),
            "total_wall_sec": round(sum(float(r["wall_sec"]) for r in m_rows), 3),
            "prompt_tokens": sum(int(r["prompt_tokens"]) for r in m_rows),
            "completion_tokens": sum(int(r["completion_tokens"]) for r in m_rows),
            "total_tokens": sum(int(r["total_tokens"]) for r in m_rows),
            "mean_code_lines": round(sum(int(r["code_lines"]) for r in m_rows) / n, 1),
        }
    return agg


def format_markdown_summary(rows: Sequence[dict[str, Any]]) -> str:
    lines = [
        "| Task | Method | Hidden Passed | Wall (s) | Prompt Tok | Comp Tok | Total Tok | Code Lines |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        lines.append(
            f"| `{r['task_id']}` | `{r['method']}` | "
            f"{r['hidden_tests_passed']}/{r['hidden_tests_total']} | "
            f"{r['wall_sec']:.2f} | {r['prompt_tokens']} | {r['completion_tokens']} | "
            f"{r['total_tokens']} | {r['code_lines']} |"
        )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tasks",
        default="all",
        help="Comma-separated task IDs (`mini_sql_engine,bytecode_vm_gc,rigid2d_physics` or `all`).",
    )
    parser.add_argument(
        "--methods",
        default="monolith_8lanes,component_swarm_8lanes",
        help="Comma-separated methods (`monolith_8lanes,component_swarm_8lanes`).",
    )
    parser.add_argument("--lanes", type=int, default=8)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("APEX_BACKEND_URL", "http://127.0.0.1:18888"),
    )
    parser.add_argument(
        "--backend-model",
        default=os.environ.get("APEX_BACKEND_MODEL", "thinkingmachines/Inkling-2-Mini"),
    )
    parser.add_argument(
        "--out",
        default="output/apex_swarm/code_monolith_vs_slots",
        help="Directory where `summary.json` and per-cell `solution.py` are written.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run with deterministic local mock backend (zero network calls).",
    )
    return parser.parse_args(argv)


async def async_main(args: argparse.Namespace) -> dict[str, Any]:
    if str(args.tasks).strip().lower() == "all":
        selected_tasks = list(BENCHMARK_TASKS.keys())
    else:
        selected_tasks = [t.strip() for t in str(args.tasks).split(",") if t.strip()]
        unknown = [t for t in selected_tasks if t not in BENCHMARK_TASKS]
        if unknown:
            raise ValueError(f"Unknown --tasks {unknown}; valid: {list(BENCHMARK_TASKS)}")

    selected_methods = [m.strip() for m in str(args.methods).split(",") if m.strip()]
    bad_methods = [m for m in selected_methods if m not in VALID_METHODS]
    if bad_methods:
        raise ValueError(f"Unknown --methods {bad_methods}; valid: {list(VALID_METHODS)}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    t_suite0 = time.perf_counter()

    if args.dry_run:
        backend_chat = _make_dry_run_backend_chat()
        for task_id in selected_tasks:
            for method in selected_methods:
                row = await _evaluate_cell(
                    task_id=task_id,
                    task_spec=BENCHMARK_TASKS[task_id],
                    method=method,
                    backend_chat=backend_chat,
                    model=args.backend_model,
                    lanes=args.lanes,
                    reasoning_effort=args.reasoning_effort,
                    out_dir=out_dir,
                )
                results.append(row)
    else:
        import aiohttp

        timeout = aiohttp.ClientTimeout(total=1800)
        connector = aiohttp.TCPConnector(limit=64)
        async with aiohttp.ClientSession(timeout=timeout, connector=connector) as session:
            backend_chat = make_http_backend_chat(args.backend_url, session=session)
            for task_id in selected_tasks:
                for method in selected_methods:
                    print(
                        f"[bench_code_monolith_vs_slots] Running task={task_id} · method={method}...",
                        flush=True,
                    )
                    row = await _evaluate_cell(
                        task_id=task_id,
                        task_spec=BENCHMARK_TASKS[task_id],
                        method=method,
                        backend_chat=backend_chat,
                        model=args.backend_model,
                        lanes=args.lanes,
                        reasoning_effort=args.reasoning_effort,
                        out_dir=out_dir,
                        backend_url=args.backend_url,
                    )
                    results.append(row)
                    print(
                        f"  -> hidden={row['hidden_tests_passed']}/{row['hidden_tests_total']} "
                        f"| wall={row['wall_sec']:.2f}s | tok={row['total_tokens']} | lines={row['code_lines']}",
                        flush=True,
                    )

    print("\n" + format_markdown_summary(results) + "\n", flush=True)
    summary = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend_url": args.backend_url,
        "backend_model": args.backend_model,
        "lanes": args.lanes,
        "reasoning_effort": args.reasoning_effort,
        "dry_run": bool(args.dry_run),
        "tasks": selected_tasks,
        "methods": selected_methods,
        "suite_wall_sec": round(time.perf_counter() - t_suite0, 3),
        "aggregate": _aggregate_by_method(results, selected_methods),
        "results": results,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[bench_code_monolith_vs_slots] Wrote {summary_path}", flush=True)
    return summary


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    asyncio.run(async_main(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
