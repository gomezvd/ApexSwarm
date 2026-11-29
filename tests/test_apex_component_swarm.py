"""Unit and integration tests for `ApexSwarm/scripts/apex_component_swarm.py`.

Uses mocked `backend_chat` callables paired with REAL `apex_sandbox` execution
to verify Wave 0 skeleton AST validation, Wave 1 shared KV prefix construction,
Wave 2 isolated unit scoring + K^M combinatorial assembly, and Wave 3 surgical
single-component traceback repair.
"""

from __future__ import annotations

import ast
import asyncio
import json
from pathlib import Path
import sys
from typing import Any

import pytest

_APEX_ROOT = Path(__file__).resolve().parents[1]
_SCRIPTS_DIR = _APEX_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import apex_component_swarm as acs  # noqa: E402
import bench_code_monolith_vs_slots as bench_mod  # noqa: E402


SAMPLE_SKELETON = """from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class SampleRecord:
    key: str
    value: int
    weight: int

# === BEGIN_COMPONENT:COMP_A ===
def parse_records(raw: str) -> list[SampleRecord]:
    \"\"\"Parse `key:value:weight` lines (ignoring blank/comment lines).\"\"\"
    raise NotImplementedError
# === END_COMPONENT:COMP_A ===

# === BEGIN_COMPONENT:COMP_B ===
def weighted_scores(records: list[SampleRecord]) -> dict[str, float]:
    \"\"\"Aggregate weighted average per key; return 0.0 when total weight is 0.\"\"\"
    raise NotImplementedError
# === END_COMPONENT:COMP_B ===

# === BEGIN_COMPONENT:COMP_C ===
def format_leaderboard(scores: dict[str, float]) -> list[str]:
    \"\"\"Format `key=score` sorted by score DESC, then key ASC (2 decimal places).\"\"\"
    raise NotImplementedError
# === END_COMPONENT:COMP_C ===

def run_pipeline(raw: str) -> list[str]:
    return format_leaderboard(weighted_scores(parse_records(raw)))
"""


def _wrap_resp(content: str, *, prompt_toks: int = 200, comp_toks: int = 80) -> dict[str, Any]:
    return {
        "choices": [{"message": {"content": content}, "finish_reason": "stop"}],
        "usage": {
            "prompt_tokens": prompt_toks,
            "completion_tokens": comp_toks,
            "total_tokens": prompt_toks + comp_toks,
        },
    }


def _architect_payload_text(
    skeleton: str,
    unit_tests: dict[str, str],
    integration_tests: str,
) -> str:
    meta = {
        "decomposable": True,
        "components": list(unit_tests.keys()),
        "unit_tests": unit_tests,
        "integration_tests": integration_tests,
    }
    return f"```python\n{skeleton.strip()}\n```\n\n```json\n{json.dumps(meta)}\n```"


def test_skeleton_ast_validation_and_slot_splicing() -> None:
    slots = acs.parse_skeleton_slots(SAMPLE_SKELETON)
    assert [s.comp_id for s in slots] == ["COMP_A", "COMP_B", "COMP_C"]
    assert slots[0].required_symbols == ("parse_records",)
    assert slots[1].required_symbols == ("weighted_scores",)
    assert slots[2].required_symbols == ("format_leaderboard",)

    # Invalid syntax, unclosed markers, or mismatched markers must fail immediately
    with pytest.raises(ValueError, match="ast.parse"):
        acs.parse_skeleton_slots("def broken(:\n    pass\n")

    with pytest.raises(ValueError, match="Mismatched END_COMPONENT"):
        acs.parse_skeleton_slots(
            "# === BEGIN_COMPONENT:X ===\ndef f(): pass\n# === END_COMPONENT:Y ===\n"
        )

    # Duplicate shared dataclass redefinition inside a lane block gets stripped cleanly
    shared_classes = acs._extract_shared_class_names(SAMPLE_SKELETON, slots)
    assert "SampleRecord" in shared_classes
    dirty_cand = (
        "@dataclass(frozen=True)\n"
        "class SampleRecord:\n"
        "    key: str\n    value: int\n    weight: int\n\n"
        "def parse_records(raw: str) -> list[SampleRecord]:\n"
        "    return []\n"
    )
    sanitized = acs.sanitize_component_candidate(
        dirty_cand,
        shared_class_names=shared_classes,
        required_symbols=("parse_records",),
    )
    assert "class SampleRecord" not in sanitized
    assert "def parse_records" in sanitized

    assembled, spans = acs.splice_components(
        SAMPLE_SKELETON,
        {
            "COMP_A": "def parse_records(raw: str) -> list[SampleRecord]:\n    return []",
            "COMP_B": "def weighted_scores(records: list[SampleRecord]) -> dict[str, float]:\n    return {}",
            "COMP_C": "def format_leaderboard(scores: dict[str, float]) -> list[str]:\n    return []",
        },
        keep_markers=True,
    )
    ast.parse(assembled)
    assert set(spans.keys()) == {"COMP_A", "COMP_B", "COMP_C"}
    assert spans["COMP_A"][0] < spans["COMP_B"][0] < spans["COMP_C"][0]

    clean_final, _ = acs.splice_components(
        SAMPLE_SKELETON,
        {
            "COMP_A": "def parse_records(raw: str) -> list[SampleRecord]:\n    return []",
            "COMP_B": "def weighted_scores(records: list[SampleRecord]) -> dict[str, float]:\n    return {}",
            "COMP_C": "def format_leaderboard(scores: dict[str, float]) -> list[str]:\n    return []",
        },
        keep_markers=False,
    )
    assert "BEGIN_COMPONENT" not in clean_final
    ast.parse(clean_final)


def test_isolated_component_unit_verification_rejects_buggy_variant() -> None:
    """Variant B0 crashes with ZeroDivisionError on weight=0; isolated sandbox check selects B1."""
    unit_tests = {
        "COMP_A": (
            "recs = parse_records('alpha:10:2\\n# comment\\nbeta:4:0\\n')\n"
            "assert recs == [SampleRecord('alpha', 10, 2), SampleRecord('beta', 4, 0)]"
        ),
        "COMP_B": (
            "sc = weighted_scores([SampleRecord('a', 10, 2), SampleRecord('a', 20, 2), SampleRecord('z', 5, 0)])\n"
            "assert abs(sc['a'] - 15.0) < 1e-9\n"
            "assert sc['z'] == 0.0"
        ),
        "COMP_C": (
            "out = format_leaderboard({'b': 15.0, 'a': 15.0, 'c': 2.5})\n"
            "assert out == ['a=15.00', 'b=15.00', 'c=2.50']"
        ),
    }
    integ_tests = (
        "res = run_pipeline('b:10:2\\na:10:2\\nz:99:0\\n')\n"
        "assert res == ['a=10.00', 'b=10.00', 'z=0.00']"
    )

    comp_a_good = """```python
def parse_records(raw: str) -> list[SampleRecord]:
    out: list[SampleRecord] = []
    for ln in raw.splitlines():
        s = ln.strip()
        if not s or s.startswith("#"):
            continue
        k, v, w = s.split(":")
        out.append(SampleRecord(k.strip(), int(v), int(w)))
    return out
```"""

    # Buggy Variant 0: divides by total_w without guarding total_w == 0 -> ZeroDivisionError!
    comp_b_buggy_v0 = """```python
def weighted_scores(records: list[SampleRecord]) -> dict[str, float]:
    num: dict[str, int] = {}
    den: dict[str, int] = {}
    for r in records:
        num[r.key] = num.get(r.key, 0) + r.value * r.weight
        den[r.key] = den.get(r.key, 0) + r.weight
    return {k: num[k] / den[k] for k in num}
```"""

    # Clean Variant 1: handles zero total weight safely
    comp_b_clean_v1 = """```python
def weighted_scores(records: list[SampleRecord]) -> dict[str, float]:
    num: dict[str, int] = {}
    den: dict[str, int] = {}
    for r in records:
        num[r.key] = num.get(r.key, 0) + r.value * r.weight
        den[r.key] = den.get(r.key, 0) + r.weight
    return {k: (num[k] / den[k] if den[k] != 0 else 0.0) for k in num}
```"""

    comp_c_good = """```python
def format_leaderboard(scores: dict[str, float]) -> list[str]:
    ordered = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return [f"{k}={v:.2f}" for k, v in ordered]
```"""

    wave1_payloads: list[dict[str, Any]] = []
    b_counter = 0

    async def mock_backend(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal b_counter
        msgs = payload["messages"]
        sys_txt = msgs[0]["content"]
        usr_txt = msgs[1]["content"]
        if "Principal Python Systems Architect" in sys_txt:
            return _wrap_resp(_architect_payload_text(SAMPLE_SKELETON, unit_tests, integ_tests))
        wave1_payloads.append(payload)
        if "[COMPONENT ASSIGNMENT: COMP_A]" in usr_txt:
            return _wrap_resp(comp_a_good)
        if "[COMPONENT ASSIGNMENT: COMP_B]" in usr_txt:
            idx = b_counter
            b_counter += 1
            return _wrap_resp(comp_b_buggy_v0 if idx == 0 else comp_b_clean_v1)
        if "[COMPONENT ASSIGNMENT: COMP_C]" in usr_txt:
            return _wrap_resp(comp_c_good)
        raise AssertionError(f"Unexpected prompt: {usr_txt[:120]}")

    swarm = acs.ComponentSwarm(backend_chat=mock_backend, lanes=6)
    res = asyncio.run(swarm.solve_detailed("Build leaderboard pipeline."))

    assert res.decomposable is True
    assert res.integration_perfect is True
    assert res.selected_variants["COMP_B"] == 1
    assert res.repaired_component is None
    assert res.combinations_tested == 1

    # Verify 100% identical Zero-Copy KV prefix across all 6 Wave 1 requests, differing only in 5-line suffix
    assert len(wave1_payloads) == 6
    sys_prompts = {p["messages"][0]["content"] for p in wave1_payloads}
    assert len(sys_prompts) == 1
    prefixes: set[str] = set()
    for p in wave1_payloads:
        u_content = p["messages"][1]["content"]
        prefix_part, sep, suffix_part = u_content.partition("\n\n[COMPONENT ASSIGNMENT:")
        assert sep != ""
        suffix_full = "[COMPONENT ASSIGNMENT:" + suffix_part
        assert len(suffix_full.splitlines()) == 5
        prefixes.add(prefix_part)
    assert len(prefixes) == 1


def test_combinatorial_2_pow_3_assembly_rescues_cross_component_mismatch() -> None:
    """B0 passes its own weak unit test (tie-broken ahead of B1), yet fails integration with A0+C0;
    K^M = 2^3 = 8 search discovers the unique passing combination (A0, B1, C0) in 0 extra tokens!"""
    unit_tests = {
        # A0 passes, A1 fails
        "COMP_A": "assert parse_records('  Alpha : 10 : 2 ') == [SampleRecord('alpha', 10, 2)]",
        # Weak unit test for COMP_B: only checks positive single-record case, so BOTH B0 and B1 pass!
        "COMP_B": "assert weighted_scores([SampleRecord('alpha', 10, 2)]) == {'alpha': 10.0}",
        # C0 passes, C1 fails
        "COMP_C": "assert format_leaderboard({'alpha': 10.0}) == ['alpha=10.00']",
    }
    # Integration test exposes cross-component contract: A0 normalizes keys to lowercase AND preserves
    # multiple rows for the same key; B0 overwrites instead of accumulating across duplicate keys!
    integ_tests = (
        "ans = run_pipeline(' Alpha : 10 : 1 \\n ALPHA : 30 : 3 \\n Beta : 5 : 2 ')\n"
        "assert ans == ['alpha=25.00', 'beta=5.00']"
    )

    a_v0 = """```python
def parse_records(raw: str) -> list[SampleRecord]:
    out = []
    for ln in raw.splitlines():
        if ln.strip():
            k, v, w = [p.strip() for p in ln.split(":")]
            out.append(SampleRecord(k.lower(), int(v), int(w)))
    return out
```"""
    a_v1_bad = """```python
def parse_records(raw: str) -> list[SampleRecord]:
    return []
```"""

    # B0 passes weak unit test (1 record per key), but overwrites duplicate keys -> fails integration!
    b_v0_shallow = """```python
def weighted_scores(records: list[SampleRecord]) -> dict[str, float]:
    return {r.key: (float(r.value) if r.weight else 0.0) for r in records}
```"""
    # B1 properly accumulates multiple SampleRecord entries per key -> passes integration with A0 & C0!
    b_v1_proper = """```python
def weighted_scores(records: list[SampleRecord]) -> dict[str, float]:
    num: dict[str, int] = {}
    den: dict[str, int] = {}
    for r in records:
        num[r.key] = num.get(r.key, 0) + r.value * r.weight
        den[r.key] = den.get(r.key, 0) + r.weight
    return {k: (num[k] / den[k] if den[k] else 0.0) for k in num}
```"""

    c_v0 = """```python
def format_leaderboard(scores: dict[str, float]) -> list[str]:
    return [f"{k}={v:.2f}" for k, v in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
```"""
    c_v1_bad = """```python
def format_leaderboard(scores: dict[str, float]) -> list[str]:
    return [f"{k}:{int(v)}" for k, v in scores.items()]
```"""

    counts = {"A": 0, "B": 0, "C": 0}
    repair_called = False

    async def mock_backend(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal repair_called
        sys_txt = payload["messages"][0]["content"]
        usr_txt = payload["messages"][1]["content"]
        if "Principal Python Systems Architect" in sys_txt:
            return _wrap_resp(_architect_payload_text(SAMPLE_SKELETON, unit_tests, integ_tests))
        if "surgical single-component fix" in sys_txt:
            repair_called = True
            raise AssertionError("Wave 3 should NOT run when K^M finds (A0, B1, C0)!")
        if "[COMPONENT ASSIGNMENT: COMP_A]" in usr_txt:
            i = counts["A"]
            counts["A"] += 1
            return _wrap_resp(a_v0 if i == 0 else a_v1_bad)
        if "[COMPONENT ASSIGNMENT: COMP_B]" in usr_txt:
            i = counts["B"]
            counts["B"] += 1
            return _wrap_resp(b_v0_shallow if i == 0 else b_v1_proper)
        if "[COMPONENT ASSIGNMENT: COMP_C]" in usr_txt:
            i = counts["C"]
            counts["C"] += 1
            return _wrap_resp(c_v0 if i == 0 else c_v1_bad)
        raise AssertionError("Unexpected call")

    swarm = acs.ComponentSwarm(backend_chat=mock_backend, lanes=6)
    res = asyncio.run(swarm.solve_detailed("Build case-insensitive weighted leaderboard."))

    assert repair_called is False
    assert res.integration_perfect is True
    assert res.combinations_tested >= 2
    assert res.selected_variants == {"COMP_A": 0, "COMP_B": 1, "COMP_C": 0}

    # Verify the final assembled code actually runs end-to-end in apex_sandbox
    p_cnt, t_cnt, no_err, _, _, _ = acs.run_sandbox_test_harness(res.code, integ_tests)
    assert no_err and p_cnt == t_cnt == 1


def test_wave3_surgical_single_component_repair_from_traceback() -> None:
    """When all K^M combinations fail integration due to an unhandled negative weight in COMP_B,
    Wave 3 pinpoints COMP_B from the traceback line span and repairs ONLY COMP_B."""
    unit_tests = {
        "COMP_A": "assert parse_records('x:10:2') == [SampleRecord('x', 10, 2)]",
        "COMP_B": "assert weighted_scores([SampleRecord('x', 10, 2)]) == {'x': 10.0}",
        "COMP_C": "assert format_leaderboard({'x': 10.0}) == ['x=10.00']",
    }
    integ_tests = (
        "res = run_pipeline('x:10:2\\nx:20:-2')\n"
        "assert res == ['x=0.00']"
    )

    comp_a = """```python
def parse_records(raw: str) -> list[SampleRecord]:
    return [SampleRecord(k, int(v), int(w)) for k, v, w in (ln.split(":") for ln in raw.splitlines() if ln.strip())]
```"""
    # Both B0 and B1 raise ZeroDivisionError when positive & negative weights cancel out to 0!
    comp_b_v0 = """```python
def weighted_scores(records: list[SampleRecord]) -> dict[str, float]:
    if not records:
        return {}
    num: dict[str, int] = {}
    den: dict[str, int] = {}
    for r in records:
        num[r.key] = num.get(r.key, 0) + r.value * r.weight
        den[r.key] = den.get(r.key, 0) + r.weight
    return {k: num[k] / den[k] for k in num}
```"""
    comp_b_v1 = """```python
def weighted_scores(records: list[SampleRecord]) -> dict[str, float]:
    totals: dict[str, tuple[int, int]] = {}
    for r in records:
        n0, d0 = totals.get(r.key, (0, 0))
        totals[r.key] = (n0 + r.value * r.weight, d0 + r.weight)
    return {k: pair[0] / pair[1] for k, pair in totals.items()}
```"""
    comp_b_repaired = """```python
def weighted_scores(records: list[SampleRecord]) -> dict[str, float]:
    totals: dict[str, tuple[int, int]] = {}
    for r in records:
        n0, d0 = totals.get(r.key, (0, 0))
        totals[r.key] = (n0 + r.value * r.weight, d0 + r.weight)
    return {k: (pair[0] / pair[1] if pair[1] != 0 else 0.0) for k, pair in totals.items()}
```"""
    comp_c = """```python
def format_leaderboard(scores: dict[str, float]) -> list[str]:
    return [f"{k}={v:.2f}" for k, v in sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))]
```"""

    b_idx = 0
    repair_requests: list[dict[str, Any]] = []

    async def mock_backend(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal b_idx
        sys_txt = payload["messages"][0]["content"]
        usr_txt = payload["messages"][1]["content"]
        if "Principal Python Systems Architect" in sys_txt:
            return _wrap_resp(_architect_payload_text(SAMPLE_SKELETON, unit_tests, integ_tests))
        if "surgical single-component fix" in sys_txt:
            repair_requests.append(payload)
            assert "[FAILING COMPONENT: COMP_B" in usr_txt
            assert "ZeroDivisionError" in usr_txt
            return _wrap_resp(comp_b_repaired, prompt_toks=260, comp_toks=90)
        if "[COMPONENT ASSIGNMENT: COMP_A]" in usr_txt:
            return _wrap_resp(comp_a)
        if "[COMPONENT ASSIGNMENT: COMP_B]" in usr_txt:
            cur = b_idx
            b_idx += 1
            return _wrap_resp(comp_b_v0 if cur == 0 else comp_b_v1)
        if "[COMPONENT ASSIGNMENT: COMP_C]" in usr_txt:
            return _wrap_resp(comp_c)
        raise AssertionError("Unexpected request")

    swarm = acs.ComponentSwarm(backend_chat=mock_backend, lanes=6)
    res = asyncio.run(swarm.solve_detailed("Handle canceling weights without ZeroDivisionError."))

    assert len(repair_requests) == 1
    assert repair_requests[0]["max_tokens"] == 16384
    assert res.repaired_component == "COMP_B"
    assert res.integration_perfect is True

    p_cnt, t_cnt, no_err, _, _, _ = acs.run_sandbox_test_harness(res.code, integ_tests)
    assert no_err and p_cnt == t_cnt == 1


def test_non_decomposable_task_falls_back_cleanly() -> None:
    async def mock_backend(payload: dict[str, Any]) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        if "Principal Python Systems Architect" in sys_txt:
            return _wrap_resp('```json\n{"decomposable": false, "reason": "single trivial helper"}\n```')
        return _wrap_resp("```python\ndef add_two(x: int) -> int:\n    return x + 2\n```")

    swarm = acs.ComponentSwarm(backend_chat=mock_backend, lanes=4)
    res = asyncio.run(swarm.solve_detailed("Write `add_two(x)`.\n>>> add_two(5)\n7"))
    assert res.decomposable is False
    assert res.integration_perfect is True
    p_cnt, t_cnt, no_err, _, _, _ = acs.run_sandbox_test_harness(res.code, "assert add_two(5) == 7")
    assert no_err and p_cnt == t_cnt == 1


def test_benchmark_script_tasks_and_dry_run_summary(tmp_path: Path) -> None:
    expected_tasks = {"mini_sql_engine", "bytecode_vm_gc", "rigid2d_physics"}
    assert set(bench_mod.BENCHMARK_TASKS.keys()) == expected_tasks

    for task_id, spec in bench_mod.BENCHMARK_TASKS.items():
        tree = ast.parse(spec["hidden_tests"])
        checks = [
            n.name
            for n in tree.body
            if isinstance(n, ast.FunctionDef) and n.name.startswith("check_")
        ]
        assert len(checks) == 15, f"{task_id} expected 15 hidden checks, got {len(checks)}"

    args = bench_mod.parse_args(
        [
            "--tasks",
            "mini_sql_engine",
            "--methods",
            "monolith_8lanes,component_swarm_8lanes",
            "--lanes",
            "4",
            "--out",
            str(tmp_path),
            "--dry-run",
        ]
    )
    summary = asyncio.run(bench_mod.async_main(args))
    summary_file = tmp_path / "summary.json"
    assert summary_file.is_file()
    loaded = json.loads(summary_file.read_text(encoding="utf-8"))
    assert len(loaded["results"]) == 2
    for row in loaded["results"]:
        assert row["hidden_tests_total"] == 15
        assert "wall_sec" in row
        assert "prompt_tokens" in row
        assert "completion_tokens" in row
        assert "total_tokens" in row
        assert "code_lines" in row
    assert set(summary["aggregate"].keys()) == {"monolith_8lanes", "component_swarm_8lanes"}
