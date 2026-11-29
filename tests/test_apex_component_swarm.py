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
        if "[SPEC VERIFIER ASSIGNMENT:" in usr_txt:
            return _wrap_resp("```python\n# no extra spec checks in isolated unit test\n```")
        raise AssertionError(f"Unexpected prompt: {usr_txt[:120]}")

    swarm = acs.ComponentSwarm(backend_chat=mock_backend, lanes=6)
    res = asyncio.run(swarm.solve_detailed("Build leaderboard pipeline."))

    assert res.decomposable is True
    assert res.integration_perfect is True
    assert res.selected_variants["COMP_B"] == 1
    assert res.repaired_component is None
    assert res.combinations_tested == 1

    # Verify 100% identical Zero-Copy KV prefix across ALL 8 Wave 1 requests (6 component + 2 spec-verifier lanes)
    assert len(wave1_payloads) == 8
    sys_prompts = {p["messages"][0]["content"] for p in wave1_payloads}
    assert len(sys_prompts) == 1
    comp_payloads = [p for p in wave1_payloads if "[COMPONENT ASSIGNMENT:" in p["messages"][1]["content"]]
    spec_payloads = [p for p in wave1_payloads if "[SPEC VERIFIER ASSIGNMENT:" in p["messages"][1]["content"]]
    assert len(comp_payloads) == 6
    assert len(spec_payloads) == 2
    prefixes: set[str] = set()
    for p in comp_payloads:
        u_content = p["messages"][1]["content"]
        prefix_part, sep, suffix_part = u_content.partition("\n\n[COMPONENT ASSIGNMENT:")
        assert sep != ""
        suffix_full = "[COMPONENT ASSIGNMENT:" + suffix_part
        assert len(suffix_full.splitlines()) == 5
        prefixes.add(prefix_part)
    for p in spec_payloads:
        u_content = p["messages"][1]["content"]
        prefix_part, sep, _ = u_content.partition("\n\n[SPEC VERIFIER ASSIGNMENT:")
        assert sep != ""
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
        if "[SPEC VERIFIER ASSIGNMENT:" in usr_txt:
            return _wrap_resp("")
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
        if "[SPEC VERIFIER ASSIGNMENT:" in usr_txt:
            return _wrap_resp("")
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


def test_spec_check_ast_extraction_and_soundness_consensus_filter() -> None:
    """Verify individual AST parsing of `def check_spec_XX` across 2 lanes (dropping malformed/broken tests,
    deduplicating AST-equivalent checks, flagging candidate runtime crashes, and weighting CodeT consensus)."""
    lane0_raw = """<think>Checking literal edge cases.</think>
```python
import math
from skeleton_code import SampleRecord

def check_spec_01_basic_math():
    out = run_pipeline("k:10:2\\nk:20:2")
    assert out == ["k=15.00"]
    assert math.isclose(15.0, 15.0)

def check_spec_02_syntax_broken(:
    assert run_pipeline("bad") == []

def check_spec_03_test_own_name_defect():
    assert nonexistent_test_helper_xyz("k:1:1") == []

def check_spec_04_empty_noop():
    "Only docstring, should be ignored."
    pass
```"""

    lane1_raw = """```python
import math

def check_spec_01_duplicate_ast_diff_name():
    out = run_pipeline("k:10:2\\nk:20:2")
    assert out == ["k=15.00"]
    assert math.isclose(15.0, 15.0)

def check_spec_05_zero_weight_cancel():
    assert run_pipeline("k:10:2\\nk:20:-2") == ["k=0.00"]
```"""

    c0 = acs.extract_spec_check_functions(lane0_raw, lane_idx=0)
    assert [c.fn_name for c in c0] == ["check_spec_01_basic_math", "check_spec_03_test_own_name_defect"]
    assert all("skeleton_code" not in c.source for c in c0)
    assert "import math" in c0[0].source

    seen_reqs: list[dict[str, Any]] = []

    async def spec_mock(payload: dict[str, Any]) -> dict[str, Any]:
        seen_reqs.append(payload)
        usr = payload["messages"][1]["content"]
        return _wrap_resp(lane0_raw if "LANE_0" in usr else lane1_raw)

    spec_obj = acs.parse_architect_response(_architect_payload_text(SAMPLE_SKELETON, {}, "assert True"))
    swarm = acs.ComponentSwarm(backend_chat=spec_mock, lanes=8)
    usage = acs._new_usage()
    deduped = asyncio.run(swarm._generate_adversarial_spec_tests("Spec problem", spec_obj, usage))

    assert len(seen_reqs) == 2
    assert [r["temperature"] for r in seen_reqs] == [0.2, 0.5]
    assert all(r["max_tokens"] == 4096 and r["reasoning_effort"] == "low" for r in seen_reqs)
    assert [c.fn_name for c in deduped] == [
        "check_spec_01_basic_math",
        "check_spec_03_test_own_name_defect",
        "check_spec_05_zero_weight_cancel",
    ]

    base_a = "def parse_records(raw: str) -> list[SampleRecord]:\n    return [SampleRecord(k, int(v), int(w)) for k, v, w in (ln.split(':') for ln in raw.splitlines() if ln.strip())]"
    base_c = "def format_leaderboard(scores: dict[str, float]) -> list[str]:\n    return [f'{k}={v:.2f}' for k, v in sorted(scores.items())]"
    buggy_b = "def weighted_scores(records: list[SampleRecord]) -> dict[str, float]:\n    d = {}\n    n = {}\n    for r in records:\n        n[r.key] = n.get(r.key, 0) + r.value * r.weight\n        d[r.key] = d.get(r.key, 0) + r.weight\n    return {k: n[k] / d[k] for k in n}"
    clean_b = "def weighted_scores(records: list[SampleRecord]) -> dict[str, float]:\n    d = {}\n    n = {}\n    for r in records:\n        n[r.key] = n.get(r.key, 0) + r.value * r.weight\n        d[r.key] = d.get(r.key, 0) + r.weight\n    return {k: (n[k] / d[k] if d[k] else 0.0) for k in n}"

    asm_buggy, spans_buggy = acs.splice_components(SAMPLE_SKELETON, {"COMP_A": base_a, "COMP_B": buggy_b, "COMP_C": base_c})
    asm_clean, spans_clean = acs.splice_components(SAMPLE_SKELETON, {"COMP_A": base_a, "COMP_B": clean_b, "COMP_C": base_c})

    att_buggy = acs.IntegrationAttempt({"COMP_A": 0, "COMP_B": 0, "COMP_C": 0}, asm_buggy, spans_buggy, 1, 1, True, True)
    att_clean = acs.IntegrationAttempt({"COMP_A": 0, "COMP_B": 1, "COMP_C": 0}, asm_clean, spans_clean, 1, 1, True, True)

    pub_syms = ("SampleRecord", "parse_records", "weighted_scores", "format_leaderboard", "run_pipeline")
    outs_buggy = acs.run_spec_checks_in_sandbox(asm_buggy, deduped, skeleton_public_symbols=pub_syms)
    outs_clean = acs.run_spec_checks_in_sandbox(asm_clean, deduped, skeleton_public_symbols=pub_syms)

    sound_checks, consensus_ids = acs.filter_and_score_spec_checks(
        [att_buggy, att_clean],
        deduped,
        [outs_buggy, outs_clean],
    )
    assert [c.fn_name for c in sound_checks] == ["check_spec_01_basic_math", "check_spec_05_zero_weight_cancel"]
    assert len(consensus_ids) == 2
    assert att_buggy.spec_crashes == 1
    assert att_buggy.spec_passed == 1
    assert att_clean.spec_crashes == 0
    assert att_clean.spec_passed == 2
    assert att_clean.score_key() > att_buggy.score_key()


def test_adversarial_spec_check_catches_escaped_quotes_and_repairs_monotonically() -> None:
    """When Wave 0's soft `integration_tests` pass 2/2 (`100%`), an adversarial `check_spec_01_escaped_quotes`
    still catches `'O''Reilly'` failing on `COMP_LEXER`, triggers Wave 3 surgical repair on `COMP_LEXER`,
    and accepts ONLY a strictly monotonic improvement!"""
    sql_skeleton = """from __future__ import annotations
from dataclasses import dataclass

@dataclass(frozen=True)
class Token:
    kind: str
    value: str

# === BEGIN_COMPONENT:COMP_LEXER ===
def tokenize_sql_literal(src: str) -> list[Token]:
    "Tokenize SQL string literals ('...', supporting doubled single-quote escapes) and words."
    raise NotImplementedError
# === END_COMPONENT:COMP_LEXER ===

# === BEGIN_COMPONENT:COMP_PARSER ===
def extract_string_constants(tokens: list[Token]) -> list[str]:
    "Return decoded string values for all STRING tokens in order."
    raise NotImplementedError
# === END_COMPONENT:COMP_PARSER ===

# === BEGIN_COMPONENT:COMP_ENGINE ===
class MiniQueryEngine:
    "Public SQL literal extraction facade."
    def parse_literals(self, sql: str) -> list[str]:
        raise NotImplementedError
# === END_COMPONENT:COMP_ENGINE ===
"""
    unit_tests = {
        "COMP_LEXER": 'assert tokenize_sql_literal("\'Alice\'") == [Token("STRING", "Alice")]',
        "COMP_PARSER": "assert extract_string_constants([Token('STRING', 'Alice')]) == ['Alice']",
        "COMP_ENGINE": "assert True",
    }
    soft_integ_tests = (
        "eng = MiniQueryEngine()\n"
        'assert eng.parse_literals("SELECT \'Alice\'") == ["Alice"]\n'
        'assert eng.parse_literals("SELECT \'Bob\'") == ["Bob"]'
    )

    lexer_naive = """```python
def tokenize_sql_literal(src: str) -> list[Token]:
    out: list[Token] = []
    i = 0
    while i < len(src):
        if src[i] == "'":
            j = src.index("'", i + 1)
            out.append(Token("STRING", src[i + 1 : j]))
            i = j + 1
        else:
            i += 1
    return out
```"""

    lexer_fixed = """```python
def tokenize_sql_literal(src: str) -> list[Token]:
    out: list[Token] = []
    i = 0
    n = len(src)
    while i < n:
        if src[i] == "'":
            i += 1
            buf: list[str] = []
            while i < n:
                if src[i] == "'":
                    if i + 1 < n and src[i + 1] == "'":
                        buf.append("'")
                        i += 2
                        continue
                    i += 1
                    break
                buf.append(src[i])
                i += 1
            out.append(Token("STRING", "".join(buf)))
        else:
            i += 1
    return out
```"""

    parser_good = """```python
def extract_string_constants(tokens: list[Token]) -> list[str]:
    return [t.value for t in tokens if t.kind == "STRING"]
```"""

    engine_good = """```python
class MiniQueryEngine:
    def parse_literals(self, sql: str) -> list[str]:
        return extract_string_constants(tokenize_sql_literal(sql))
```"""

    spec_lane0 = """```python
def check_spec_01_escaped_quotes():
    eng = MiniQueryEngine()
    assert eng.parse_literals("SELECT 'O''Reilly', 'a''b''c'") == ["O'Reilly", "a'b'c"]

def check_spec_02_empty_literal():
    eng = MiniQueryEngine()
    assert eng.parse_literals("SELECT ''") == [""]
```"""

    repair_targets: list[str] = []

    async def mock_backend(payload: dict[str, Any]) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        usr_txt = payload["messages"][1]["content"]
        if "Principal Python Systems Architect" in sys_txt:
            return _wrap_resp(_architect_payload_text(sql_skeleton, unit_tests, soft_integ_tests))
        if "[COMPONENT ASSIGNMENT: COMP_LEXER]" in usr_txt:
            return _wrap_resp(lexer_naive)
        if "[COMPONENT ASSIGNMENT: COMP_PARSER]" in usr_txt:
            return _wrap_resp(parser_good)
        if "[COMPONENT ASSIGNMENT: COMP_ENGINE]" in usr_txt:
            return _wrap_resp(engine_good)
        if "[SPEC VERIFIER ASSIGNMENT:" in usr_txt:
            return _wrap_resp(spec_lane0 if "LANE_0" in usr_txt else "")
        if "surgical single-component fix" in sys_txt:
            assert "[FAILING COMPONENT: COMP_LEXER" in usr_txt
            assert "check_spec_01_escaped_quotes" in usr_txt
            repair_targets.append("COMP_LEXER")
            return _wrap_resp(lexer_fixed)
        raise AssertionError(f"Unexpected call: {usr_txt[:100]}")

    swarm = acs.ComponentSwarm(backend_chat=mock_backend, lanes=6)
    res = asyncio.run(
        swarm.solve_detailed(
            "Implement MiniQueryEngine supporting SQL string literals with doubled single-quote escapes ('O''Reilly')."
        )
    )

    assert repair_targets == ["COMP_LEXER"]
    assert res.repaired_component == "COMP_LEXER"
    assert res.integration_perfect is True
    assert res.wave_stats["spec_checks_sound"] == 2
    assert res.wave_stats["spec_checks_passed"] == 2

    # Also verify Wave 3 strictly REJECTS a non-monotonic repair that regresses existing checks
    async def regressing_mock_backend(payload: dict[str, Any]) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        if "surgical single-component fix" in sys_txt:
            return _wrap_resp(
                "```python\ndef tokenize_sql_literal(src: str) -> list[Token]:\n    return [Token('STRING', \"O'Reilly\")]\n```"
            )
        return await mock_backend(payload)

    swarm_reg = acs.ComponentSwarm(backend_chat=regressing_mock_backend, lanes=6)
    res_reg = asyncio.run(swarm_reg.solve_detailed("SQL literals with 'O''Reilly'."))
    assert res_reg.repaired_component is None
    p_cnt, t_cnt, no_err, _, _, _ = acs.run_sandbox_test_harness(res_reg.code, soft_integ_tests)
    assert no_err and p_cnt == t_cnt == 2


def test_five_component_decomposition_and_variant_allocation() -> None:
    """Verify `M=5` component decomposition (`3 <= M <= 5`) works end-to-end and allocates `K=2` to the
    `8 - 5 = 3` heaviest slots + `K=1` to the 2 lighter slots (`8` component + `2` spec lanes = `10` Wave 1 calls)."""
    skeleton_5 = """from __future__ import annotations

# === BEGIN_COMPONENT:COMP_LEXER ===
def lex_tokens(src: str) -> list[str]:
    raise NotImplementedError
# === END_COMPONENT:COMP_LEXER ===

# === BEGIN_COMPONENT:COMP_PARSER ===
def parse_ast(tokens: list[str]) -> list[tuple[str, int]]:
    raise NotImplementedError
# === END_COMPONENT:COMP_PARSER ===

# === BEGIN_COMPONENT:COMP_COMPILER ===
def compile_bytecode(nodes: list[tuple[str, int]]) -> list[tuple[str, int]]:
    raise NotImplementedError
# === END_COMPONENT:COMP_COMPILER ===

# === BEGIN_COMPONENT:COMP_GC_HEAP ===
class GCHeap:
    def alloc_sum(self, values: list[int]) -> int:
        raise NotImplementedError
# === END_COMPONENT:COMP_GC_HEAP ===

# === BEGIN_COMPONENT:COMP_VM ===
class StackVM:
    def execute(self, src: str) -> int:
        raise NotImplementedError
# === END_COMPONENT:COMP_VM ===
"""
    unit_tests = {
        "COMP_LEXER": "assert lex_tokens('add 3 add 4') == ['add', '3', 'add', '4']",
        "COMP_PARSER": "assert parse_ast(['add', '3']) == [('add', 3)]",
        "COMP_COMPILER": "assert compile_bytecode([('add', 3)]) == [('PUSH', 3)]",
        "COMP_GC_HEAP": "assert GCHeap().alloc_sum([3, 4]) == 7",
        "COMP_VM": "assert True",
    }
    integ_tests = "assert StackVM().execute('add 3 add 4 add 5') == 12"

    comp_counts = {k: 0 for k in unit_tests}
    spec_calls = 0

    async def mock_5(payload: dict[str, Any]) -> dict[str, Any]:
        nonlocal spec_calls
        sys_txt = payload["messages"][0]["content"]
        usr_txt = payload["messages"][1]["content"]
        if "Principal Python Systems Architect" in sys_txt:
            return _wrap_resp(_architect_payload_text(skeleton_5, unit_tests, integ_tests))
        if "[SPEC VERIFIER ASSIGNMENT:" in usr_txt:
            spec_calls += 1
            return _wrap_resp("```python\ndef check_spec_01_vm_zero():\n    assert StackVM().execute('') == 0\n```")
        for cid, body in (
            ("COMP_LEXER", "def lex_tokens(src: str) -> list[str]:\n    return src.split()"),
            ("COMP_PARSER", "def parse_ast(tokens: list[str]) -> list[tuple[str, int]]:\n    return [(tokens[i], int(tokens[i+1])) for i in range(0, len(tokens), 2)]"),
            ("COMP_COMPILER", "def compile_bytecode(nodes: list[tuple[str, int]]) -> list[tuple[str, int]]:\n    return [('PUSH', v) for _, v in nodes]"),
            ("COMP_GC_HEAP", "class GCHeap:\n    def alloc_sum(self, values: list[int]) -> int:\n        return sum(values)"),
            ("COMP_VM", "class StackVM:\n    def execute(self, src: str) -> int:\n        bc = compile_bytecode(parse_ast(lex_tokens(src)))\n        return GCHeap().alloc_sum([v for _, v in bc])"),
        ):
            if f"[COMPONENT ASSIGNMENT: {cid}]" in usr_txt:
                comp_counts[cid] += 1
                return _wrap_resp(f"```python\n{body}\n```")
        raise AssertionError("Unexpected request")

    swarm = acs.ComponentSwarm(backend_chat=mock_5, lanes=8)
    res = asyncio.run(swarm.solve_detailed("Build 5-stage Lexer + Parser + Compiler + GCHeap + StackVM."))
    assert res.decomposable is True
    assert len(res.components) == 5
    assert sum(comp_counts.values()) == 8
    assert sorted(comp_counts.values()) == [1, 1, 2, 2, 2]
    assert spec_calls == 2
    assert res.integration_perfect is True
    p_cnt, t_cnt, no_err, _, _, _ = acs.run_sandbox_test_harness(res.code, integ_tests)
    assert no_err and p_cnt == t_cnt == 1


def test_should_use_component_swarm_and_apex_swarm_delegation(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify `should_use_component_swarm` rejects Competitive Programming (`stdio`/LCB/`class Solution`)
    and tiny single-function tasks while activating on multi-class Python architecture specs, plus `Swarm.solve` hook."""
    import apex_swarm

    multi_class_spec = bench_mod.BENCHMARK_TASKS["rigid2d_physics"]["prompt"]

    monkeypatch.delenv("APEX_FORCE_COMPONENT_SWARM", raising=False)
    assert acs.should_use_component_swarm(multi_class_spec, "python") is False

    monkeypatch.setenv("APEX_FORCE_COMPONENT_SWARM", "1")
    assert acs.should_use_component_swarm(multi_class_spec, "python") is True
    assert acs.should_use_component_swarm(bench_mod.BENCHMARK_TASKS["mini_sql_engine"]["prompt"], "python") is True
    assert acs.should_use_component_swarm(bench_mod.BENCHMARK_TASKS["bytecode_vm_gc"]["prompt"], "python") is True

    assert acs.should_use_component_swarm(multi_class_spec, "json") is False
    assert acs.should_use_component_swarm(multi_class_spec, "js") is False
    assert acs.should_use_component_swarm(multi_class_spec, "patch") is False

    lcb_stdio_prompt = (
        "You are given a tree of N vertices and Q queries. Each query updates an edge weight or asks for "
        "the maximum path sum.\n\nInput Format:\nThe first line of input contains two integers N and Q.\n"
        "Read from Standard Input (`sys.stdin`) and print the answer modulo 10^9 + 7 to Standard Output.\n"
        "Sample Input:\n5 3\n1 2 10\nSample Output:\n10\n" + ("Detailed constraints. " * 30)
    )
    assert acs.should_use_component_swarm(lcb_stdio_prompt, "python") is False

    lcb_leetcode_prompt = (
        "Given an integer array `nums` and integer `k`, return the minimum cost to partition `nums` into `k` subarrays.\n"
        "```python\nclass Solution:\n    def minimumCost(self, nums: list[int], k: int) -> int:\n        pass\n```\n"
        + ("Explanation of subarray cost transitions and constraints 1 <= n <= 2000. " * 15)
    )
    assert acs.should_use_component_swarm(lcb_leetcode_prompt, "python") is False

    assert acs.should_use_component_swarm("Write `def fib(n: int) -> int:` returning the nth Fibonacci number.", "python") is False

    monkeypatch.setenv("APEX_COMPONENT_SWARM", "0")
    assert acs.should_use_component_swarm(multi_class_spec, "python") is False
    monkeypatch.setenv("APEX_COMPONENT_SWARM", "1")

    prob = apex_swarm.Problem("Return only self-contained Python 3 code.", multi_class_spec)

    class _DummyCompSwarmOK:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

        async def solve_detailed(self, _prompt: str) -> acs.ComponentSwarmResult:
            return acs.ComponentSwarmResult(
                code="class Vec2:\n    pass\n",
                decomposable=True,
                components=["C1", "C2", "C3"],
                selected_variants={"C1": 0, "C2": 0, "C3": 0},
                repaired_component=None,
                integration_passed=3,
                integration_total=3,
                integration_perfect=True,
                combinations_tested=1,
                usage={"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
                wall_sec=0.1,
                wave_stats={"spec_checks_passed": 2},
            )

    monkeypatch.setattr(acs, "ComponentSwarm", _DummyCompSwarmOK)
    swarm_inst = apex_swarm.Swarm(None, "http://127.0.0.1:18888", "mock-model", prob, 8)
    out_code = asyncio.run(swarm_inst.solve())
    assert out_code == "class Vec2:\n    pass\n"
    assert swarm_inst.trace and swarm_inst.trace[0]["stage"] == "component_swarm"
    assert swarm_inst.trace[0]["usage"]["total_tokens"] == 150

    class _DummyCompSwarmFallback:
        def __init__(self, **kwargs: Any) -> None:
            assert kwargs.get("skip_monolith_fallback") is True

        async def solve_detailed(self, _prompt: str) -> acs.ComponentSwarmResult:
            return acs.ComponentSwarmResult(
                code="",
                decomposable=False,
                components=[],
                selected_variants={},
                repaired_component=None,
                integration_passed=0,
                integration_total=0,
                integration_perfect=False,
                combinations_tested=0,
                usage={"prompt_tokens": 40, "completion_tokens": 10, "total_tokens": 50},
                wall_sec=0.05,
            )

    monkeypatch.setattr(acs, "ComponentSwarm", _DummyCompSwarmFallback)
    swarm_fb = apex_swarm.Swarm(None, "http://127.0.0.1:18888", "mock-model", prob, 8)

    async def _fake_draft() -> str:
        return "def fallback_ok():\n    return 42\n"

    monkeypatch.setattr(swarm_fb, "draft", _fake_draft)
    fb_code = asyncio.run(swarm_fb.solve())
    assert "def fallback_ok():" in fb_code


def test_two_iteration_multi_component_surgical_repair_and_granularity_bounds() -> None:
    """Verify Wave 0 enforces `3 <= M <= 5` slots and Wave 3 can repair TWO distinct components across 2 iterations."""
    # 1. Verify M=2 and M=6 skeletons raise ValueError in parse_architect_response
    two_slot_skel = (
        "# === BEGIN_COMPONENT:C1 ===\ndef f1(): raise NotImplementedError\n# === END_COMPONENT:C1 ===\n"
        "# === BEGIN_COMPONENT:C2 ===\ndef f2(): raise NotImplementedError\n# === END_COMPONENT:C2 ===\n"
    )
    with pytest.raises(ValueError, match="3 <= M <= 5"):
        acs.parse_architect_response(_architect_payload_text(two_slot_skel, {"C1": "", "C2": ""}, ""))

    six_slot_skel = "\n".join(
        f"# === BEGIN_COMPONENT:C{i} ===\ndef f{i}(): raise NotImplementedError\n# === END_COMPONENT:C{i} ==="
        for i in range(1, 7)
    )
    with pytest.raises(ValueError, match="3 <= M <= 5"):
        acs.parse_architect_response(_architect_payload_text(six_slot_skel, {f"C{i}": "" for i in range(1, 7)}, ""))

    # 2. Verify 2-iteration surgical repair fixing COMP_A (crash on blank comment) THEN COMP_B (0-weight crash)
    unit_tests = {"COMP_A": "assert True", "COMP_B": "assert True", "COMP_C": "assert True"}
    soft_integ = "assert run_pipeline('a:10:2') == ['a=10.00']"

    a_buggy = "```python\ndef parse_records(raw: str) -> list[SampleRecord]:\n    return [SampleRecord(k, int(v), int(w)) for k, v, w in (ln.split(':') for ln in raw.splitlines() if ln.strip())]\n```"
    a_fixed = "```python\ndef parse_records(raw: str) -> list[SampleRecord]:\n    return [SampleRecord(k, int(v), int(w)) for k, v, w in (ln.split(':') for ln in raw.splitlines() if ln.strip() and not ln.strip().startswith('#'))]\n```"
    b_buggy = "```python\ndef weighted_scores(records: list[SampleRecord]) -> dict[str, float]:\n    d = {}\n    n = {}\n    for r in records:\n        n[r.key] = n.get(r.key, 0) + r.value * r.weight\n        d[r.key] = d.get(r.key, 0) + r.weight\n    return {k: n[k] / d[k] for k in n}\n```"
    b_fixed = "```python\ndef weighted_scores(records: list[SampleRecord]) -> dict[str, float]:\n    d = {}\n    n = {}\n    for r in records:\n        n[r.key] = n.get(r.key, 0) + r.value * r.weight\n        d[r.key] = d.get(r.key, 0) + r.weight\n    return {k: (n[k] / d[k] if d[k] else 0.0) for k in n}\n```"
    c_good = "```python\ndef format_leaderboard(scores: dict[str, float]) -> list[str]:\n    return [f'{k}={v:.2f}' for k, v in sorted(scores.items())]\n```"

    spec_two_bugs = """```python
def check_spec_01_comment_lines():
    assert run_pipeline("# header\\na:10:2") == ["a=10.00"]

def check_spec_02_zero_weight():
    assert run_pipeline("a:10:0") == ["a=0.00"]
```"""

    async def mock_two_repairs(payload: dict[str, Any]) -> dict[str, Any]:
        sys_txt = payload["messages"][0]["content"]
        usr_txt = payload["messages"][1]["content"]
        if "Principal Python Systems Architect" in sys_txt:
            return _wrap_resp(_architect_payload_text(SAMPLE_SKELETON, unit_tests, soft_integ))
        if "[COMPONENT ASSIGNMENT: COMP_A]" in usr_txt:
            return _wrap_resp(a_buggy)
        if "[COMPONENT ASSIGNMENT: COMP_B]" in usr_txt:
            return _wrap_resp(b_buggy)
        if "[COMPONENT ASSIGNMENT: COMP_C]" in usr_txt:
            return _wrap_resp(c_good)
        if "[SPEC VERIFIER ASSIGNMENT:" in usr_txt:
            return _wrap_resp(spec_two_bugs if "LANE_0" in usr_txt else "")
        if "surgical single-component fix" in sys_txt:
            if "[FAILING COMPONENT: COMP_A" in usr_txt:
                return _wrap_resp(a_fixed)
            if "[FAILING COMPONENT: COMP_B" in usr_txt:
                return _wrap_resp(b_fixed)
        raise AssertionError(f"Unexpected call: {usr_txt[:100]}")

    swarm = acs.ComponentSwarm(backend_chat=mock_two_repairs, lanes=6)
    res = asyncio.run(swarm.solve_detailed("Support `#` comment lines and zero total weight."))
    assert res.repaired_component == "COMP_A,COMP_B"
    assert res.integration_perfect is True
    assert res.wave_stats["spec_crashes"] == 0
    assert res.wave_stats["spec_checks_passed"] == 2

