"""Unit tests for scripts/bench_longctx_and_patches.py and [P0-A4/A5] routing/JEV guards."""
from __future__ import annotations

import json
import sys
from pathlib import Path

APEX_ROOT = Path(__file__).resolve().parents[1]
if str(APEX_ROOT) not in sys.path:
    sys.path.insert(0, str(APEX_ROOT))
if str(APEX_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(APEX_ROOT / "scripts"))

import bench_longctx_and_patches as blp
from inkling_lab import jev_router, routing


def test_heldout_benchmark_self_test_passes():
    assert blp.run_self_test() == 0


def test_select_tasks_suites():
    assert len(blp.select_tasks("heldout", None)) == 6
    assert len(blp.select_tasks("pillar_f", None)) == 4
    assert len(blp.select_tasks("all", None)) == 10
    assert len(blp.select_tasks("patches", None)) == 4
    assert len(blp.select_tasks("longctx", None)) == 4


def test_routing_detects_unified_diff_as_patch_without_false_positives():
    diff_body = {
        "model": routing.MODEL_AUTO,
        "messages": [
            {"role": "system", "content": "Output ONLY a valid standard unified diff (--- a/foo.py, +++ b/foo.py, @@ ... @@)."},
            {"role": "user", "content": "Fix the bug in foo.py:\n```python\ndef f(x):\n    return x - 1\n```"},
        ],
    }
    dec = routing.classify_turn(diff_body)
    assert dec.problem_kind == "patch"
    assert dec.tier == "apex_deep"

    prose_body = {
        "model": routing.MODEL_AUTO,
        "messages": [{"role": "user", "content": "Explain what a git diff is in one sentence."}],
    }
    dec_prose = routing.classify_turn(prose_body)
    assert dec_prose.problem_kind != "patch"


def test_jev_shields_patch_and_long_context_from_fast_direct():
    patch_body = {
        "model": routing.MODEL_AUTO,
        "messages": [{"role": "user", "content": "Fix using SEARCH/REPLACE blocks:\n<<<<<<< SEARCH\nx=1\n=======\nx=2\n>>>>>>> REPLACE"}],
    }
    h_patch = routing.classify_turn(patch_body)
    assert h_patch.problem_kind == "patch"
    assert jev_router.should_skip_jev(patch_body, h_patch) is True

    jev_fast = jev_router.JevRouteResult(route="fast_direct", e_diff=0.1, p_verifiable=0.9, latency_ms=5.0, policy="balanced")
    ovr_patch = jev_router.apply_jev_override(
        h_patch,
        jev_fast,
        patch_body,
        is_hybrid=True,
        fast_backend_model="qwen35-4b",
        default_deep_lanes=8,
        default_tool_lanes=6,
        route_decision_cls=routing.RouteDecision,
    )
    assert ovr_patch.tier == "apex_deep"
    assert ovr_patch.route_mode != "fast_direct"

    long_prompt = "Audit this multi-file repo and return JSON:\n" + ("def f(x):\n    return x + 1\n" * 600)
    assert len(long_prompt) >= 12000
    long_body = {"model": routing.MODEL_AUTO, "messages": [{"role": "user", "content": long_prompt}]}
    h_long = routing.classify_turn(long_body)
    assert jev_router.should_skip_jev(long_body, h_long) is True
    ovr_long = jev_router.apply_jev_override(
        h_long,
        jev_fast,
        long_body,
        is_hybrid=True,
        fast_backend_model="qwen35-4b",
        default_deep_lanes=8,
        default_tool_lanes=6,
        route_decision_cls=routing.RouteDecision,
    )
    assert ovr_long.tier == "apex_deep"
    assert ovr_long.route_mode != "fast_direct"


def test_routing_bugfix_read_continuation_and_edit_validation():
    tools = [
        {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}}},
    ]
    file_src = "def calc(a: int, b: int) -> int:\n    # subtle calculation\n    res = a - b\n    return res\n\ndef helper(x: int) -> int:\n    return x * 2 + 1\n"
    msgs = [
        {"role": "user", "content": "pytest failed with AssertionError on calc(). Read calc.py and fix the failing test using edit_file."},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path": "calc.py"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": file_src},
    ]
    dec = routing.classify_turn({"model": routing.MODEL_AUTO, "tools": tools, "messages": msgs}, default_tool_lanes=6)
    assert dec.tier == "tool_swarm"
    assert dec.reason.startswith("bugfix_read_continuation:")

    # Valid edit against read content passes & gets bonus
    good_tc = [{"id": "e1", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "calc.py", "old_text": "res = a - b", "new_text": "res = a + b"})}}]
    ok, errs, bonus = routing.validate_tool_calls(good_tc, tools, messages=msgs)
    assert ok is True and not errs and bonus >= 0.6

    # Hallucinated old_text fails validation
    bad_anchor = [{"id": "e2", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "calc.py", "old_text": "NONEXISTENT_LINE", "new_text": "res = a + b"})}}]
    ok2, errs2, _ = routing.validate_tool_calls(bad_anchor, tools, messages=msgs)
    assert ok2 is False and any("old_text not found" in e for e in errs2)

    # Syntax-breaking edit fails validation
    bad_syn = [{"id": "e3", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "calc.py", "old_text": "res = a - b", "new_text": "res = a + (b"})}}]
    ok3, errs3, _ = routing.validate_tool_calls(bad_syn, tools, messages=msgs)
    assert ok3 is False and any("Python syntax error" in e for e in errs3)
