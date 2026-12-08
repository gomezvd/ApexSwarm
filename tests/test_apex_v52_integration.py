"""End-to-end integration tests for Block 1 & Block 2 inside Swarm.structured() and Swarm.code()."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import apex_swarm
from scripts.swarm_code_utils import Problem


def test_structured_format_gate_rejects_out_of_range_and_repairs():
    prob = Problem(
        kind_override="json",
        prompt="Find the remainder when 1005 is divided by 1000. Return JSON {\"answer\": int}.",
        contract="Return JSON.",
    )
    sw = apex_swarm.Swarm(
        session=None,
        endpoint="http://127.0.0.1:0",
        model="mock-model",
        problem=prob,
        lanes=4,
    )
    seen_ops: list[tuple[str, str]] = []

    async def fake_ask(stage, operation, limit, budget=96, direct=False, effort=None, k_schedule=None, **_kwargs):
        seen_ops.append((stage, operation))
        if stage == "program":
            # Deliberately returns out-of-range 1005 (outside [0, 999])
            return '```python\nimport json\nprint(json.dumps({"answer": 1005}))\n```'
        if stage == "tir_repair":
            assert "outside the required range [0, 999]" in operation
            return '```python\nimport json\nprint(json.dumps({"answer": 5}))\n```'
        if stage == "direct_candidate":
            return '{"answer": 5}'
        return '{"answer": 5}'

    sw.ask = fake_ask  # type: ignore[method-assign]
    ans = asyncio.run(sw.structured(["exact modular arithmetic"]))
    assert json.loads(ans) == {"answer": 5}
    assert any(st == "program" and "Available Python packages:" in op for st, op in seen_ops)
    assert any(st == "tir_repair" for st, _ in seen_ops)
    assert any(r.get("stage") == "format_gate_reject" for r in sw.trace)


def test_code_inline_wave1_tir_rescues_failing_stdin_sample():
    prompt = (
        "Read integers from stdin and print their sum.\n\n"
        "Sample Input 1:\n1 2 3\n\nSample Output 1:\n6\n\n"
        "Sample Input 2:\n10 20\n\nSample Output 2:\n30\n"
    )
    prob = Problem(kind_override="python", prompt=prompt, contract="Write Python 3.")
    sw = apex_swarm.Swarm(
        session=None,
        endpoint="http://127.0.0.1:0",
        model="mock-model",
        problem=prob,
        lanes=8,
        enable_inline_code_tir=True,
        enable_brute_fuzz=False,
    )
    tir_calls = 0

    async def fake_ask(stage, operation, limit, budget=96, direct=False, effort=None, k_schedule=None, **_kwargs):
        nonlocal tir_calls
        if stage == "fast_solver":
            # Initial draft has an off-by-one bug (+1)
            return "```python\nimport sys\nprint(sum(map(int, sys.stdin.read().split())) + 1)\n```"
        if stage == "inline_code_tir":
            tir_calls += 1
            assert "EXECUTION FEEDBACK" in operation
            # Return distinct valid code per call so candidates list deduplicates cleanly
            return f"```python\nimport sys\n# fix {tir_calls}\nprint(sum(map(int, sys.stdin.read().split())))\n```"
        return "```python\nimport sys\nprint(sum(map(int, sys.stdin.read().split())))\n```"

    sw.ask = fake_ask  # type: ignore[method-assign]
    out_code = asyncio.run(sw.code(["direct sum"]))
    assert "sum(map(int" in out_code
    assert "+ 1" not in out_code
    assert tir_calls >= 2
    assert any(r.get("stage") == "inline_code_tir_eval" and r.get("passed") is True for r in sw.trace)


def test_code_stage35_sound_brute_fuzzer_catches_hidden_bug_and_repairs():
    prompt = (
        "Read integers (possibly negative) from stdin and print their sum.\n\n"
        "Sample Input 1:\n1 2 3\n\nSample Output 1:\n6\n\n"
        "Sample Input 2:\n10 20\n\nSample Output 2:\n30\n"
    )
    prob = Problem(kind_override="python", prompt=prompt, contract="Write Python 3.")
    # lanes=4 skips Stage-A 8-lane fast-hit cascade and goes directly into Stage B + Stage 3.5 brute fuzzer
    sw = apex_swarm.Swarm(
        session=None,
        endpoint="http://127.0.0.1:0",
        model="mock-model",
        problem=prob,
        lanes=4,
        enable_inline_code_tir=False,
        enable_brute_fuzz=True,
    )
    sol_idx = 0

    async def fake_ask(stage, operation, limit, budget=96, direct=False, effort=None, k_schedule=None, **_kwargs):
        nonlocal sol_idx
        if stage == "solver":
            sol_idx += 1
            # Passes both positive public samples, but fails on negative numbers!
            return (
                f"```python\nimport sys\n# buggy cand {sol_idx}\n"
                "nums = list(map(int, sys.stdin.read().split()))\n"
                "print(sum(x for x in nums if x > 0))\n```"
            )
        if stage == "blind_test":
            return "```python\nassert True\n```"
        if stage == "brute_fuzzer":
            return (
                "```python\n"
                "def solve_brute(inp: str) -> str:\n"
                "    return str(sum(map(int, inp.split())))\n"
                "def gen_tests():\n"
                "    return ['1 2', '0', '-5 5', '-10 -20 5']\n"
                "```"
            )
        if stage == "ce_repair":
            assert "PROVEN MINIMAL COUNTEREXAMPLE" in operation
            assert "-5 5" in operation
            return (
                "```python\nimport sys\n"
                "print(sum(map(int, sys.stdin.read().split())))\n```"
            )
        # Other stages (repair / repair_clean_room) also share the hidden negative-number bug
        return "```python\nimport sys\nnums = list(map(int, sys.stdin.read().split()))\nprint(sum(x for x in nums if x > 0))\n```"

    sw.ask = fake_ask  # type: ignore[method-assign]
    rescued = asyncio.run(sw.code(["sum integers"]))
    assert "if x > 0" not in rescued
    assert "sum(map(int" in rescued
    assert any(r.get("stage") == "brute_oracle" and r.get("sound") is True for r in sw.trace)
    assert any(
        r.get("stage") == "brute_fuzz_ce_repair" and r.get("new_passed", 0) > r.get("old_passed", 0)
        for r in sw.trace
    )
