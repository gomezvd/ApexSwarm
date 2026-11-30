"""Unit tests for AST-backed Python salvage and PlanSearch hand-trace angle ported from ApexSwarm3 research."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent.parent / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from apex_utils import extract_code_block, salvage_python  # noqa: E402
from swarm_code_utils import ANGLES  # noqa: E402


def test_salvage_python_recovers_prose_wrapped_code() -> None:
    raw = (
        "Here is the optimal solution using a min-heap:\n\n"
        "import heapq\n\n"
        "def kth_smallest(nums, k):\n"
        "    return heapq.nsmallest(k, nums)[-1]\n\n"
        "Time complexity: O(n log k).\n"
    )
    out = extract_code_block(raw, "python")
    assert out.startswith("import heapq")
    assert "Time complexity" not in out
    ast.parse(out)


def test_salvage_python_recovers_unclosed_fence_with_trailing_truncation() -> None:
    raw = (
        "```python\n"
        "def spiral_order(matrix):\n"
        "    res = []\n"
        "    return res\n"
        "# truncated mid-comment or incomplete line:\n"
        "def broken(x"
    )
    out = extract_code_block(raw, "python")
    assert "def spiral_order" in out
    assert "def broken" not in out
    ast.parse(out)


def test_extract_code_block_preserves_fenced_python_and_js() -> None:
    py = "```python\ndef add(a, b):\n    return a + b\n```"
    assert extract_code_block(py, "python") == "def add(a, b):\n    return a + b"

    js = "```javascript\nfunction add(a, b) { return a + b; }\n```"
    assert extract_code_block(js, "javascript") == "function add(a, b) { return a + b; }"


def test_salvage_python_handles_thinking_tags_and_empty() -> None:
    assert salvage_python("") == ""
    assert salvage_python("<think>pondering...</think>No code here at all.") == ""
    raw = "<think>drafting</think>Sure!\n\ndef ok():\n    return 42\nHope that helps!"
    out = salvage_python(raw)
    assert out == "def ok():\n    return 42"


def test_hand_trace_angle_present() -> None:
    assert any("hand-trace" in a.lower() for a in ANGLES)
