"""Unit tests for ApexSwarm v5.3 Frontier Upgrades (Cortheon salvage, adaptive consensus, Consilience, Surprisal, V4V, AST hygiene)."""

from __future__ import annotations

import asyncio
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch
import pytest


@pytest.fixture(autouse=True)
def _reset_swarm_module_caches():
    apex_swarm._CAPS_CACHE.clear()
    apex_swarm._CAPS_LOCKS.clear()
    apex_swarm._LOGPROBS_REJECTED.clear()
    apex_swarm._LOOP_GUARD_REJECTED.clear()
    apex_swarm._CORTHEON_FLAG_REJECTED.clear()
    yield
    apex_swarm._CAPS_CACHE.clear()
    apex_swarm._CAPS_LOCKS.clear()
    apex_swarm._LOGPROBS_REJECTED.clear()
    apex_swarm._LOOP_GUARD_REJECTED.clear()
    apex_swarm._CORTHEON_FLAG_REJECTED.clear()

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import apex_swarm
import apex_utils
import apex_verify_guards as g


class _FakeResponse:
    def __init__(self, status: int = 200, payload: dict | None = None, text: str = ""):
        self.status = status
        self._payload = payload or {}
        self._text = text
        self.headers = {"Content-Type": "application/json"}

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def json(self):
        return self._payload

    async def text(self):
        return self._text or json.dumps(self._payload)


class _FakeSession:
    def __init__(self, models_payload: dict | None = None, post_handler=None):
        self.models_payload = models_payload
        self.post_handler = post_handler
        self.get_calls: list[str] = []
        self.post_calls: list[tuple[str, dict]] = []

    def get(self, url: str, **kwargs):
        self.get_calls.append(url)
        if self.models_payload is None:
            return _FakeResponse(404, {}, "not found")
        return _FakeResponse(200, self.models_payload)

    def post(self, url: str, json: dict | None = None, **kwargs):
        req_copy = dict(json or {})
        self.post_calls.append((url, req_copy))
        if self.post_handler is not None:
            return self.post_handler(url, req_copy)
        return _FakeResponse(
            200,
            {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop"}]},
        )


def _lp_entry(chosen_lp: float, top_lps: list[float]) -> dict:
    return {
        "token": "x",
        "logprob": chosen_lp,
        "top_logprobs": [{"token": f"t{i}", "logprob": lp} for i, lp in enumerate(top_lps)],
    }


def test_probe_caps_loop_guard_cortheon_false_and_cached():
    models = {
        "data": [
            {
                "id": "Inkling-2-Mini-EXL3",
                "owned_by": "tensorfold",
                "context_length": 32768,
                "capabilities": {
                    "loop_guard": True,
                    "prompt_cache": True,
                    "thinking_budget": True,
                    "logprobs": True,
                },
                "reasoning": {"supported_efforts": ["minimal", "low", "medium"]},
            }
        ]
    }
    sess = _FakeSession(models_payload=models)
    swarm = apex_swarm.Swarm(
        sess,
        "http://127.0.0.1:8080",
        "Inkling-2-Mini-EXL3",
        apex_swarm.Problem("Python", "Write f(x)."),
        4,
    )
    out1 = asyncio.run(swarm.ask("solver", "Implement f(x)", 1024, 128))
    out2 = asyncio.run(swarm.ask("solver", "Implement f(x) v2", 1024, 128))
    assert out1 == "ok" and out2 == "ok"
    assert len(sess.get_calls) == 1  # /v1/models probed once and cached
    assert len(sess.post_calls) == 2
    sent = sess.post_calls[0][1]
    assert sent.get("loop_guard") is True
    assert sent.get("cortheon") is False
    assert sent.get("logprobs") is True and sent.get("top_logprobs") == 5


def test_warm_prefix_fires_once_and_respects_guards(monkeypatch):
    sess = _FakeSession(models_payload={"data": [{"id": "m", "capabilities": {"prompt_cache": True}}]})
    long_prompt = "Solve this problem carefully. " * 20
    swarm = apex_swarm.Swarm(sess, "http://127.0.0.1:8080", "m", apex_swarm.Problem("Python", long_prompt), 4)

    ok1 = asyncio.run(swarm.warm_prefix())
    ok2 = asyncio.run(swarm.warm_prefix())
    assert ok1 is True
    assert ok2 is False  # deduplicated
    assert len(sess.post_calls) == 1
    assert sess.post_calls[0][1]["max_tokens"] == 1

    # Guard 1: short prompt (< 256 chars) is a no-op
    sess_short = _FakeSession()
    swarm_short = apex_swarm.Swarm(sess_short, "http://127.0.0.1:8080", "m", apex_swarm.Problem("Python", "Hi"), 4)
    assert asyncio.run(swarm_short.warm_prefix()) is False
    assert len(sess_short.post_calls) == 0

    # Guard 2: APEX_WARM_PREFIX=0 disables warmup
    monkeypatch.setenv("APEX_WARM_PREFIX", "0")
    sess_off = _FakeSession()
    swarm_off = apex_swarm.Swarm(sess_off, "http://127.0.0.1:8080", "m", apex_swarm.Problem("Python", long_prompt), 4)
    assert asyncio.run(swarm_off.warm_prefix()) is False
    assert len(sess_off.post_calls) == 0


def test_http_400_fallback_strips_unsupported_logprobs_and_loop_guard():
    models = {
        "data": [{"id": "m", "owned_by": "tensorfold", "capabilities": {"loop_guard": True}}]
    }

    def handler(url, req):
        if "logprobs" in req:
            return _FakeResponse(400, {}, "unsupported parameter: logprobs")
        if "loop_guard" in req:
            return _FakeResponse(400, {}, "unknown field: loop_guard")
        return _FakeResponse(200, {"choices": [{"message": {"content": "rescued"}, "finish_reason": "stop"}]})

    sess = _FakeSession(models_payload=models, post_handler=handler)
    swarm = apex_swarm.Swarm(sess, "http://127.0.0.1:8080", "m", apex_swarm.Problem("Python", "Write f."), 4)
    out1 = asyncio.run(swarm.ask("solver", "Do it", 1024, 128))
    n_after_first = len(sess.post_calls)
    out2 = asyncio.run(swarm.ask("solver", "Do it again", 1024, 128))
    assert out1 == "rescued" and out2 == "rescued"
    # Second call should succeed in 1 POST because rejected fields are cached per endpoint
    assert len(sess.post_calls) == n_after_first + 1
    assert "logprobs" not in sess.post_calls[-1][1]
    assert "loop_guard" not in sess.post_calls[-1][1]


def test_scratchpad_commit_recovery_salvages_length_truncated_reasoning(monkeypatch):
    def handler(url, req):
        msgs_text = "\n".join(str(m.get("content") or "") for m in req.get("messages", []))
        if "Scratchpad excerpt:" in msgs_text:
            return _FakeResponse(
                200,
                {"choices": [{"message": {"content": "```python\ndef f(x): return x + 1\n```"}, "finish_reason": "stop"}]},
            )
        return _FakeResponse(
            200,
            {
                "choices": [
                    {
                        "message": {"content": "", "reasoning_content": "Step 1: Clearly f(x) = x + 1."},
                        "finish_reason": "length",
                    }
                ]
            },
        )

    sess = _FakeSession(post_handler=handler)
    swarm = apex_swarm.Swarm(sess, "http://127.0.0.1:8080", "Qwen3.8-27B", apex_swarm.Problem("Python", "Write f."), 4)
    out = asyncio.run(swarm.ask("solver", "Write f", 1024, 128))
    assert "def f(x): return x + 1" in out
    assert any(r.get("scratchpad_recovered") for r in swarm.trace)

    # Toggle OFF via APEX_FRONTIER_SALVAGE=0
    monkeypatch.setenv("APEX_FRONTIER_SALVAGE", "0")
    sess2 = _FakeSession(post_handler=handler)
    swarm2 = apex_swarm.Swarm(sess2, "http://127.0.0.1:8080", "Qwen3.8-27B", apex_swarm.Problem("Python", "Write f."), 4)
    out2 = asyncio.run(swarm2.ask("solver", "Write f", 1024, 128))
    assert out2 == ""


def test_stray_tool_call_rescue_modes_and_env_toggle(monkeypatch):
    inkling_leaked = (
        '<|message_model|><|content_thinking|>drafting<|end_message|>'
        '<|message_model|>python<|content_invoke_tool_json|>{"name": "python", "arguments": {"code": "def add(a, b):\\n    return a + b"}}<|end_message|>'
    )
    assert apex_utils.extract_code_block(inkling_leaked) == "def add(a, b):\n    return a + b"

    tag_leaked = '<tool_call>{"name": "run_python", "arguments": {"code": "print(123)"}}</tool_call>'
    assert apex_utils.extract_code_block(tag_leaked) == "print(123)"

    inline_json = 'Sure! {"name": "execute_code", "args": {"code": "def sq(n): return n * n"}}'
    assert apex_utils.extract_code_block(inline_json) == "def sq(n): return n * n"

    glued = "Here is the final implementation.def cube(n):\n    return n ** 3"
    assert apex_utils.extract_code_block(glued) == "def cube(n):\n    return n ** 3"

    # Toggle off cleanly
    monkeypatch.setenv("APEX_FRONTIER_SALVAGE", "0")
    assert apex_utils.rescue_stray_tool_calls(tag_leaked) == tag_leaked


def test_answers_equivalent_and_non_anchoring_error_hint():
    assert g.answers_equivalent('{"p": "7/12"}', '{"p": 0.5833333333333334}')
    assert g.answers_equivalent('{"ans": "Fraction(3, 4)"}', '{"ans": 0.75}')
    assert g.answers_equivalent('{"n": 42}', '{"n": "42"}')
    assert not g.answers_equivalent('{"n": 10000000000000000001}', '{"n": 10000000000000000002}')
    assert g.prefer_canonical_answer('{"p": 0.5833333333333334}', '{"p": "7/12"}') == '{"p": "7/12"}'

    hint = g.non_anchoring_error_hint(
        'Traceback (most recent call last):\n  File "/Users/alice/tmp.py", line 12\nValueError: computed 83519 != 99123'
    )
    assert "/Users/alice" not in hint
    assert "83519" not in hint and "99123" not in hint
    assert "ValueError" in hint
    assert "TIMEOUT" in g.non_anchoring_error_hint("TimeoutExpired after 6.0s")


def test_structured_fast_pair_and_rational_clustering_and_env_toggle(monkeypatch):
    # APEX_FAST_PAIR=1 closes in 2 calls when 2 distinct-AST scripts agree on mathematically equivalent answers
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("JSON", "Compute exact probability p."), 10)
    calls = 0

    async def ask(stage, *args, **kwargs):
        nonlocal calls
        if stage == "program":
            calls += 1
            if calls == 1:
                return 'import json\nval = 7 / 12\nprint(json.dumps({"p": val}))\n'
            return 'import json\nfrom fractions import Fraction\nprint(json.dumps({"p": "7/12"}))\n'
        raise AssertionError(f"Unexpected escalation stage={stage}")

    with patch.object(swarm, "ask", ask):
        ans = asyncio.run(swarm.structured(["plan"]))
    assert calls == 2
    assert json.loads(ans) == {"p": "7/12"}  # Preferred exact rational over float!
    assert any(r.get("stage") == "fast_pair_hit" for r in swarm.trace)

    # Toggle APEX_FAST_PAIR=0 restores 4-lane Stage A
    monkeypatch.setenv("APEX_FAST_PAIR", "0")
    swarm_off = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("JSON", "Compute exact count."), 10)
    calls_off = 0

    async def ask_off(stage, *args, **kwargs):
        nonlocal calls_off
        if stage == "program":
            calls_off += 1
            return f'import json\nx = {calls_off}\nprint(json.dumps({{"count": 42}}))\n'
        return '{"count": 42}'

    with patch.object(swarm_off, "ask", ask_off):
        ans_off = asyncio.run(swarm_off.structured(["plan"]))
    assert calls_off == 4
    assert json.loads(ans_off) == {"count": 42}


def test_structured_zero_grace_irreversible_lead_cancels_slow_straggler():
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("JSON", "Compute count."), 8)
    cancelled_slow = False
    call_n = 0

    async def ask(stage, *args, **kwargs):
        nonlocal call_n, cancelled_slow
        call_n += 1
        cur = call_n
        if cur <= 4:
            # Stage A disagrees so Stage B launches (4 deep slots: 1 direct + 3 programs)
            return f'import json\nprint(json.dumps({{"count": {cur}}}))\n'
        if cur == 8:
            try:
                await asyncio.sleep(8.0)
            except asyncio.CancelledError:
                cancelled_slow = True
                raise
        return f'import json\n_x = {cur}\nprint(json.dumps({{"count": 99}}))\n'

    t0 = asyncio.get_event_loop().time() if False else 0.0
    import time as _time
    t0 = _time.monotonic()
    with patch.object(swarm, "ask", ask):
        ans = asyncio.run(swarm.structured(["plan"]))
    dt = _time.monotonic() - t0
    assert json.loads(ans) == {"count": 99}
    assert cancelled_slow is True
    assert dt < 4.0  # Cancelled immediately with 0s grace instead of waiting 8s!


def test_structured_wave2_unanchored_ratio_and_non_anchoring_errors():
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("JSON", "Compute count."), 10)
    stage_b_ops: list[str] = []
    idx = 0

    async def ask(stage, *args, **kwargs):
        nonlocal idx
        idx += 1
        op = args[0] if args else ""
        if idx <= 4:
            if idx == 1:
                return 'raise ValueError("wrong guess 98765 vs 54321")'
            return f'import json\n_a = {idx}\nprint(json.dumps({{"count": {idx * 10}}}))\n'
        stage_b_ops.append(op)
        return f'import json\n_b = {idx}\nprint(json.dumps({{"count": 77}}))\n'

    with patch.object(swarm, "ask", ask):
        ans = asyncio.run(swarm.structured(["plan"]))
    assert json.loads(ans) == {"count": 77}
    assert swarm.blackboards
    bb_rec = swarm.blackboards[-1]
    assert bb_rec["clean_room"] >= 4  # >= 2/3 of 6 deep lanes strictly unanchored
    assert "98765" not in bb_rec["text"] and "54321" not in bb_rec["text"]


def test_code_budgeted_wave1_tir_cap_and_skip_when_2_perfect():
    prompt = (
        "Read an integer N from stdin and print N * 2.\n\n"
        "Sample Input 1:\n3\nSample Output 1:\n6\n\n"
        "Sample Input 2:\n5\nSample Output 2:\n10\n"
    )
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("Python", prompt), 8)
    tir_calls = 0
    sol_idx = 0

    async def ask(stage, *args, **kwargs):
        nonlocal tir_calls, sol_idx
        if stage == "fast_solver":
            sol_idx += 1
            # All 4 initial slots fail so TIR triggers, but Wave-1 budget must cap TIR at 2 total!
            return f"import sys\n# s{sol_idx}\nprint(int(sys.stdin.read().strip()) + {sol_idx})\n"
        if stage == "inline_code_tir":
            tir_calls += 1
            return f"import sys\n# fixed{tir_calls}\nprint(int(sys.stdin.read().strip()) * 2)\n"
        return ""

    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))
    assert "* 2" in winner
    assert tir_calls <= 2  # Budgeted Wave-1 TIR never exceeds max_wave1_repairs_total=2


def test_consilience_weight_formula_and_structured_tie_break():
    # Explore -> converge > uniform high shortcut > flat uncertain tail
    explore_converge = [_lp_entry(-1.2, [-1.2, -1.3, -1.4, -1.5, -1.6])] * 16 + [
        _lp_entry(-0.01, [-0.01, -5.0, -6.0, -7.0, -8.0])
    ] * 16
    shortcut = [_lp_entry(-0.01, [-0.01, -5.0, -6.0, -7.0, -8.0])] * 32
    flat_tail = [_lp_entry(-1.6, [-1.6, -1.6, -1.6, -1.6, -1.6])] * 32

    w_ec = g.consilience_weight(explore_converge)
    w_sc = g.consilience_weight(shortcut)
    w_ft = g.consilience_weight(flat_tail)
    assert 0.5 <= w_ft < w_sc < w_ec <= 2.0
    assert g.consilience_weight([]) == 1.0
    assert g.consilience_weight(shortcut[:10]) == 1.0

    # End-to-end: Consilience weight breaks a 1-vs-1 tie in structured()
    def handler(url, req):
        handler.n += 1
        if handler.n == 1:
            return _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {"content": '```python\nimport json\nprint(json.dumps({"val": 10}))\n```'},
                            "finish_reason": "stop",
                            "logprobs": {"content": flat_tail},
                        }
                    ]
                },
            )
        return _FakeResponse(
            200,
            {
                "choices": [
                    {
                        "message": {"content": '```python\nimport json\nprint(json.dumps({"val": 20}))\n```'},
                        "finish_reason": "stop",
                        "logprobs": {"content": explore_converge},
                    }
                ]
            },
        )

    handler.n = 0
    sess = _FakeSession(post_handler=handler)
    swarm = apex_swarm.Swarm(sess, "http://127.0.0.1:8080", "m", apex_swarm.Problem("JSON", "Compute val."), 2)
    # Patch exec_arbiter/judge not to run on close tie? Wait: 1 vs 1 has ranked[0][1] < ranked[1][1] + 2 so arbiter runs;
    # let arbiter return empty so judge compares ranked[0] (20) vs ranked[1] (10) where ranked[0] is higher-Consilience!
    async def fake_judge(a, b):
        return a  # returns first arg = ranked[0]!

    with patch.object(swarm, "judge", fake_judge):
        ans = asyncio.run(swarm.structured(["plan"]))
    assert json.loads(ans) == {"val": 20}


def test_surprisal_and_ast_hygiene_tie_breakers():
    # AST hygiene detects def eval(), bare except, mutable default, wildcard import, tuple assert, dup dict key
    dirty_code = (
        "from math import *\n"
        "class Expr:\n"
        "    def eval(self, env=[]):\n"
        "        d = {'a': 1, 'a': 2}\n"
        "        assert (1, 2)\n"
        "        try:\n"
        "            return d['a']\n"
        "        except:\n"
        "            return 0\n"
    )
    issues = g.check_python_hygiene(dirty_code)
    assert any("shadows Python builtin" in x for x in issues)
    assert any("mutable default" in x for x in issues)
    assert any("bare except" in x for x in issues)
    assert any("wildcard import" in x for x in issues)
    assert any("non-empty tuple" in x for x in issues)
    assert any("duplicate dict" in x for x in issues)
    assert g.check_python_hygiene("def clean_fn(x):\n    return x + 1\n") == []

    # Surprisal tie-breaking among 100%-passing AST-clean candidates favors higher length-norm NLL
    high_surp_lp = [_lp_entry(-1.5, [-1.5])] * 20
    low_surp_lp = [_lp_entry(-0.05, [-0.05])] * 20
    assert g.length_norm_surprisal(high_surp_lp) > g.length_norm_surprisal(low_surp_lp) > 0.0
    assert g.length_norm_surprisal([]) == 0.0

    # End-to-end in code(): clean candidate beats dirty def eval() candidate on tied passing suites
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("Python", "Write f(x) returning x+1."), 6)
    dirty_sol = "def eval(): pass\ndef f(x):\n    return x + 1\n"
    clean_sol = "def f(x):\n    return x + 1\n"

    async def ask(stage, *args, **kwargs):
        if stage == "solver":
            ask.s += 1
            return dirty_sol if ask.s == 1 else clean_sol
        if stage == "blind_test":
            return "assert f(2) == 3\n"
        return "TIE"

    ask.s = 0
    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))
    assert "def eval" not in winner


def test_v4v_suite_weights_and_end_to_end_b2_contested_quarantine():
    # Unit test v4v_suite_weights directly:
    # 1. All-fail task preserves 1.0 weights (never passes broken code)
    w_broken, c_broken = g.v4v_suite_weights([[0, 0], [0, 0]], ["inkling", "qwen"])
    assert w_broken == [1.0, 1.0] and c_broken == []

    # 2. Cross-family 0%-pass unpinned suite gets quarantined (0.0); pinned suite stays 1.0
    w_q, _ = g.v4v_suite_weights(
        [[1, 0, 0], [1, 0, 0], [1, 0, 0]],
        ["inkling", "inkling", "qwen"],
        ["inkling", "inkling", "inkling"],
        pinned_suites={2},
    )
    assert w_q == [1.0, 0.0, 1.0]

    # 3. Contested minority same-family suite (B2 signature!) is flagged in contested_indices
    w_b2, cont_b2 = g.v4v_suite_weights(
        [[1, 1, 0], [1, 1, 0], [1, 1, 1], [1, 1, 0]],
        ["inkling", "inkling", "inkling", "qwen"],
        ["inkling", "inkling", "inkling"],
    )
    assert cont_b2 == [2] and w_b2[2] == 0.25

    # 4. End-to-end Swarm.code() B2-style scenario: 1 spurious minority blind test flips winner unless V4V quarantines it!
    faithful = (
        "class Limiter:\n"
        "    def __init__(self, cap):\n"
        "        self.tokens = cap\n"
        "        self.last_t = 0\n"
        "    def consume(self, t):\n"
        "        if t > self.last_t:\n"
        "            self.last_t = t\n"
        "        if self.tokens > 0:\n"
        "            self.tokens -= 1\n"
        "            return True\n"
        "        return False\n"
    )
    over_literal = (
        "class Limiter:\n"
        "    def __init__(self, cap):\n"
        "        self.tokens = cap\n"
        "        self.last_t = 0\n"
        "    def consume(self, t):\n"
        "        if t < self.last_t:\n"
        "            return False\n"
        "        if t > self.last_t:\n"
        "            self.last_t = t\n"
        "        if self.tokens > 0:\n"
        "            self.tokens -= 1\n"
        "            return True\n"
        "        return False\n"
    )
    swarm = apex_swarm.Swarm(
        None,
        "http://primary",
        "Inkling-2-Mini-EXL3",
        apex_swarm.Problem("Python", "Fix Limiter so backwards timestamps do not subtract tokens."),
        6,
        specialist_endpoint="http://spec",
        specialist_model="Qwen3.8-27B-4bit",
    )
    audit_seen = []

    async def ask(stage, operation="", *args, **kwargs):
        if stage == "solver":
            if kwargs.get("use_specialist"):
                return faithful
            ask.s += 1
            return over_literal if ask.s == 1 else faithful
        if stage == "blind_test":
            ask.t += 1
            if ask.t == 1:
                return "l = Limiter(2)\nassert l.consume(10) is True\n"
            return (
                "l = Limiter(2)\nl.consume(10)\n"
                "assert l.consume(5) is False\n"  # Spurious minority blind test!
            )
        if stage == "audit_test":
            audit_seen.append((kwargs.get("use_specialist", False), operation))
            # Specialist catches the spurious extra rejection branch!
            if kwargs.get("use_specialist"):
                return "INVALID"
            return "VALID"
        return "TIE"

    ask.s = 0
    ask.t = 0
    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))

    assert "if t < self.last_t" not in winner
    assert any(r.get("stage") == "v4v_contested_quarantined" for r in swarm.trace)
    assert any(is_spec for is_spec, _ in audit_seen)


def test_empty_logprobs_200_auto_disables_per_endpoint():
    """HTTP 200 with 0 logprob tokens (TensorFold v1.3.10 Inkling behavior) auto-disables logprobs cleanly."""
    models = {
        "data": [{"id": "Inkling-2-Mini-EXL3", "owned_by": "tensorfold", "capabilities": {"logprobs": True, "loop_guard": True}}]
    }

    def handler(url, req):
        return _FakeResponse(
            200,
            {
                "choices": [
                    {
                        "message": {"content": "def f(x): return x"},
                        "finish_reason": "stop",
                        "logprobs": {"content": []},
                    }
                ]
            },
        )

    sess = _FakeSession(models_payload=models, post_handler=handler)
    swarm = apex_swarm.Swarm(sess, "http://127.0.0.1:8080", "Inkling-2-Mini-EXL3", apex_swarm.Problem("Python", "Write f."), 4)
    out1 = asyncio.run(swarm.ask("solver", "first", 1024, 128))
    out2 = asyncio.run(swarm.ask("solver", "second", 1024, 128))
    assert out1 == "def f(x): return x" and out2 == "def f(x): return x"
    assert sess.post_calls[0][1].get("logprobs") is True
    assert "logprobs" not in sess.post_calls[1][1]  # Auto-disabled after empty 200!
    assert "consilience_w" not in swarm.trace[-1]
    assert "surprisal" not in swarm.trace[-1]


# ---------------------------------------------------------------------------
# v5.3.1 Arm-1B Forensic Regression Tests
# ---------------------------------------------------------------------------


def test_module_level_caches_persist_across_swarm_instances():
    """Module-level capability & logprobs-rejection caches persist across Swarm instances (0 repeat 400s)."""
    models = {"data": [{"id": "thinkingmachines/Inkling-2-Mini", "owned_by": "splash"}]}
    http_400_count = 0

    def handler(url, req):
        nonlocal http_400_count
        if "logprobs" in req:
            http_400_count += 1
            return _FakeResponse(400, {"error": {"type": "invalid_request_error", "message": "unsupported field: logprobs"}})
        return _FakeResponse(200, {"choices": [{"message": {"content": "def ok(): return 1"}, "finish_reason": "stop"}]})

    sess1 = _FakeSession(models_payload=models, post_handler=handler)
    sw1 = apex_swarm.Swarm(sess1, "http://127.0.0.1:18921", "thinkingmachines/Inkling-2-Mini", apex_swarm.Problem("Python", "Write ok()."), 4)
    out1 = asyncio.run(sw1.ask("solver", "solve", 1024, 128))
    assert out1 == "def ok(): return 1"
    assert http_400_count == 1
    assert len(sess1.get_calls) == 1

    # Second completely fresh Swarm instance (simulating next HTTP request in apex_server.py)
    sess2 = _FakeSession(models_payload=models, post_handler=handler)
    sw2 = apex_swarm.Swarm(sess2, "http://127.0.0.1:18921", "thinkingmachines/Inkling-2-Mini", apex_swarm.Problem("Python", "Write ok2()."), 4)
    out2 = asyncio.run(sw2.ask("solver", "solve2", 1024, 128))
    assert out2 == "def ok(): return 1"
    assert http_400_count == 1  # ZERO new HTTP 400s!
    assert len(sess2.get_calls) == 0  # /v1/models cached at module level!
    assert "logprobs" not in sess2.post_calls[0][1]


def test_scratchpad_commit_stage_gated_and_never_effort_absent():
    """Splash Inkling warm_prefix & commit recovery ALWAYS send reasoning_effort='minimal' and skip judge/fast_solver."""
    models = {"data": [{"id": "thinkingmachines/Inkling-2-Mini", "owned_by": "splash"}]}

    def handler(url, req):
        if req.get("max_tokens") == 1:
            return _FakeResponse(200, {"choices": [{"message": {"content": "x"}, "finish_reason": "stop"}]})
        # First call exhausts budget in reasoning; commit pass returns clean answer
        if "Scratchpad excerpt:" in str(req.get("messages", [])):
            return _FakeResponse(200, {"choices": [{"message": {"content": "def rescued(): return 7"}, "finish_reason": "stop"}]})
        return _FakeResponse(
            200,
            {"choices": [{"message": {"content": "", "reasoning_content": "step 1 ... final def rescued(): return 7"}, "finish_reason": "length"}]},
        )

    long_prompt = "Implement a complete deterministic helper function with full edge-case handling. " * 6
    sess = _FakeSession(models_payload=models, post_handler=handler)
    sw = apex_swarm.Swarm(sess, "http://127.0.0.1:18991", "thinkingmachines/Inkling-2-Mini", apex_swarm.Problem("Python", long_prompt), 4)

    # 1. warm_prefix must set reasoning_effort="minimal" (never absent!)
    assert asyncio.run(sw.warm_prefix()) is True
    warm_req = sess.post_calls[0][1]
    assert warm_req.get("reasoning_effort") == "minimal"
    assert warm_req.get("thinking_token_budget") == 0

    # 2. judge and fast_solver hitting length must NOT trigger scratchpad-commit recovery
    pre_calls = len(sess.post_calls)
    j_out = asyncio.run(sw.ask("judge", "A or B", 2560, 0))
    assert j_out == ""
    assert len(sess.post_calls) == pre_calls + 1

    pre_calls2 = len(sess.post_calls)
    fs_out = asyncio.run(sw.ask("fast_solver", "solve fast", 4096, 192))
    assert fs_out == ""
    assert not any("Scratchpad excerpt:" in str(c[1].get("messages", [])) for c in sess.post_calls[pre_calls2:])

    # 3. deep solver hitting length DOES trigger commit recovery with reasoning_effort="minimal" & max_tokens<=2048
    pre_calls3 = len(sess.post_calls)
    s_out = asyncio.run(sw.ask("solver", "solve deep", 8192, 768))
    assert s_out == "def rescued(): return 7"
    commit_calls = [c[1] for c in sess.post_calls[pre_calls3:] if "Scratchpad excerpt:" in str(c[1].get("messages", []))]
    assert len(commit_calls) == 1
    assert commit_calls[0].get("reasoning_effort") == "minimal"
    assert commit_calls[0].get("thinking_token_budget") == 0
    assert commit_calls[0].get("max_tokens", 9999) <= 6144


def test_rescue_stray_tool_calls_preserves_search_replace_and_regex():
    """SEARCH/REPLACE patch payloads and raw regex backslashes must never be altered by salvage heuristics."""
    patch_txt = (
        "<<<<<<< SEARCH\n"
        "def get(self, tx, key):\n"
        "    if ts < tx.start_ts:\n"
        "        return val\n"
        "=======\n"
        "def get(self, tx, key):\n"
        "    if ts <= tx.start_ts:\n"
        "        return val\n"
        ">>>>>>> REPLACE\n\n"
        "<<<<<<< SEARCH\n"
        "def abort(self, tx):\n"
        "    self.clock += 1\n"
        "=======\n"
        "def abort(self, tx):\n"
        "    self.active_txs.pop(tx.tx_id, None)\n"
        "    tx.writes.clear()\n"
        ">>>>>>> REPLACE"
    )
    assert apex_utils.rescue_stray_tool_calls(patch_txt) == patch_txt

    regex_code = (
        "```python\n"
        "import re\n"
        "TOK = re.compile(r\"(?P<PLUS>\\+)|(?P<STAR>\\*)|(?P<NUM>\\d+)\")\n"
        "```\n"
    )
    assert apex_utils.extract_code_block(regex_code, "python") == (
        "import re\n"
        "TOK = re.compile(r\"(?P<PLUS>\\+)|(?P<STAR>\\*)|(?P<NUM>\\d+)\")"
    )


def test_patch_unfenced_embedded_python_filters_broken_hunks():
    """Swarm.patch() extracts unfenced embedded Python and rejects patches with failing hunks before judging."""
    base_src = (
        "class Store:\n"
        "    def __init__(self):\n"
        "        self.clock = 0\n"
        "        self.active = set()\n"
        "        self.data = {}\n"
        "    def visible(self, ts, start):\n"
        "        return ts < start\n"
        "    def abort(self, tx_id):\n"
        "        self.clock += 1\n"
        "        return False\n"
    )
    prompt = (
        "Fix BOTH bugs in Store below using ONLY SEARCH/REPLACE blocks:\n"
        "1. visible must be inclusive (ts <= start).\n"
        "2. abort must remove tx_id from self.active and not advance self.clock.\n\n"
        + base_src
    )
    extracted = apex_swarm._extract_unfenced_embedded_python(prompt)
    assert extracted.startswith("class Store:")
    assert "def abort(self, tx_id):" in extracted

    broken_patch = (
        "<<<<<<< SEARCH\n"
        "        return ts < start\n"
        "=======\n"
        "        return ts <= start\n"
        ">>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n"
        "        nonexistent_line_1()\n"
        "=======\n"
        "        pass\n"
        ">>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n"
        "        nonexistent_line_2()\n"
        "=======\n"
        "        pass\n"
        ">>>>>>> REPLACE"
    )
    good_patch = (
        "<<<<<<< SEARCH\n"
        "        return ts < start\n"
        "=======\n"
        "        return ts <= start\n"
        ">>>>>>> REPLACE\n"
        "<<<<<<< SEARCH\n"
        "    def abort(self, tx_id):\n"
        "        self.clock += 1\n"
        "        return False\n"
        "=======\n"
        "    def abort(self, tx_id):\n"
        "        self.active.discard(tx_id)\n"
        "        return True\n"
        ">>>>>>> REPLACE"
    )

    sw = apex_swarm.Swarm(None, "http://local", "Inkling-2-Mini", apex_swarm.Problem("patch", prompt), 4)
    patch_replies = [broken_patch, good_patch, broken_patch, broken_patch]

    async def fake_ask(stage, operation="", *args, **kwargs):
        if stage == "patch":
            return patch_replies.pop(0) if patch_replies else broken_patch
        if stage == "blind_test":
            return (
                "s = Store()\n"
                "assert s.visible(5, 5) is True\n"
                "s.active.add(1)\n"
                "s.abort(1)\n"
                "assert 1 not in s.active and s.clock == 0\n"
            )
        return "A"

    with patch.object(sw, "ask", fake_ask):
        winner = asyncio.run(sw.patch(["plan1", "plan2"]))

    assert winner == good_patch
    assert any(m.get("stage") == "patch_sandbox" for m in sw.matrix)


def test_static_invalid_regex_hygiene_and_code_demotion():
    """check_python_hygiene catches unguarded crashing re.compile literals and Swarm.code() demotes them."""
    broken_re = (
        "import re\n"
        "def tokenize(s):\n"
        "    rx = re.compile(r\"(?P<PLUS>+) # unescaped quantifier\", re.VERBOSE)\n"
        "    return list(rx.finditer(s))\n"
        "def add(a, b): return a + b\n"
    )
    clean_re = (
        "import re\n"
        "def tokenize(s):\n"
        "    rx = re.compile(r\"(?P<PLUS>\\+)\", re.VERBOSE)\n"
        "    return list(rx.finditer(s))\n"
        "def add(a, b): return a + b\n"
    )
    guarded_re = (
        "import re\n"
        "def check_bad():\n"
        "    try:\n"
        "        re.compile(\"+\")\n"
        "    except re.error:\n"
        "        return True\n"
    )

    bad_issues = g.check_python_hygiene(broken_re)
    assert g.has_fatal_python_hygiene(bad_issues)
    assert not g.has_fatal_python_hygiene(g.check_python_hygiene(clean_re))
    assert not g.has_fatal_python_hygiene(g.check_python_hygiene(guarded_re))

    # Even if blind tests only test add() and miss tokenize(), Swarm.code() must prefer clean_re over broken_re
    sw = apex_swarm.Swarm(None, "http://local", "Inkling-2-Mini", apex_swarm.Problem("Python", "Write tokenize and add."), 4)
    sols = [broken_re, clean_re]

    async def fake_ask(stage, operation="", *args, **kwargs):
        if stage in ("solver", "fast_solver"):
            return sols.pop(0) if sols else clean_re
        if stage == "blind_test":
            return "assert add(2, 3) == 5\n"
        return "A"

    with patch.object(sw, "ask", fake_ask):
        winner = asyncio.run(sw.code(["plan"]))
    assert "(?P<PLUS>\\+)" in winner


def test_contested_audit_does_not_quarantine_on_empty_verdict():
    """Contested >0%-pass blind tests are kept when an auditor returns empty/truncated, quarantined on explicit INVALID."""
    sw = apex_swarm.Swarm(
        None,
        "http://primary",
        "Inkling-2-Mini",
        apex_swarm.Problem("Python", "Implement merge."),
        6,
        specialist_endpoint="http://spec",
        specialist_model="Qwen3.8-27B-4bit",
    )

    replies_empty = ["VALID", ""]
    async def ask_empty(stage, *args, **kwargs):
        return replies_empty.pop(0)

    with patch.object(sw, "ask", ask_empty):
        assert asyncio.run(sw.audit_test_suite("assert merge() == 1", ["AssertionError"], contested=True)) is True

    replies_inv = ["VALID", "INVALID"]
    async def ask_inv(stage, *args, **kwargs):
        return replies_inv.pop(0)

    with patch.object(sw, "ask", ask_inv):
        assert asyncio.run(sw.audit_test_suite("assert merge() == 1", ["AssertionError"], contested=True)) is False

    replies_zero = ["VALID", ""]
    async def ask_zero(stage, *args, **kwargs):
        return replies_zero.pop(0)

    with patch.object(sw, "ask", ask_zero):
        assert asyncio.run(sw.audit_test_suite("assert merge() == 1", ["AssertionError"], contested=False)) is False


def test_stage_a_high_truncation_suppresses_premature_exit(monkeypatch):
    """When >=50% of Stage-A primary fast_solvers hit length with <=2 blind tests, escalate to Stage B."""
    monkeypatch.setenv("APEX_AGGRESSIVE_CASCADE_EXIT", "1")
    sw = apex_swarm.Swarm(
        None,
        "http://primary",
        "Inkling-2-Mini",
        apex_swarm.Problem("Python", "Implement merge3(base, a, b)."),
        8,
        fast_cascade_exit=True,
        specialist_endpoint="http://spec",
        specialist_model="Qwen3.8-27B-4bit",
        parallel_specialist=True,
    )
    stage_b_seen = False

    async def fake_ask(stage, operation="", *args, **kwargs):
        nonlocal stage_b_seen
        is_spec = bool(kwargs.get("use_specialist"))
        if stage == "fast_solver":
            fake_ask.fs += 1
            if fake_ask.fs <= 3:
                sw.trace.append(dict(stage="fast_solver", specialist=False, finish="length", output=""))
                return ""
            sw.trace.append(dict(stage="fast_solver", specialist=False, finish="stop", output="def merge3(x): return x"))
            return "def merge3(x): return x"
        if stage == "solver":
            if is_spec:
                sw.trace.append(dict(stage="solver", specialist=True, finish="stop", output="def merge3(x): return x"))
                return "def merge3(x): return x"
            stage_b_seen = True
            sw.trace.append(dict(stage="solver", specialist=False, finish="stop", output="def merge3(x): return x + 0"))
            return "def merge3(x): return x + 0"
        if stage == "blind_test":
            return "assert merge3(1) == 1\nassert merge3(2) == 2\nassert merge3(3) == 3\nassert merge3(4) == 4\n"
        return "A"

    fake_ask.fs = 0
    with patch.object(sw, "ask", fake_ask):
        out = asyncio.run(sw.code(["p1", "p2"]))

    assert out
    assert stage_b_seen is True
    assert any(r.get("stage") == "stage_a_high_trunc_escalate" for r in sw.trace)


def test_probe_caps_reads_splash_efforts_schema():
    """_probe_caps reads Splash 1.7.x reasoning.efforts in addition to TensorFold supported_efforts."""
    splash_models = {
        "data": [
            {
                "id": "thinkingmachines/Inkling-2-Mini",
                "owned_by": "splash",
                "max_model_len": 65536,
                "context_length": 65536,
                "reasoning": {"thinks": True, "efforts": ["minimal", "low", "medium", "high", "xhigh"], "default": "high"},
            }
        ]
    }
    sess = _FakeSession(models_payload=splash_models)
    sw = apex_swarm.Swarm(sess, "http://127.0.0.1:18921", "thinkingmachines/Inkling-2-Mini", apex_swarm.Problem("Python", "Write f."), 4)
    caps = asyncio.run(sw._probe_caps("http://127.0.0.1:18921", "thinkingmachines/Inkling-2-Mini"))
    assert caps["supported_efforts"] == ["minimal", "low", "medium", "high", "xhigh"]
    assert caps["context_length"] == 65536


def test_ask_retries_transient_503_and_connection_reset():
    """Swarm.ask retries transient HTTP 502/503 and ConnectionResetError with backoff instead of failing immediately."""
    models = {"data": [{"id": "thinkingmachines/Inkling-2-Mini", "owned_by": "splash"}]}
    calls = {"n": 0}
    sleeps: list[float] = []

    def handler(url, req):
        calls["n"] += 1
        if calls["n"] == 1:
            return _FakeResponse(503, {"error": "backend relaunching"})
        if calls["n"] == 2:
            raise ConnectionResetError("peer reset during relaunch")
        return _FakeResponse(200, {"choices": [{"message": {"content": "def recovered(): return 42"}, "finish_reason": "stop"}]})

    async def fake_sleep(sec):
        sleeps.append(sec)

    sess = _FakeSession(models_payload=models, post_handler=handler)
    sw = apex_swarm.Swarm(sess, "http://127.0.0.1:18995", "thinkingmachines/Inkling-2-Mini", apex_swarm.Problem("Python", "Write recovered."), 4)
    with patch.object(apex_swarm.asyncio, "sleep", fake_sleep):
        out = asyncio.run(sw.ask("solver", "solve", 1024, 128))
    assert out == "def recovered(): return 42"
    assert calls["n"] == 3
    assert sleeps == [1.5, 3.0]


def test_v532_prose_fast_synth_predicate_guards(monkeypatch):
    from inkling_lab import apex_server

    long_a = "Arquitectura híbrida local BM25 + vectores cuantizados con árbol de Merkle. " * 12
    long_b = "Diseño de motor incremental en Apple Silicon con presupuesto de RAM en MB/GB. " * 12
    monkeypatch.delenv("APEX_PROSE_FAST_SYNTH", raising=False)

    assert apex_server._should_skip_prose_stage_b(
        is_quant=False,
        stage_a_all_truncated=False,
        has_images=False,
        level="balanced",
        a_texts=[long_a, long_b],
        a_finishes=["stop", "stop"],
        allow_fast_wave1a=False,
    ) is True

    # Must NOT skip when disabled via env
    monkeypatch.setenv("APEX_PROSE_FAST_SYNTH", "0")
    assert apex_server._should_skip_prose_stage_b(
        is_quant=False,
        stage_a_all_truncated=False,
        has_images=False,
        level="balanced",
        a_texts=[long_a, long_b],
        a_finishes=["stop", "stop"],
        allow_fast_wave1a=False,
    ) is False
    monkeypatch.setenv("APEX_PROSE_FAST_SYNTH", "1")

    # Must NOT skip on quantitative, deep/ultra, images, fast small model, truncation, short stubs, or canonical answers
    assert apex_server._should_skip_prose_stage_b(
        is_quant=True, stage_a_all_truncated=False, has_images=False,
        level="balanced", a_texts=[long_a, long_b], a_finishes=["stop", "stop"], allow_fast_wave1a=False,
    ) is False
    assert apex_server._should_skip_prose_stage_b(
        is_quant=False, stage_a_all_truncated=False, has_images=False,
        level="deep", a_texts=[long_a, long_b], a_finishes=["stop", "stop"], allow_fast_wave1a=False,
    ) is False
    assert apex_server._should_skip_prose_stage_b(
        is_quant=False, stage_a_all_truncated=False, has_images=False,
        level="balanced", a_texts=[long_a, long_b], a_finishes=["stop", "length"], allow_fast_wave1a=False,
    ) is False
    assert apex_server._should_skip_prose_stage_b(
        is_quant=False, stage_a_all_truncated=False, has_images=False,
        level="balanced", a_texts=[long_a, long_b], a_finishes=["stop", "stop"], allow_fast_wave1a=True,
    ) is False
    assert apex_server._should_skip_prose_stage_b(
        is_quant=False, stage_a_all_truncated=False, has_images=False,
        level="balanced", a_texts=["short draft", long_b], a_finishes=["stop", "stop"], allow_fast_wave1a=False,
    ) is False
    assert apex_server._should_skip_prose_stage_b(
        is_quant=False, stage_a_all_truncated=False, has_images=False,
        level="balanced", a_texts=[long_a + "\nFinal answer: \\boxed{42}", long_b], a_finishes=["stop", "stop"], allow_fast_wave1a=False,
    ) is False


def test_v532_run_apex_deep_skips_stage_b_on_open_prose(monkeypatch):
    from inkling_lab import apex_server
    from inkling_lab.routing import RouteDecision

    monkeypatch.setenv("APEX_PROSE_FAST_SYNTH", "1")
    proxy = apex_server.ApexSwarmProxy(
        backend_url="http://127.0.0.1:19999",
        backend_model="thinkingmachines/Inkling-2-Mini",
        default_deep_lanes=8,
    )
    calls = []
    progress = []

    async def fake_backend_chat(payload, use_fast=False):
        calls.append((payload.get("reasoning_effort"), payload.get("max_tokens")))
        idx = len(calls)
        body = (
            f"Propuesta técnica #{idx}: arquitectura híbrida BM25 + vectores cuantizados en Apple Silicon "
            "con árbol de Merkle, presupuesto exacto de RAM en MB/GB, latencias en ms y tabla comparativa. "
        ) * 8
        return {
            "choices": [{"message": {"content": body}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 300, "total_tokens": 400},
        }

    async def on_prog(msg):
        progress.append(msg)

    monkeypatch.setattr(proxy, "_backend_chat", fake_backend_chat)
    decision = RouteDecision("apex_deep", 8, "general", "general", use_fast_wave1a=False)
    prompt = (
        "Diseña la arquitectura técnica de un motor local de indexación híbrida (BM25 + vectores cuantizados) "
        "para un IDE en Apple Silicon con 200.000 archivos sin bloquear la UI, incluyendo tabla Markdown."
    )
    msg, finish, _usage = asyncio.run(
        proxy.run_apex_deep(
            {"model": "apex-swarm-auto", "messages": [{"role": "user", "content": prompt}], "max_tokens": 6144},
            decision,
            on_prog,
        )
    )
    assert finish == "stop"
    assert msg["content"]
    # Exactly 2 Stage-A lanes + 1 minimal-effort Synthesizer = 3 calls (Stage B skipped!)
    assert len(calls) == 3, f"expected 3 calls (2 Stage A + 1 Synth), got {calls}"
    assert calls[2][0] == "minimal"
    assert any("Prose Fast-Synth" in m for m in progress)


def test_v533_fast_slot_ctx_respects_max_context(monkeypatch):
    from inkling_lab import fast_completions

    monkeypatch.delenv("APEX_FAST_SLOT_CTX", raising=False)
    monkeypatch.delenv("APEX_MAX_CONTEXT", raising=False)
    assert fast_completions._resolve_fast_slot_ctx() == 16384

    monkeypatch.setenv("APEX_MAX_CONTEXT", "65536")
    assert fast_completions._resolve_fast_slot_ctx() == 32768

    monkeypatch.setenv("APEX_MAX_CONTEXT", "24576")
    assert fast_completions._resolve_fast_slot_ctx() == 24576

    monkeypatch.setenv("APEX_FAST_SLOT_CTX", "8192")
    assert fast_completions._resolve_fast_slot_ctx() == 8192


def test_v533_merge_html_continuation_guards():
    from inkling_lab import web_parallel_paths

    partial = "<!DOCTYPE html>\n<html><body><canvas id=\"c\"></canvas><script>\nconst x = 1;\nconst y = 2;"
    # Case 1: Model outputs clean continuation repeating 2 tail lines
    cont_overlap = "```js\nconst x = 1;\nconst y = 2;\nconsole.log(x + y);\n</script></body></html>\n```"
    merged = web_parallel_paths._merge_html_continuation(partial, cont_overlap)
    assert merged.count("const x = 1;") == 1
    assert merged.count("const y = 2;") == 1
    assert merged.endswith("</html>")

    # Case 2: Model rewrote entire standalone HTML document -> return directly, no double HTML
    full_rewrite = "```html\n<!DOCTYPE html>\n<html><body><canvas id=\"c\"></canvas><script>const z=3;</script></body></html>\n```"
    merged2 = web_parallel_paths._merge_html_continuation(partial, full_rewrite)
    assert merged2.lower().count("<!doctype html") == 1
    assert merged2.endswith("</html>")

    # Case 3: Empty continuation keeps partial unchanged
    assert web_parallel_paths._merge_html_continuation(partial, "") == partial


def test_v533_validate_web_artifact_supports_style_set_property():
    from inkling_lab.routing import validate_web_artifact

    html = (
        "<!DOCTYPE html><html><head><style>:root{--p:0%;}</style></head><body>"
        "<canvas id=\"c\" width=\"640\" height=\"400\"></canvas>"
        "<input id=\"s\" type=\"range\" value=\"50\"/>"
        "<script>"
        "const s = document.getElementById(\"s\");"
        "s.style.setProperty(\"--val\", \"50%\");"
        "if (s.style.getPropertyValue(\"--val\") !== \"50%\") throw new Error(\"bad prop\");"
        "s.style.removeProperty(\"--val\");"
        "const ctx = document.getElementById(\"c\").getContext(\"2d\");"
        "function loop(){ ctx.clearRect(0,0,640,400); requestAnimationFrame(loop); }"
        "requestAnimationFrame(loop);"
        "</script></body></html>"
    )
    ok, errs, _bonus = validate_web_artifact(html, "orbital.html")
    assert ok is True, f"Expected valid web artifact, got errs={errs}"
