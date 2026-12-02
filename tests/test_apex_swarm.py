"""Regression for prose guesses outvoting the only executed calculation."""

import asyncio
import json
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import apex_swarm


def test_structured_prefers_executed_answer_over_repeated_guesses():
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("JSON", "Count."), 10)
    program_calls = 0

    async def ask(stage, *args):
        nonlocal program_calls
        if stage == "program":
            program_calls += 1
            if program_calls == 8:
                return """print('{"count": 7}')"""
        return '{"count": 0}'

    def execute(source, **kwargs):
        stdout = '{"count": 7}' if source.startswith("print(") else ""
        return subprocess.CompletedProcess([], 0, stdout, "")

    with (
        patch.object(swarm, "ask", ask),
        patch.object(apex_swarm.apex_sandbox, "execute", execute),
    ):
        answer = asyncio.run(swarm.structured(["enumerate"]))
    assert json.loads(answer) == {"count": 7}


def test_json_recovery_uses_the_diagnostic_from_the_executed_lane():
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("JSON", "Count."), 4)
    requests = []

    async def ask(stage, operation, *args):
        requests.append((stage, operation))
        return """print('{"count": 7}')"""

    def execute(source, **kwargs):
        return subprocess.CompletedProcess([], 0, '{"count": 7}', "")

    executions = [
        {
            "candidate": "d4",
            "source": "print(total)",
            "error": "Traceback\nNameError: name 'total' is not defined",
        }
    ]
    with patch.object(swarm, "ask", ask), patch.object(apex_swarm.apex_sandbox, "execute", execute):
        answer = asyncio.run(apex_swarm.apex_review.recover_json(swarm, "", executions))

    assert json.loads(answer) == {"count": 7}
    assert any("NameError:" in operation and "print(total)" in operation for _, operation in requests)


def test_contract_review_preserves_audited_test_that_all_candidates_fail():
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("Python", "Write inc(x)."), 4)
    candidate = "def inc(x): return x"
    verified_test = "assert inc(5) == 6"
    previous = {
        "candidates": [candidate],
        "vectors": [[True, False]],
        "suites": [verified_test],
        "rescued_suites": [verified_test],
    }

    async def ask(*args, **kwargs):
        return ""

    def execute(source, **kwargs):
        if verified_test in source:
            return subprocess.CompletedProcess([], 1, "", "AssertionError")
        return subprocess.CompletedProcess([], 0, "APEX_COMPLETE\n", "")

    with patch.object(swarm, "ask", ask), patch.object(apex_swarm.apex_sandbox, "execute", execute):
        asyncio.run(apex_swarm.apex_review.review_code(swarm, candidate, previous))

    assert swarm.matrix[-1]["rescued_suites"] == [verified_test]
    assert swarm.matrix[-1]["vectors"] == [[True, False]]


def test_code_rejects_syntax_error_and_zero_pass_blind_tests():
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("Python", "Write f(x)."), 6)

    async def ask(stage, *args, **kwargs):
        if stage == "solver":
            idx = ask.s_idx
            ask.s_idx += 1
            if idx == 0:
                return "def f(x):\n    return x + 1\n"
            return "def f(x):\n    return x\n"
        if stage == "blind_test":
            # Mix 1 truncated SyntaxError test and 1 valid test!
            idx = ask.t_idx
            ask.t_idx += 1
            if idx == 0:
                return "assert f(1) == (2"  # Truncated SyntaxError!
            return "assert f(1) == 2\n"
        return "A"

    ask.s_idx = 0
    ask.t_idx = 0

    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))
    assert "return x + 1" in winner
    # Verify truncated SyntaxError suite was filtered out!
    assert all(apex_swarm.is_valid_python_syntax(s) for s in swarm.matrix[0]["suites"])


def test_patch_applies_and_validates_in_sandbox():
    prompt = (
        "Fix bug in `inc`:\n```python\ndef inc(x):\n    return x - 1\n```\n"
        "Return SEARCH/REPLACE blocks."
    )
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("SEARCH/REPLACE", prompt), 6)

    good_patch = "<<<<<<< SEARCH\n    return x - 1\n=======\n    return x + 1\n>>>>>>> REPLACE"
    bad_patch = "<<<<<<< SEARCH\n    return x - 1\n=======\n    return x * 0\n>>>>>>> REPLACE"
    broken_patch = "<<<<<<< SEARCH\n    nonexistent\n=======\n    return x + 1\n>>>>>>> REPLACE"

    async def ask(stage, *args, **kwargs):
        if stage in ("direct_high", "patch"):
            idx = ask.p_idx
            ask.p_idx += 1
            return (bad_patch, broken_patch, good_patch, bad_patch)[idx % 4]
        if stage == "blind_test":
            return "assert inc(5) == 6\n"
        return "A"

    ask.p_idx = 0

    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.patch(["fix sign"]))
    assert "return x + 1" in winner
    assert swarm.matrix[0]["stage"] == "patch_sandbox"
    assert swarm.matrix[0]["bug_catchers"] == [True]


def test_pooled_kv_shrink_if_idle():
    import pytest
    pytest.importorskip("mlx_lm.kernels")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from inkling_lab.kv_cache import PooledQuantKVCache

    kv = PooledQuantKVCache(max_slots=8, window=0, hkv=2, head_dim=128)
    kv._ensure_cap(2048)
    assert kv.capacity >= 2048 and kv.nbytes > 0
    assert kv.shrink_if_idle(max_keep_cap=1024) is True
    assert kv.capacity == 0 and kv.nbytes == 0
    # Sliding window cache must NOT shrink
    sw = PooledQuantKVCache(max_slots=8, window=1024, hkv=2, head_dim=128)
    sw._ensure_cap(1040)
    assert sw.shrink_if_idle(max_keep_cap=512) is False
    assert sw.capacity == 1040


def test_split_python_test_suite_isolates_broken_assert():
    suite = "x = 10\nassert f(x) == 11\nassert f(0) == 999\nassert f(2) == 3\n"
    parts = apex_swarm.split_python_test_suite(suite)
    assert len(parts) == 3
    assert "x = 10" in parts[0] and "assert f(x) == 11" in parts[0]
    assert "assert f(0) == 999" in parts[1]
    assert "assert f(2) == 3" in parts[2]


def test_gather_with_quorum_cancels_stragglers():
    cancelled = []

    async def fast(v):
        await asyncio.sleep(0.01)
        return v

    async def slow():
        try:
            await asyncio.sleep(5.0)
            return "late"
        except asyncio.CancelledError:
            cancelled.append(True)
            raise

    out = asyncio.run(
        apex_swarm.gather_with_quorum([fast("a"), fast("b"), slow()], min_done=2, grace_sec=0.05)
    )
    assert out[:2] == ["a", "b"] and out[2] == ""
    assert cancelled == [True]


def test_code_cascade_fast_hit_skips_stage_b():
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("Python", "Write f(x)."), 12)
    stages_seen = []

    async def ask(stage, *args, **kwargs):
        stages_seen.append(stage)
        if stage == "fast_solver":
            idx = ask.f_idx
            ask.f_idx += 1
            return f"def f(x):\n    # impl {idx}\n    return x + 1\n"
        if stage == "blind_test":
            return "assert f(0) == 1\nassert f(1) == 2\nassert f(5) == 6\nassert f(-1) == 0\n"
        raise AssertionError(f"Should not escalate to {stage} on unanimous Stage A fast-hit!")

    ask.f_idx = 0

    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))
    assert "return x + 1" in winner
    assert swarm.matrix[-1]["stage"] == "cascade_fast_hit"
    assert "solver" not in stages_seen


def test_structured_cascade_fast_hit_skips_stage_b():
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("JSON", "Compute count." + (" " * 13000)), 12)
    call_count = 0

    async def ask(stage, *args, **kwargs):
        nonlocal call_count
        if stage == "program":
            call_count += 1
            return f"import json\nx = {call_count}\nprint(json.dumps({{'count': 42}}))\n"
        raise AssertionError(f"Should not escalate to {stage} when 3/4 distinct fast programs agree!")

    def execute(source, **kwargs):
        return subprocess.CompletedProcess([], 0, '{"count": 42}', "")

    with (
        patch.object(swarm, "ask", ask),
        patch.object(apex_swarm.apex_sandbox, "execute", execute),
    ):
        ans = asyncio.run(swarm.structured(["p"]))
    assert json.loads(ans) == {"count": 42}
    assert call_count == 4  # Closed on Stage A (4 fast lanes), never launched the 8 deep lanes!


def test_wave_blackboard_render_bounds_and_dedup():
    bb = apex_swarm.WaveBlackboard()
    assert bb.is_empty() and bb.render() == ""
    tb = "Traceback (most recent call last):\n  File '<stdin>', line 3\nZeroDivisionError: division by zero\n"
    bb.add_error(tb)
    bb.add_error(tb)  # duplicate ignored
    bb.add_stdio_mismatch(0, "42\n", "41\n")
    bb.add_disputed_test("assert f(0) == 1\nassert f(1) == 2\n")
    bb.add_note("Stage A split across 2 outputs.")
    rendered = bb.render(max_chars=260)
    assert rendered.startswith("<blackboard>") and rendered.endswith("</blackboard>")
    assert len(rendered) <= 260
    assert rendered.count("ZeroDivisionError") == 1


def test_code_cascade_stage_b_blackboard_and_clean_room():
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("Python", "Write f(x)."), 12)
    stage_b_ops: list[str] = []

    async def ask(stage, *args, **kwargs):
        op = args[0] if args else ""
        if stage == "fast_solver":
            idx = ask.f_idx
            ask.f_idx += 1
            if idx == 0:
                return "def f(x):\n    return x + 1\n"
            if idx == 1:
                return "def f(x):\n    return x / 0\n"
            return "def f(x):\n    return x\n"
        if stage == "blind_test":
            return "assert f(1) == 2\nassert f(2) == 3\n"
        if stage == "solver":
            stage_b_ops.append(op)
            return "def f(x):\n    return x + 1\n"
        if stage in ("discriminator", "repair"):
            return "def f(x):\n    return x + 1\n" if stage == "repair" else "assert f(3) == 4\n"
        return "A"

    ask.f_idx = 0

    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))
    assert "return x + 1" in winner
    assert len(swarm.blackboards) == 1
    assert stage_b_ops, "Expected escalation to Stage B"
    informed = [op for op in stage_b_ops if op.startswith("<blackboard>")]
    clean_room = [op for op in stage_b_ops if not op.startswith("<blackboard>")]
    assert len(informed) >= 2 and len(clean_room) >= 1
    # All informed lanes must share the exact same <blackboard> prefix for Prefix KV reuse
    bb_blocks = {op.split("</blackboard>")[0] for op in informed}
    assert len(bb_blocks) == 1
    assert "ZeroDivisionError" in next(iter(bb_blocks)) or "AssertionError" in next(iter(bb_blocks))


def test_structured_cascade_stage_b_blackboard_shares_errors_and_split():
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("JSON", "Compute count."), 10)
    stage_b_ops: list[str] = []
    call_idx = 0

    async def ask(stage, *args):
        nonlocal call_idx
        op = args[0] if args else ""
        if stage == "program":
            call_idx += 1
            if call_idx <= 4:
                return f"# fast {call_idx}\nprint({call_idx})"
            stage_b_ops.append(op)
            return 'import json\nprint(json.dumps({"count": 7}))'
        return '{"count": 7}'

    def execute(source, **kwargs):
        if "# fast 1" in source:
            return subprocess.CompletedProcess([], 1, "", "Traceback:\nZeroDivisionError: division by zero\n")
        if "# fast 2" in source:
            return subprocess.CompletedProcess([], 0, '{"count": 5}', "")
        if "# fast 3" in source:
            return subprocess.CompletedProcess([], 0, '{"count": 7}', "")
        if "# fast 4" in source:
            return subprocess.CompletedProcess([], 0, '{"count": 9}', "")
        return subprocess.CompletedProcess([], 0, '{"count": 7}', "")

    with (
        patch.object(swarm, "ask", ask),
        patch.object(apex_swarm.apex_sandbox, "execute", execute),
    ):
        ans = asyncio.run(swarm.structured(["plan"]))
    assert json.loads(ans) == {"count": 7}
    informed = [op for op in stage_b_ops if op.startswith("<blackboard>")]
    clean_room = [op for op in stage_b_ops if not op.startswith("<blackboard>")]
    assert len(informed) >= 2 and len(clean_room) >= 1
    bb_text = informed[0].split("</blackboard>")[0]
    assert "ZeroDivisionError" in bb_text
    assert "split across 3 distinct" in bb_text


def test_radix_prefix_tree_incremental_extension_and_lru_reuse():
    import pytest
    pytest.importorskip("mlx_lm.kernels")
    from collections import OrderedDict
    import mlx.core as mx

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from inkling_lab.batch_engine import BatchRequest, ContinuousBatchEngine, TOK_END_MESSAGE
    from inkling_lab.kv_cache import HadamardQuantKVCache

    class _FakeConv:
        def __init__(self):
            self.arrs = [mx.zeros((1, 3, 4), dtype=mx.bfloat16) for _ in range(4)]

        def __getitem__(self, i):
            return self.arrs[i]

        def __setitem__(self, i, v):
            self.arrs[i] = v

    class _FakePoolKV:
        def __init__(self):
            self.attached = None

        def set_shared_prefix(self, kv):
            self.attached = kv

    class _FakeModel:
        def __init__(self):
            self.prefill_chunks: list[list[int]] = []

        def make_cache(self, **kwargs):
            return [[HadamardQuantKVCache(k_bits=8, v_bits=4), _FakeConv()]]

        def __call__(self, xc, cache=None, **kwargs):
            toks = xc[0].tolist()
            self.prefill_chunks.append(toks)
            L = len(toks)
            k = mx.ones((1, 1, L, 128), dtype=mx.bfloat16)
            v = mx.ones((1, 1, L, 128), dtype=mx.bfloat16)
            cache[0][0].update(k, v)
            return None

    eng = object.__new__(ContinuousBatchEngine)
    eng.model = _FakeModel()
    eng.kv_mode = "tiered"
    eng.sliding_kv_mode = "k8v4"
    eng.k_schedule = None
    eng.dspark_pool = None
    eng.enable_prefix_cache = True
    eng.max_prefix_entries = 6
    eng.max_prefix_bytes = 512 * 1024**2
    eng.prefix_cache = OrderedDict()
    eng.active_prefix = None
    eng.active_lanes = []
    eng.pooled_cache = [[_FakePoolKV(), None]]
    eng.prefix_hits = 0
    eng.prefix_misses = 0
    eng.prefix_tree_extensions = 0
    eng.prefix_delta_tokens_saved = 0

    def _req(toks):
        return BatchRequest("r", toks, 32, 0.0, None, None, None, None)

    p_root = list(range(10, 169)) + [TOK_END_MESSAGE]  # 160 tokens ending at message boundary
    bb_ext = list(range(500, 595)) + [TOK_END_MESSAGE]  # +96 delta tokens ending at message boundary

    # Wave 1: cold prefill of P_root (160 tokens; snaps trailing [901] tag back to TOK_END_MESSAGE!)
    w1 = [_req(p_root + [901, i]) for i in range(3)]
    eng._ensure_shared_prefix(w1)
    assert eng.active_prefix is not None and eng.active_prefix.length == 160
    assert sum(len(c) for c in eng.model.prefill_chunks) == 160
    assert len(eng.prefix_cache) == 1

    # Wave 2: extends P_root by +96 tokens -> must ONLY prefill the 96-token delta!
    eng.model.prefill_chunks.clear()
    w2 = [_req(p_root + bb_ext + [902, i]) for i in range(3)]
    eng._ensure_shared_prefix(w2)
    assert eng.active_prefix.length == 256
    assert sum(len(c) for c in eng.model.prefill_chunks) == 96
    assert eng.prefix_tree_extensions == 1
    assert eng.prefix_delta_tokens_saved == 160
    assert len(eng.prefix_cache) == 2  # Both P_root and P_root+bb_ext retained!

    # Wave 3: returns to P_root -> 0 tokens prefilled (instant LRU tree hit!)
    eng.model.prefill_chunks.clear()
    w3 = [_req(p_root + [903, i]) for i in range(3)]
    eng._ensure_shared_prefix(w3)
    assert eng.active_prefix.length == 160
    assert eng.model.prefill_chunks == []

    # Wave 4: 3 swarm lanes on P_root + 1 unrelated outlier -> dominant cluster still hits P_root!
    eng.model.prefill_chunks.clear()
    w4 = [_req(p_root + [904, i]) for i in range(3)] + [_req(list(range(8000, 8200)))]
    eng._ensure_shared_prefix(w4)
    assert eng.active_prefix.length == 160
    assert eng.model.prefill_chunks == []


def test_diff_probe_exposes_hidden_disagreement_when_all_pass_asserts():
    """Two implementations both pass initial asserts (relative vs absolute path), but diff_probe exposes the divergence."""
    swarm = apex_swarm.Swarm(
        None,
        "",
        "",
        apex_swarm.Problem("Python", "Write resolve_path(root, rel) returning an ABSOLUTE path."),
        6,
    )
    rel_impl = "def resolve_path(root, rel):\n    return rel\n"
    abs_impl = "def resolve_path(root, rel):\n    return root.rstrip('/') + '/' + rel.lstrip('/')\n"
    probe_prompts = {}

    async def ask(stage, operation="", *args, **kwargs):
        if stage == "solver":
            idx = ask.s_idx
            ask.s_idx += 1
            # Keep the deepest lane relative so the absolute implementation starts in slot B.
            return abs_impl if idx == 2 else rel_impl
        if stage == "blind_test":
            # Weak assert that BOTH relative and absolute paths pass!
            return "assert resolve_path('/srv', 'a/b.py').endswith('a/b.py')\n"
        if stage == "diff_probe":
            return "print(repr(resolve_path('/srv', 'a/b.py')))\n"
        if stage == "diff_referee":
            # Position-swapped referee: picks whichever side outputs '/srv/a/b.py'
            parts = operation.split("Output B:")
            out_a_blk = parts[0].split("Output A:")[-1] if "Output A:" in parts[0] else ""
            return "A" if "/srv/a/b.py" in out_a_blk else "B"
        if stage in ("discriminator", "repair", "repair_clean_room"):
            probe_prompts[stage] = operation
            return ""
        return "A"

    ask.s_idx = 0

    with patch.object(swarm, "ask", ask), patch.object(apex_swarm, "_speed_tier", return_value=0):
        winner = asyncio.run(swarm.code(["plan"]))
    assert "root.rstrip" in winner
    assert swarm.matrix[0]["diff_probe"]["referee"] == "B"
    for stage in ("discriminator", "repair"):
        note = probe_prompts[stage].split("Observed behavioral divergence", 1)[1]
        assert "Candidate A output:\n'/srv/a/b.py'" in note
        assert "Candidate B output:\n'a/b.py'" in note
        assert "Referee verdict: A" in note


def test_all_fail_test_audit_rescues_valid_shared_bug_and_rejects_broken_helper():
    """Auditing 0%-pass tests rescues a valid shared-bug test (2/2 VALID) while rejecting a broken-helper test (1 INVALID)."""
    swarm = apex_swarm.Swarm(
        None,
        "",
        "",
        apex_swarm.Problem("Python", "Write inc(x) returning x + 1."),
        6,
    )
    buggy_a = "def inc(x):\n    # shared bug A\n    return x\n"
    buggy_b = "def inc(x):\n    # shared bug B\n    return x + 0\n"
    fixed_impl = "def inc(x):\n    return x + 1\n"
    clean_room_ops = []

    async def ask(stage, operation="", *args, **kwargs):
        if stage == "solver":
            idx = ask.s_idx
            ask.s_idx += 1
            return buggy_a if idx % 2 == 0 else buggy_b
        if stage == "blind_test":
            idx = ask.t_idx
            ask.t_idx += 1
            if idx == 0:
                return "assert inc(5) == 6\n"
            return "def _brute_ref(x):\n    return x + 999\nassert inc(5) == _brute_ref(5)\n"
        if stage == "audit_test":
            # Legitimate test gets 2/2 VALID; broken helper test gets INVALID!
            return "INVALID" if "_brute_ref" in operation else "VALID"
        if stage == "repair_clean_room":
            clean_room_ops.append(operation)
            return fixed_impl
        if stage == "repair":
            return buggy_a
        return ""

    ask.s_idx = 0
    ask.t_idx = 0

    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))

    assert "return x + 1" in winner
    # Valid 0%-pass test rescued; broken _brute_ref test dropped!
    suites_kept = swarm.matrix[0]["suites"]
    assert any("assert inc(5) == 6" in s for s in suites_kept)
    assert all("_brute_ref" not in s for s in suites_kept)
    # Clean-room repair received the rescued failing test WITHOUT the buggy leader's source code!
    assert clean_room_ops and "assert inc(5) == 6" in clean_room_ops[0]
    assert "shared bug A" not in clean_room_ops[0]


def test_speed_tier_breaks_tie_for_faster_implementation():
    """When two valid implementations pass identical tests, _speed_tier strictly prefers the faster one."""
    assert apex_swarm._speed_tier(45.0) > apex_swarm._speed_tier(600.0) > apex_swarm._speed_tier(1800.0) > apex_swarm._speed_tier(4000.0)
    assert apex_swarm._normalize_probe_output("Obj at 0x104f8a2b0  \n") == "Obj at 0xADDR"
    assert apex_swarm._parse_valid_verdict("VALID") is True
    assert apex_swarm._parse_valid_verdict("INVALID — helper is wrong") is False
    assert apex_swarm._parse_referee_verdict("NEITHER") == "NEITHER"
    assert apex_swarm._parse_referee_verdict("B") == "B"


def test_streaming_sample_first_early_abort_and_speed_tier():
    """With >=2 literal Sample Input/Output examples, code() verifies solvers in streaming,
    cancels slow stragglers once >=2 pass 100%, and prefers the faster runtime tier."""
    prompt = (
        "Read an integer n and print n*2.\n"
        "Sample Input 1:\n3\nSample Output 1:\n6\n"
        "Sample Input 2:\n10\nSample Output 2:\n20\n"
    )
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("STDIO", prompt, kind_override="python"), 8)
    cancelled_straggler = False
    blind_test_calls = 0
    fast_code = "import sys\nprint(int(sys.stdin.read().strip()) * 2)\n"
    slow_code = "import sys, time\ntime.sleep(0.35)\nprint(int(sys.stdin.read().strip()) * 2)\n"

    async def ask(stage, *args):
        nonlocal cancelled_straggler, blind_test_calls
        if stage == "blind_test":
            blind_test_calls += 1
            return ""
        if stage == "fast_solver":
            ask.idx += 1
            i = ask.idx
            if i == 1:
                return f"```python\n{slow_code}```"
            if i == 2:
                await asyncio.sleep(0.02)
                return f"```python\n{fast_code}```"
            try:
                await asyncio.sleep(5.0)
                return f"```python\n{fast_code}```"
            except asyncio.CancelledError:
                cancelled_straggler = True
                raise
        return ""

    ask.idx = 0
    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))

    assert winner.strip() == fast_code.strip()
    assert blind_test_calls == 0
    assert cancelled_straggler is True
    assert swarm.matrix and swarm.matrix[0].get("streaming_early_abort") is True


def test_structured_zero_anchoring_tir_self_repair():
    """A crashing Python lane in structured() gets 1 isolated TIR self-repair turn with its own stderr."""
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("JSON", "Compute 6*7."), 4)
    tir_ops: list[str] = []

    async def ask(stage, *args):
        op = args[0] if args else ""
        if stage == "program":
            return "```python\nimport json\nprint(json.dumps({'ans': undefined_var}))\n```"
        if stage == "tir_repair":
            tir_ops.append(op)
            return "```python\nimport json\nprint(json.dumps({'ans': 42}))\n```"
        return '{"ans": 42}'

    with patch.object(swarm, "ask", ask):
        ans = asyncio.run(swarm.structured(["plan"]))

    assert json.loads(ans) == {"ans": 42}
    assert tir_ops and "NameError" in tir_ops[0]


def test_structured_empty_zero_sentinel_blocks_stage_a_fast_hit():
    """Degenerate all-zero JSON from Stage A must not early-close; Stage B verifies the true answer."""
    assert apex_swarm._is_suspicious_empty_zero_json('{"count": 0}') is True
    assert apex_swarm._is_suspicious_empty_zero_json('{"items": [], "total": 0}') is True
    assert apex_swarm._is_suspicious_empty_zero_json('{"count": 7}') is False

    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("JSON", "Count valid paths."), 8)
    stage_b_seen = 0

    async def ask(stage, *args):
        nonlocal stage_b_seen
        if stage == "program":
            budget = args[2] if len(args) >= 3 else 0
            if budget <= 448:
                return '```python\nimport json\nprint(json.dumps({"count": 0}))\n```'
            stage_b_seen += 1
            return f'```python\nimport json\n_lane = {stage_b_seen}\nprint(json.dumps({{"count": 11}}))\n```'
        return '{"count": 11}'

    with patch.object(swarm, "ask", ask):
        ans = asyncio.run(swarm.structured(["plan"]))

    assert stage_b_seen >= 3
    assert json.loads(ans) == {"count": 11}
    assert any("degenerate zero/empty" in bb["text"] for bb in swarm.blackboards)


def test_structured_exec_arbiter_breaks_tie_mechanically():
    """When two distinct executed JSON answers tie closely, exec_arbiter resolves via executed Python."""
    swarm = apex_swarm.Swarm(None, "", "", apex_swarm.Problem("JSON", "Compute exact value."), 4)
    arbiter_called = False
    judge_called = False

    async def ask(stage, *args):
        nonlocal arbiter_called
        if stage == "program":
            ask.i += 1
            if ask.i <= 2:
                return f'```python\nimport json\n# a{ask.i}\nprint(json.dumps({{"val": 10}}))\n```'
            return f'```python\nimport json\n# b{ask.i}\nprint(json.dumps({{"val": 12}}))\n```'
        if stage == "audit_program":
            return ""
        if stage == "exec_arbiter":
            arbiter_called = True
            return '```python\nimport json\nprint(json.dumps({"val": 12}))\n```'
        return ""

    async def fake_judge(a, b):
        nonlocal judge_called
        judge_called = True
        return a

    ask.i = 0
    with patch.object(swarm, "ask", ask), patch.object(swarm, "judge", fake_judge):
        ans = asyncio.run(swarm.structured(["plan"]))

    assert arbiter_called is True
    assert judge_called is False
    assert json.loads(ans) == {"val": 12}


def test_spec_verify_hybrid_clean_bypass_discards_weak_drafts():
    """In Hybrid mode (fast_endpoint set), unverified fast drafts are discarded before Inkling Stage B."""
    swarm = apex_swarm.Swarm(
        None,
        "http://primary",
        "thinkingmachines/Inkling-2-Mini",
        apex_swarm.Problem("PY", "Write Python def f(x): return x + 1", kind_override="python"),
        8,
        fast_endpoint="http://fast",
        fast_model="clover-35b-a3b",
    )

    async def ask(stage, *args):
        if stage == "fast_solver":
            return "```python\ndef f(x):\n    return x - 999  # clover buggy draft\n```"
        if stage == "blind_test":
            return "```python\nassert f(2) == 3\nassert f(0) == 1\n```"
        if stage == "solver":
            return "```python\ndef f(x):\n    return x + 1  # inkling clean\n```"
        return ""

    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))

    assert "x + 1" in winner
    assert "x - 999" not in winner
    assert any(r.get("stage") == "spec_verify_escalate" for r in swarm.trace)
    # Confirm Clover's draft was never present in Stage B's candidate matrix
    assert all("x - 999" not in c for c in swarm.matrix[-1]["candidates"])


def test_sandbox_scope_kills_lingering_children_on_cancel():
    """sandbox_scope() cleanly terminates active child process groups when cancelled."""
    import threading
    import time

    res_holder = {}

    def _run_sleeper():
        with apex_swarm.apex_sandbox.sandbox_scope() as scope:
            res_holder["scope"] = scope
            res_holder["proc"] = apex_swarm.apex_sandbox.execute("import time; time.sleep(10)", timeout=10)

    t = threading.Thread(target=_run_sleeper)
    t.start()
    t0 = time.monotonic()
    while "scope" not in res_holder and time.monotonic() - t0 < 2.0:
        time.sleep(0.02)
    time.sleep(0.15)
    res_holder["scope"].cancel()
    t.join(timeout=3.0)
    assert not t.is_alive()
    assert res_holder["proc"].returncode != 0


def test_cross_family_specialist_fast_hit_skips_stage_b():
    """When 1 Stage-A solver + the independent specialist model pass >=3 valid tests, close before Stage B."""
    swarm = apex_swarm.Swarm(
        None,
        "http://127.0.0.1:18960",
        "inkling-2-mini-exl3",
        apex_swarm.Problem("Python", "Write f(x) returning x + 1."),
        12,
        specialist_endpoint="http://127.0.0.1:18962",
        specialist_model="qwen38-27b-q4g64-dflash2",
    )
    calls = []

    async def ask(stage, *args, **kwargs):
        use_spec = bool(kwargs.get("use_specialist"))
        calls.append((stage, use_spec))
        if stage == "fast_solver":
            idx = ask.f_idx
            ask.f_idx += 1
            # Only 1 of 4 Stage-A solvers gets it right -> Stage A alone cannot trigger 3/4 fast-hit
            if idx == 0:
                return "```python\ndef f(x):\n    return x + 1\n```"
            return f"```python\ndef f(x):\n    return x + {10 + idx}\n```"
        if stage == "blind_test":
            return "```python\nassert f(0) == 1\nassert f(2) == 3\nassert f(-5) == -4\n```"
        if stage == "solver" and use_spec:
            return "```python\ndef f(x):\n    # Qwen 4-bit clean-room\n    return x + 1\n```"
        raise AssertionError(f"Unexpected Stage B call: stage={stage}, use_specialist={use_spec}")

    ask.f_idx = 0
    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))
    assert "Qwen 4-bit clean-room" in winner
    assert swarm.matrix[-1]["stage"] == "cross_family_fast_hit"
    assert ("solver", False) not in calls


def test_direct_deep_wave_specialist_sniper_wins_swe():
    """In Direct Deep Wave (skip_stage_a=True), sequential 4-bit specialist rescues buggy 2.5bpw candidates."""
    swarm = apex_swarm.Swarm(
        None,
        "http://127.0.0.1:18960",
        "inkling-2-mini-exl3",
        apex_swarm.Problem("Python", "Write clamp_positive(x)."),
        8,
        skip_stage_a=True,
        specialist_endpoint="http://127.0.0.1:18962",
        specialist_model="qwen38-27b-q4g64-dflash2",
    )

    async def ask(stage, *args, **kwargs):
        use_spec = bool(kwargs.get("use_specialist"))
        if stage == "solver" and not use_spec:
            # Primary 2.5bpw misses x == 0 boundary
            return "```python\ndef clamp_positive(x):\n    return x if x > 0 else 1\n```"
        if stage == "solver" and use_spec:
            return "```python\ndef clamp_positive(x):\n    return x if x > 0 else 0\n```"
        if stage == "blind_test":
            return "```python\nassert clamp_positive(5) == 5\nassert clamp_positive(0) == 0\nassert clamp_positive(-3) == 0\n```"
        if stage in ("discriminator", "repair", "repair_clean_room", "diff_probe"):
            return "```python\ndef clamp_positive(x):\n    return x if x > 0 else 0\n```"
        return ""

    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))
    assert "else 0" in winner



def test_parallel_specialist_wave1_fast_hit_skips_stage_b():
    """With parallel_specialist=True, Wave 1A + blind tests + clean-room specialist run concurrently at t=0 and close in 1 wave."""
    swarm = apex_swarm.Swarm(
        None,
        "http://127.0.0.1:18944",
        "primary-fast",
        apex_swarm.Problem("Python", "Write g(x) returning x * 2."),
        8,
        specialist_endpoint="http://127.0.0.1:18944",
        specialist_model="frontier-specialist",
        parallel_specialist=True,
    )
    calls = []

    async def ask(stage, *args, **kwargs):
        use_spec = bool(kwargs.get("use_specialist"))
        calls.append((stage, use_spec))
        if stage == "fast_solver":
            idx = ask.f_idx
            ask.f_idx += 1
            if idx == 0:
                return "```python\ndef g(x):\n    return x * 2\n```"
            return f"```python\ndef g(x):\n    return x * {3 + idx}\n```"
        if stage == "blind_test":
            return "```python\nassert g(0) == 0\nassert g(3) == 6\nassert g(-4) == -8\n```"
        if stage == "solver" and use_spec:
            return "```python\ndef g(x):\n    # frontier clean-room\n    return x * 2\n```"
        raise AssertionError(f"Unexpected Stage B call: stage={stage}, use_specialist={use_spec}")

    ask.f_idx = 0
    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))
    assert "frontier clean-room" in winner
    assert swarm.matrix[-1]["stage"] == "cross_family_fast_hit"
    assert ("solver", False) not in calls
    assert calls.count(("solver", True)) == 1


def test_parallel_specialist_direct_deep_wave_launches_together():
    """With parallel_specialist=True in Direct Deep Wave, specialist runs once in parallel with deep solvers."""
    swarm = apex_swarm.Swarm(
        None,
        "http://127.0.0.1:18944",
        "primary-deep",
        apex_swarm.Problem("Python", "Write abs_val(x)."),
        8,
        skip_stage_a=True,
        specialist_endpoint="http://127.0.0.1:18944",
        specialist_model="frontier-specialist",
        parallel_specialist=True,
    )
    spec_calls = 0

    async def ask(stage, *args, **kwargs):
        nonlocal spec_calls
        use_spec = bool(kwargs.get("use_specialist"))
        if stage == "solver" and use_spec:
            spec_calls += 1
            return "```python\ndef abs_val(x):\n    return -x if x < 0 else x\n```"
        if stage == "solver" and not use_spec:
            return "```python\ndef abs_val(x):\n    return x if x > 0 else 0\n```"
        if stage == "blind_test":
            return "```python\nassert abs_val(5) == 5\nassert abs_val(0) == 0\nassert abs_val(-3) == 3\n```"
        return "```python\ndef abs_val(x):\n    return -x if x < 0 else x\n```"

    with patch.object(swarm, "ask", ask):
        winner = asyncio.run(swarm.code(["plan"]))
    assert "-x if x < 0" in winner
    assert spec_calls == 1


def test_v4_arena_ast_sanitizer_and_isolated_dataclass():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import apex_v4_arena

    raw = """from __future__ import annotations
import time
from dataclasses import dataclass
from typing import Optional

@dataclass(frozen=True)
class Cert:
    view: int
    val: Optional[str] = None

def run_node(x: int) -> Cert:
    return Cert(x, "ok")
"""
    cleaned, notes = apex_v4_arena.sanitize_python_candidate(raw)
    assert "import time" not in cleaned
    assert "__future__" not in cleaned
    assert any("pruned_unused:time" in n for n in notes)
    ns = {"__name__": "__isolated_sandbox__", "__builtins__": __builtins__}
    exec(compile(cleaned, "<test>", "exec"), ns)
    c = ns["run_node"](7)
    assert c.view == 7 and c.val == "ok"


def test_v4_arena_regime_classifier_and_cvar():
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
    import apex_v4_arena

    assert apex_v4_arena.classify_task_regime("Given an array nums, return two indices.", "py") == "DISCRETE_EXACT"
    assert apex_v4_arena.classify_task_regime(
        "Design a POMDP policy balancing worst-2 world drawdown and zero false positives under regime shift.", "py"
    ) == "QUANTITATIVE_SIM"
    assert apex_v4_arena.classify_task_regime(
        "Audit the spec vs code contradictions and output a JSON postmortem.", "json"
    ) == "STRUCTURED_AUDIT"
    sc = apex_v4_arena.compute_maximin_cvar_score([1.0, 1.0, 1.0, 0.0, 0.0])
    assert abs(sc - 0.36) < 1e-6
