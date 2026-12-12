"""Unit & contract tests for ApexSwarm v6.0 Lab (Tri-Brain Cascade, Parallel Writer, JSON Arrays)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
from types import SimpleNamespace

import pytest

from inkling_lab import parallel_writer, routing, tribrain_cascade
from scripts import apex_sandbox, apex_verify_guards, swarm_code_utils


def test_tribrain_requires_cross_family_candidates_and_tests():
    # Single family passing -> must NOT close
    dec_single = tribrain_cascade.evaluate_cross_family_agreement(
        candidates=["def f(): return 1", "def f(): return 2"],
        vectors=[(True, True, True, True), (True, True, True, True)],
        trunc_flags=[False, False],
        cand_families=["qwen4", "qwen4"],
        cand_ms=[5.0, 6.0],
        suite_families=["qwen4", "qwen", "qwen4"],
        n_stdio=0,
        speed_tier_fn=lambda ms: 2,
    )
    assert not dec_single.can_close
    assert dec_single.reason == "single_family_only"

    # Two families passing, but tests all from one family -> must NOT close
    dec_single_tests = tribrain_cascade.evaluate_cross_family_agreement(
        candidates=["def f(): return 1", "def f(): return 1"],
        vectors=[(True, True, True, True), (True, True, True, True)],
        trunc_flags=[False, False],
        cand_families=["qwen4", "qwen"],
        cand_ms=[5.0, 6.0],
        suite_families=["qwen4", "qwen4", "qwen4"],
        n_stdio=0,
        speed_tier_fn=lambda ms: 2,
    )
    assert not dec_single_tests.can_close
    assert dec_single_tests.reason == "single_family_tests_only"

    # Two distinct families + independent tests -> closes and prefers specialist (qwen) over qwen4 at same speed tier
    dec_ok = tribrain_cascade.evaluate_cross_family_agreement(
        candidates=["def f(): return 1", "def f(): return 1"],
        vectors=[(True, True, True, True), (True, True, True, True)],
        trunc_flags=[False, False],
        cand_families=["qwen4", "qwen"],
        cand_ms=[10.0, 12.0],
        suite_families=["qwen4", "qwen4", "qwen"],
        n_stdio=0,
        speed_tier_fn=lambda ms: 2,
        safe_flags=[True, True],
    )
    assert dec_ok.can_close
    assert dec_ok.winner_idx == 1
    assert dec_ok.partner_idx == 0
    assert dec_ok.families_agreed == ("qwen", "qwen4")

    # Unsafe candidate blocked even if passing tests
    dec_unsafe = tribrain_cascade.evaluate_cross_family_agreement(
        candidates=["def f(): return 1", "def f(): return 1"],
        vectors=[(True, True, True, True), (True, True, True, True)],
        trunc_flags=[False, False],
        cand_families=["qwen4", "qwen"],
        cand_ms=[10.0, 12.0],
        suite_families=["qwen4", "qwen4", "qwen"],
        n_stdio=0,
        speed_tier_fn=lambda ms: 2,
        safe_flags=[True, False],
    )
    assert not dec_unsafe.can_close


def test_behavioral_equivalence_probe_real_sandbox():
    sem = asyncio.Semaphore(2)
    probe = "for x in [0, 1, 5, -3]:\n    print(repr(f(x)))"

    # Identical behavior with different implementations -> True
    c_a = "def f(x): return x * x"
    c_b = "def f(x):\n    return pow(x, 2)"
    ok, oa, ob, diag = asyncio.run(
        tribrain_cascade.run_behavioral_equivalence_probe(
            c_a,
            c_b,
            probe,
            is_js=False,
            node_bin=None,
            sandbox_exec=apex_sandbox.execute,
            gate=sem,
            normalize_fn=swarm_code_utils._normalize_probe_output,
        )
    )
    assert ok is True and oa == ob and diag == "behavioral_match"

    # Subtle edge-case divergence on negative input -> False
    c_bad = "def f(x): return x * x if x >= 0 else -x * x"
    ok2, _, _, diag2 = asyncio.run(
        tribrain_cascade.run_behavioral_equivalence_probe(
            c_a,
            c_bad,
            probe,
            is_js=False,
            node_bin=None,
            sandbox_exec=apex_sandbox.execute,
            gate=sem,
            normalize_fn=swarm_code_utils._normalize_probe_output,
        )
    )
    assert ok2 is False and "diverged" in diag2.lower()


def test_parallel_writer_detection_and_numeric_reconciliation():
    r3 = (
        "Diseña la arquitectura técnica de un motor local de indexación híbrida (BM25 léxico + vectores cuantizados) "
        "para un IDE sobre Apple Silicon con 200.000 archivos de código sin bloquear la UI. Incluye: "
        "1) presupuesto numérico exacto de RAM y disco en MB/GB, 2) invalidación incremental mediante árbol de Merkle/watcher, "
        "3) pipeline de consulta híbrida con latencias objetivo en ms por etapa, y 4) tabla Markdown comparativa de trade-offs."
    )
    spec = parallel_writer.detect_parallel_document_request(r3)
    assert spec is not None
    assert spec.language == "es"
    assert spec.requires_table is True
    assert 6 <= spec.target_sections <= 8

    # Must NOT trigger on short Q&A, code-only, JSON-only, or creative prose
    assert parallel_writer.detect_parallel_document_request("Explain git reset --soft HEAD~1") is None
    assert (
        parallel_writer.detect_parallel_document_request(
            "Implement `eval_lang(code: str)` in Python supporting: 1) closures, 2) recursion, 3) ternary, 4) short-circuit."
        )
        is None
    )
    assert (
        parallel_writer.detect_parallel_document_request(
            "Return only valid JSON with 1) count, 2) sum, 3) mean, 4) median for integers 1..100."
        )
        is None
    )
    assert (
        parallel_writer.detect_parallel_document_request(
            "Write a short story about an architect designing a library with 1) shadows, 2) mirrors, 3) echoes, and 4) rain."
        )
        is None
    )

    reconciled = parallel_writer._reconcile_numeric_contract(
        {"latency_ms": {"tokenize": 1.2, "bm25": 4.5, "ann": 6.8, "total_p95": 99.0}}
    )
    assert reconciled["latency_ms"]["total_p95"] == 12.5


def test_parallel_writer_end_to_end_and_table_repair():
    plan_json = json.dumps(
        {
            "title": "Hybrid Code Indexer",
            "shared_facts": {"ram_mb": 1400, "latency_ms": {"bm25": 4.0, "ann": 6.0, "total_ms": 10.0}},
            "sections": [
                {"id": "s1", "heading": "## 1. Memory Budget", "must_cover": "RAM and disk", "requires_table": False, "target_words": 200},
                {"id": "s2", "heading": "## 2. Merkle Watcher", "must_cover": "Incremental updates", "requires_table": False, "target_words": 200},
                {"id": "s3", "heading": "## 3. Query Pipeline", "must_cover": "Latency stages", "requires_table": False, "target_words": 200},
                {"id": "s4", "heading": "## 4. Trade-offs", "must_cover": "Markdown table", "requires_table": True, "target_words": 200},
            ],
        }
    )
    calls = {"repair": 0}

    async def fake_planner(pl):
        return {"choices": [{"message": {"content": plan_json}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 120, "total_tokens": 170}}

    async def fake_worker(pl):
        usr = pl["messages"][-1]["content"]
        if "Rewrite section" in usr:
            calls["repair"] += 1
            body = "## 4. Trade-offs\n\n| Mode | RAM | Latency |\n|---|---|---|\n| Hybrid | 1400 MB | 10.0 ms |\n" + ("Detailed quantitative analysis of memory bandwidth and recall trade-offs. " * 6)
            return {"choices": [{"message": {"content": body}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 80, "completion_tokens": 100, "total_tokens": 180}}
        if "`s4`" in usr:
            # First pass intentionally omits Markdown table to verify surgical single-section repair!
            return {"choices": [{"message": {"content": "## 4. Trade-offs\n\n" + ("No table yet here. " * 15)}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 80, "completion_tokens": 90, "total_tokens": 170}}
        sec_h = usr.split("Heading: ", 1)[1].splitlines()[0]
        return {"choices": [{"message": {"content": f"{sec_h}\n\n" + ("Exact 1400 MB RAM and 10.0 ms pipeline latency specification. " * 8)}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 80, "completion_tokens": 110, "total_tokens": 190}}

    spec = parallel_writer.ParallelDocSpec(language="en", item_count=4, requires_table=True, target_sections=4)
    res = asyncio.run(
        parallel_writer.run_parallel_writer(
            "Design a local hybrid index with 1) RAM budget, 2) Merkle tree, 3) query ms, 4) Markdown table.",
            spec,
            planner_chat=fake_planner,
            planner_model="fast-moe",
            worker_chat=fake_worker,
            worker_model="fast-moe",
        )
    )
    assert res is not None
    assert calls["repair"] == 1
    assert res.repaired_sections == ["s4"]
    assert "| Mode | RAM | Latency |" in res.markdown
    assert "---" in res.markdown


def test_json_array_routing_and_guards():
    d1 = routing.classify_turn(
        {
            "model": "apex-swarm-auto",
            "messages": [
                {"role": "system", "content": "Answer with compact JSON only."},
                {"role": "user", "content": "Para cada entero n del 1 al 50 devuelve un array JSON ordenado con n y n*n."},
            ],
        },
        default_deep_lanes=8,
        default_tool_lanes=6,
    )
    assert d1.problem_kind == "json"

    d2 = routing.classify_turn(
        {
            "model": "apex-swarm-auto",
            "messages": [
                {"role": "user", "content": "For days 1..100 return a JSON array with fields day and balance."},
            ],
        },
        default_deep_lanes=8,
        default_tool_lanes=6,
    )
    assert d2.problem_kind == "json"

    # Must NOT hijack Python implementation prompts
    d_py = routing.classify_turn(
        {
            "model": "apex-swarm-auto",
            "messages": [
                {"role": "user", "content": "Implement a Python function parse_items() that returns a JSON array string."},
            ],
        },
        default_deep_lanes=8,
        default_tool_lanes=6,
    )
    assert d_py.problem_kind == "python"

    # Empty-zero guard and equivalence for JSON arrays
    assert swarm_code_utils._is_suspicious_empty_zero_json("[]") is True
    assert swarm_code_utils._is_suspicious_empty_zero_json("[0, 0]") is True
    assert swarm_code_utils._is_suspicious_empty_zero_json('[{"day":1,"val":5}]') is False
    assert apex_verify_guards.answers_equivalent('[{"a":1,"b":2}]', '[{"b": 2, "a": 1}]') is True
    assert apex_verify_guards.answers_equivalent('[{"a":1}]', '[{"a":2}]') is False


def test_ipc_photon_cpu_only_import():
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            "import sys; sys.modules.update(mlx=None, numpy=None); "
            "from inkling_lab import ipc_photon; "
            "assert len(ipc_photon.compute_prefix_key([1, 2, 3])) == 24",
        ],
        check=True,
    )


def test_differential_behavioral_consensus_prunes_buggy_suites():
    sem = asyncio.Semaphore(2)
    probe1 = (
        "for i, x in enumerate([0, 1, 2, 5, -3, 10]):\n"
        "    try:\n"
        "        print(f'CASE {i}: {f(x)!r}')\n"
        "    except Exception as e:\n"
        "        print(f'CASE {i}: ERR:{type(e).__name__}')\n"
    )
    c_q4 = "def f(x):\n    return x * x\n"
    c_q38 = "def f(x):\n    return pow(x, 2)\n"
    # Even when monolithic blind suites all had a hand-calc bug (0/2 pass rate),
    # differential behavioral consensus across two orthogonal families closes cleanly!
    res = asyncio.run(
        tribrain_cascade.evaluate_differential_behavioral_consensus(
            candidates=[c_q4, c_q38],
            vectors=[(True, False, False), (True, False, False)],
            trunc_flags=[False, False],
            cand_families=["qwen4", "qwen"],
            cand_ms=[5.0, 6.0],
            n_suites=2,
            n_stdio=0,
            probes=[probe1],
            is_js=False,
            node_bin=None,
            sandbox_exec=apex_sandbox.execute,
            gate=sem,
            normalize_fn=swarm_code_utils._normalize_probe_output,
            speed_tier_fn=lambda ms: 2,
            safe_flags=[True, True],
            min_non_error_cases=5,
        )
    )
    assert res.can_close is True
    assert res.families_agreed == ("qwen", "qwen4")
    assert res.winner_idx == 1  # prefers clean-room specialist at equal speed tier

    # Divergence on even 1 edge case MUST block early close and report diagnostic!
    c_bug = "def f(x):\n    return x * x if x >= 0 else 0\n"
    res_div = asyncio.run(
        tribrain_cascade.evaluate_differential_behavioral_consensus(
            candidates=[c_q4, c_bug],
            vectors=[(True, False), (True, False)],
            trunc_flags=[False, False],
            cand_families=["qwen4", "qwen"],
            cand_ms=[5.0, 6.0],
            n_suites=1,
            n_stdio=0,
            probes=[probe1],
            is_js=False,
            node_bin=None,
            sandbox_exec=apex_sandbox.execute,
            gate=sem,
            normalize_fn=swarm_code_utils._normalize_probe_output,
            speed_tier_fn=lambda ms: 2,
            safe_flags=[True, True],
            min_non_error_cases=5,
        )
    )
    assert res_div.can_close is False
    assert res_div.reason == "behavioral_divergence"
    assert "Divergence" in res_div.divergence_note

    # Agreed SyntaxError across both families MUST block early close (protects tasks like A3)!
    c_syn_a = "def f(x):\n    if x == 5: raise SyntaxError('bad =>')\n    return x\n"
    c_syn_b = "def f(x):\n    if x == 5: raise SyntaxError('bad =>')\n    return x\n"
    res_syn = asyncio.run(
        tribrain_cascade.evaluate_differential_behavioral_consensus(
            candidates=[c_syn_a, c_syn_b],
            vectors=[(True,), (True,)],
            trunc_flags=[False, False],
            cand_families=["qwen4", "qwen"],
            cand_ms=[5.0, 6.0],
            n_suites=0,
            n_stdio=0,
            probes=[probe1],
            is_js=False,
            node_bin=None,
            sandbox_exec=apex_sandbox.execute,
            gate=sem,
            normalize_fn=swarm_code_utils._normalize_probe_output,
            speed_tier_fn=lambda ms: 2,
            safe_flags=[True, True],
            min_non_error_cases=4,
        )
    )
    assert res_syn.can_close is False
    assert res_syn.reason == "agreed_syntax_error_blocked"


def test_v62_readonly_explore_detector_and_write_syntax_guard():
    from inkling_lab import tool_swarm
    assert tool_swarm._is_readonly_explore_tool_calls([
        {"function": {"name": "read_file", "arguments": '{"path": "a.py"}'}},
        {"function": {"name": "run_command", "arguments": '{"command": "pytest -q"}'}},
    ]) is True
    assert tool_swarm._is_readonly_explore_tool_calls([
        {"function": {"name": "run_command", "arguments": '{"command": "rm -rf dist && git commit -m x"}'}},
    ]) is False
    assert tool_swarm._is_readonly_explore_tool_calls([
        {"function": {"name": "edit_file", "arguments": '{"path": "a.py", "old_text": "x", "new_text": "y"}'}},
    ]) is False
    assert tool_swarm._check_written_file_syntax([
        {"function": {"name": "write_file", "arguments": '{"path": "ok.py", "content": "x = 1"}'}}
    ]) is True
    assert tool_swarm._check_written_file_syntax([
        {"function": {"name": "write_file", "arguments": '{"path": "bad.py", "content": "def broken(:"}'}}
    ]) is False
    assert tool_swarm._check_written_file_syntax([
        {"function": {"name": "write_file", "arguments": '{"path": "bad.json", "content": "{bad"}'}}
    ]) is False


def test_v62_web_artifact_parent_element_rect_and_ancestor_walk():
    from inkling_lab.routing import validate_web_artifact
    html = '''<!doctype html><html><body><canvas id="c"></canvas><script>
      const c = document.getElementById("c");
      const r = c.parentElement.getBoundingClientRect();
      if (!(r.width > 0 && r.height > 0)) throw new Error("bad rect");
      let cur = c, steps = 0;
      while (cur && steps < 10) { cur = cur.parentElement; steps++; }
      if (steps >= 10) throw new Error("infinite parentElement loop");
    </script></body></html>'''
    ok, errs, _ = validate_web_artifact(html, "orbital.html")
    assert ok is True, f"unexpected errs: {errs}"


def test_v64_compute_tables_detector_and_roundtrip_validators():
    from inkling_lab import compute_tables as ct

    # Positive detections across CSV, Markdown table, SQL INSERT, JSONL
    s_csv = ct.detect_computable_table_request(
        "Generate a 60-row CSV inventory ledger with columns day,opening,inflow,outflow,closing. Return ONLY raw CSV."
    )
    assert s_csv is not None and s_csv.fmt == "csv" and s_csv.expected_rows == 60

    s_md = ct.detect_computable_table_request(
        "Produce a 36-month loan amortization schedule as a Markdown table with Month, Payment, Principal, Interest, Balance. Return ONLY the exact table."
    )
    assert s_md is not None and s_md.fmt == "markdown_table" and s_md.expected_rows == 36

    s_sql = ct.detect_computable_table_request(
        "Generate 40 deterministic SQL INSERT statements into orders(id,qty,unit_cents,total_cents). Return ONLY SQL."
    )
    assert s_sql is not None and s_sql.fmt == "sql_insert" and s_sql.expected_rows == 40

    s_jl = ct.detect_computable_table_request(
        "Emit 50 lines of valid JSONL telemetry records with seq,temp_c,rolling_avg. Output ONLY JSONL."
    )
    assert s_jl is not None and s_jl.fmt == "jsonl" and s_jl.expected_rows == 50

    # Strict negative exclusions (code, architecture essay, short table, JSON array)
    assert ct.detect_computable_table_request("Write a Python script to generate a 60-row CSV file.") is None
    assert ct.detect_computable_table_request("Generate a 5-row CSV of colors.") is None
    assert ct.detect_computable_table_request("Return ONLY a valid JSON array of 60 items.") is None

    # Round-trip parsers + caller-supplied independent TableCheck invariants (sequences, relations, totals!)
    csv_ok = "id,a,b,sum\n" + "\n".join(f"{i},{i*2},{i*3},{i*5}" for i in range(1, 21))
    tc = {
        "rows": 20,
        "fields": ["id", "a", "b", "sum"],
        "sequences": {"id": {"start": 1, "step": 1}},
        "relations": {"sum": ["a", "+", "b"]},
        "totals": {"sum": sum(i * 5 for i in range(1, 21))},
    }
    ok, n, rsn = ct.validate_and_parse_table(csv_ok, "csv", expected_rows=20, table_check=tc)
    assert ok is True and n == 20 and rsn == "ok"

    # Permutation bug must be caught by sequence invariant even when totals match!
    csv_perm = "id,a,b,sum\n" + "\n".join(f"{i},{i*2},{i*3},{i*5}" for i in reversed(range(1, 21)))
    ok_p, _, rsn_p = ct.validate_and_parse_table(csv_perm, "csv", expected_rows=20, table_check=tc)
    assert ok_p is False and "seq" in rsn_p

    # Non-executing SQL INSERT round-trip parser
    sql_ok = "\n".join(f"INSERT INTO items (id, name, total) VALUES ({i}, 'item_{i}', {i*10});" for i in range(1, 21))
    ok_s, n_s, _ = ct.validate_and_parse_table(sql_ok, "sql_insert", expected_rows=20)
    assert ok_s is True and n_s == 20
    ok_sbad, _, _ = ct.validate_and_parse_table("DROP TABLE items;\n" + sql_ok, "sql_insert", expected_rows=20)
    assert ok_sbad is False


def test_v64_tribrain_audit_incomplete_vector_and_winning_cluster_coverage():
    import asyncio
    from types import SimpleNamespace
    from inkling_lab import tribrain_cascade as tbc

    async def _run():
        # Candidate 0 & 1 agree on a tiny 2-line probe while candidate 2 (different output!) produces 8 non-error lines
        def fake_exec(code, node=None, timeout=5):
            if "CAND_A" in code:
                return SimpleNamespace(returncode=0, stdout="CASE 0: 1\nCASE 1: 2\nCASE 2: ERR:ValueError\nAPEX_TRIBRAIN_DIFF_OK\n", stderr="")
            return SimpleNamespace(returncode=0, stdout="".join(f"CASE {k}: {k}\n" for k in range(8)) + "APEX_TRIBRAIN_DIFF_OK\n", stderr="")

        res = await tbc.evaluate_differential_behavioral_consensus(
            candidates=["# CAND_A", "# CAND_A", "# CAND_C"],
            vectors=[(True, True), (True, True), (True, True)],
            trunc_flags=[False, False, False],
            cand_families=["qwen4", "qwen", "inkling"],
            cand_ms=[5.0, 6.0, 7.0],
            n_suites=1,
            n_stdio=0,
            probes=["print('probe')"],
            is_js=False,
            node_bin=None,
            sandbox_exec=fake_exec,
            gate=asyncio.Semaphore(4),
            normalize_fn=lambda s: s.strip(),
            speed_tier_fn=lambda ms: 1,
            min_non_error_cases=5,
        )
        assert res.can_close is False and res.reason == "winning_cluster_low_probe_coverage"

        # Incomplete vector (len=1 when n_suites=2) must be rejected!
        res2 = await tbc.evaluate_differential_behavioral_consensus(
            candidates=["# CAND_C", "# CAND_C"],
            vectors=[(True,), (True,)],
            trunc_flags=[False, False],
            cand_families=["qwen4", "qwen"],
            cand_ms=[5.0, 6.0],
            n_suites=2,
            n_stdio=0,
            probes=["print('probe')"],
            is_js=False,
            node_bin=None,
            sandbox_exec=fake_exec,
            gate=asyncio.Semaphore(4),
            normalize_fn=lambda s: s.strip(),
            speed_tier_fn=lambda ms: 1,
            min_non_error_cases=5,
        )
        assert res2.can_close is False and res2.reason == "fewer_than_two_eligible_families"

    asyncio.run(_run())


def test_v64_parallel_writer_post_repair_rechecks_finish_and_table():
    import asyncio
    from inkling_lab import parallel_writer as pw

    async def _run():
        spec = pw.ParallelDocSpec(language="en", item_count=4, requires_table=True, target_sections=2)
        plan_json = '{"title":"T","shared_facts":{"ram_mb":512},"sections":[{"id":"s1","heading":"## 1. A","must_cover":"x","requires_table":false,"target_words":100},{"id":"s2","heading":"## 2. B","must_cover":"y","requires_table":true,"target_words":100}]}'
        async def planner(_):
            return {"choices": [{"message": {"content": plan_json}, "finish_reason": "stop"}], "usage": {}}
        calls = {"n": 0}
        async def worker(pl):
            calls["n"] += 1
            txt = pl["messages"][-1]["content"]
            if "Rewrite section" in txt:
                # Simulate repair STILL truncated (finish_reason=length) -> must abort cleanly to None!
                return {"choices": [{"message": {"content": "## 2. B\n| A | B |\n|---|---|\n| 1 | 2 | " + "x"*200}, "finish_reason": "length"}], "usage": {}}
            if "s2" in txt:
                return {"choices": [{"message": {"content": "## 2. B\nNo table here " + "word "*40}, "finish_reason": "stop"}], "usage": {}}
            return {"choices": [{"message": {"content": "## 1. A\n" + "valid prose "*30}, "finish_reason": "stop"}], "usage": {}}

        res = await pw.run_parallel_writer("Design a system", spec, planner_chat=planner, planner_model="m", worker_chat=worker, worker_model="m")
        assert res is None

    asyncio.run(_run())


def test_v64_jsonl_not_misclassified_as_single_json_object():
    body = {
        "model": "apex-swarm-auto",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Generate 80 JSONL sensor telemetry lines for seq=1..80. On each line emit a compact JSON object "
                    "with keys seq, temp_dc, window_sum_3, alert. Return ONLY valid JSONL."
                ),
            }
        ],
    }
    dec = routing.classify_turn(body)
    assert dec.problem_kind != "json"


def test_v65_validate_tool_calls_nullable_anyof_oneof_and_defaults():
    tools = [
        {
            "type": "function",
            "function": {
                "name": "http_request",
                "parameters": {
                    "type": "object",
                    "required": ["method", "url", "params", "body", "timeout_ms", "tag", "headers"],
                    "properties": {
                        "method": {"type": "string"},
                        "url": {"type": "string"},
                        "params": {"anyOf": [{"type": "object"}, {"type": "null"}]},
                        "body": {"oneOf": [{"type": "object"}, {"type": "null"}]},
                        "timeout_ms": {"type": ["integer", "null"]},
                        "tag": {"type": "string", "nullable": True},
                        "headers": {"type": "object", "default": {}},
                    },
                },
            },
        }
    ]
    # Valid GET call with Pydantic/OpenAI strict nullable nulls + omitted defaulted required field
    ok_tc = [
        {
            "function": {
                "name": "http_request",
                "arguments": json.dumps(
                    {"method": "GET", "url": "/orders", "params": None, "body": None, "timeout_ms": None, "tag": None}
                ),
            }
        }
    ]
    ok, errs, _ = routing.validate_tool_calls(ok_tc, tools)
    assert ok is True and errs == [], f"Unexpected errors: {errs}"

    # Must STILL reject missing non-nullable required field (`url`)
    bad_missing = [
        {
            "function": {
                "name": "http_request",
                "arguments": json.dumps({"method": "GET", "params": None, "body": None, "timeout_ms": None, "tag": None}),
            }
        }
    ]
    ok2, errs2, _ = routing.validate_tool_calls(bad_missing, tools)
    assert ok2 is False and any("url" in e for e in errs2)

    # Must STILL reject wrong non-null type for anyOf([object, null])
    bad_type = [
        {
            "function": {
                "name": "http_request",
                "arguments": json.dumps(
                    {"method": "GET", "url": "/orders", "params": "not-an-object", "body": None, "timeout_ms": None, "tag": None}
                ),
            }
        }
    ]
    ok3, errs3, _ = routing.validate_tool_calls(bad_type, tools)
    assert ok3 is False and any("params" in e for e in errs3)


def test_v65_critic_reasoning_compaction_and_l0_error_harvester():
    from inkling_lab.blackboard import (
        WorkingBlackboard,
        compact_messages_for_critic,
        harvest_tool_errors_from_messages,
    )

    orig = [
        {"role": "user", "content": "Process order"},
        {"role": "assistant", "content": "", "reasoning_content": "secret chain 1", "tool_calls": [{"id": "c1", "function": {"name": "get_order", "arguments": "{}"}}]},
        {"role": "tool", "name": "get_order", "content": json.dumps({"status": 422, "error": "invalid customer_id"})},
        {"role": "assistant", "content": "", "reasoning": "secret chain 2", "tool_calls": [{"id": "c2", "function": {"name": "run_check", "arguments": "{}"}}]},
        {"role": "tool", "name": "run_check", "content": "<returncode>1</returncode>\nAssertionError: subtotal mismatch"},
    ]
    comp = compact_messages_for_critic(orig, keep_last_reasoning=0)
    # Tier-0 original messages remain 100% byte-identical (KV prefix safe!)
    assert orig[1]["reasoning_content"] == "secret chain 1"
    assert orig[3]["reasoning"] == "secret chain 2"
    # Critic copy strips older reasoning blocks cleanly
    assert "reasoning_content" not in comp[1]
    assert "reasoning" not in comp[3]

    bb = WorkingBlackboard()
    assert harvest_tool_errors_from_messages([{"role": "user", "content": "hi"}], bb) == 0
    n_err = harvest_tool_errors_from_messages(orig, bb)
    assert n_err == 2
    rendered = bb.render_compact(max_chars=600, slots=("failed_tools",))
    assert "422" in rendered and "rc=1" in rendered


def test_v65_reversibility_aware_pre_mutation_api_audit():
    from inkling_lab import api_mutation_audit as ama

    code_tools = [
        {"type": "function", "function": {"name": "run_command", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object", "properties": {}}}},
    ]
    assert ama.has_code_or_shell_tools(code_tools) is True
    assert ama.is_mutating_api_tool_call([{"function": {"name": "edit_file", "arguments": "{}"}}], code_tools) is False

    api_tools = [
        {"type": "function", "function": {"name": "http_request", "parameters": {"type": "object", "required": ["method", "url"], "properties": {"method": {"type": "string"}, "url": {"type": "string"}, "body": {"anyOf": [{"type": "object"}, {"type": "null"}]}}}}},
        {"type": "function", "function": {"name": "list_sent_emails", "parameters": {"type": "object", "properties": {}}}},
        {"type": "function", "function": {"name": "create_refund", "parameters": {"type": "object", "required": ["order_id", "amount_cents"], "properties": {"order_id": {"type": "string"}, "amount_cents": {"type": "integer"}}}}},
    ]
    assert ama.has_code_or_shell_tools(api_tools) is False
    assert ama.is_mutating_api_tool_call([{"function": {"name": "http_request", "arguments": json.dumps({"method": "GET", "url": "/x"})}}], api_tools) is False
    assert ama.is_mutating_api_tool_call([{"function": {"name": "list_sent_emails", "arguments": "{}"}}], api_tools) is False
    assert ama.is_mutating_api_tool_call([{"function": {"name": "http_request", "arguments": json.dumps({"method": "POST", "url": "/x"})}}], api_tools) is True
    assert ama.is_mutating_api_tool_call([{"function": {"name": "create_refund", "arguments": json.dumps({"order_id": "ORD-9", "amount_cents": 1250})}}], api_tools) is True

    prior_clean = [{"role": "user", "content": "Refund 10% of $100 order ORD-9"}, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "http_request", "arguments": json.dumps({"method": "GET", "url": "/orders/ORD-9"})}}]}]
    assert ama.has_prior_mutating_api_call(prior_clean, api_tools) is False
    prior_mut = prior_clean + [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "create_refund", "arguments": json.dumps({"order_id": "ORD-9", "amount_cents": 1000})}}]}]
    assert ama.has_prior_mutating_api_call(prior_mut, api_tools) is True

    # End-to-end REVISE -> bounded 1-shot regeneration catches wrong refund calculation before mutation
    proposed = {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "create_refund", "arguments": json.dumps({"order_id": "ORD-9", "amount_cents": 1250})}}]}
    corrected = {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "create_refund", "arguments": json.dumps({"order_id": "ORD-9", "amount_cents": 1000})}}]}
    regen_calls: list[str] = []

    async def fake_critic(_pl):
        return {"choices": [{"message": {"content": json.dumps({"verdict": "REVISE", "issues": ["10% of $100 is 1000 cents, not 1250 cents"], "fix_guidance": "Set amount_cents=1000"})}}]}

    async def fake_regen(fb: str):
        regen_calls.append(fb)
        return corrected

    final_msg, meta = asyncio.run(
        ama.run_pre_mutation_audit(
            messages=prior_clean,
            tools_spec=api_tools,
            proposed_message=proposed,
            critic_chat=fake_critic,
            critic_model="test-critic",
            regenerate_fn=fake_regen,
        )
    )
    assert meta["ran"] is True and meta["verdict"] == "REVISE" and meta["revised"] is True
    assert len(regen_calls) == 1 and "1000 cents" in regen_calls[0]
    assert json.loads(final_msg["tool_calls"][0]["function"]["arguments"])["amount_cents"] == 1000


def test_v66_code_presubmit_deterministic_dual_critic_and_takeover_continuity():
    from inkling_lab import code_presubmit_gate as cpg
    from inkling_lab import jev_router

    cpg.clear_presubmit_state()
    code_tools = [
        {"type": "function", "function": {"name": "run_command", "parameters": {"type": "object", "required": ["command"], "properties": {"command": {"type": "string"}}}}},
        {"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object", "required": ["path", "old_text", "new_text"], "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}}}},
    ]

    # Case 1: Deterministic 0ms catch — edited file AFTER last passing test run!
    msgs_unverified = [
        {"role": "system", "content": "Fix app.py and make pytest pass."},
        {"role": "user", "content": "Fix the bug in app.py."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t1", "function": {"name": "run_command", "arguments": json.dumps({"command": "pytest"})}}]},
        {"role": "tool", "tool_call_id": "t1", "name": "run_command", "content": "3 passed in 0.1s"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "t2", "function": {"name": "edit_file", "arguments": json.dumps({"path": "app.py", "old_text": "a", "new_text": "b"})}}]},
        {"role": "tool", "tool_call_id": "t2", "name": "edit_file", "content": "ok"},
    ]
    proposed_close = {"role": "assistant", "content": "All done! Fixed app.py."}
    followup_call = {"role": "assistant", "content": "", "tool_calls": [{"id": "t3", "type": "function", "function": {"name": "run_command", "arguments": json.dumps({"command": "pytest -q"})}}]}

    critic_called = []
    async def never_called_critic(_pl):
        critic_called.append(1)
        return {"choices": [{"message": {"content": json.dumps({"verdict": "APPROVE", "issues": []})}}]}

    async def fake_regen(_fb: str):
        return followup_call

    final_m, meta = asyncio.run(
        cpg.run_code_presubmit_gate(
            messages=msgs_unverified,
            tools_spec=code_tools,
            proposed_message=proposed_close,
            critic1_chat=never_called_critic,
            critic1_model="c1",
            critic2_chat=never_called_critic,
            critic2_model="c2",
            regenerate_fn=fake_regen,
        )
    )
    assert meta["ran"] is True and meta["source"] == "deterministic_0ms" and meta["verdict"] == "REVISE" and meta["revised"] is True
    assert critic_called == []  # 0ms deterministic catch saved LLM calls!
    assert final_m["tool_calls"][0]["function"]["name"] == "run_command"

    # Takeover continuity: even when adversarial follow-up test returns rc=1, classify_turn stays on Tier-0 & skips JEV!
    msgs_rc1 = msgs_unverified + [
        followup_call,
        {"role": "tool", "tool_call_id": "t3", "name": "run_command", "content": "<returncode>1</returncode>\nFAILED test_edge.py::test_race"},
    ]
    dec_takeover = routing.classify_turn({"model": "apex-swarm-auto", "tools": code_tools, "messages": msgs_rc1})
    assert dec_takeover.tier == "fast" and dec_takeover.reason.startswith("presubmit_takeover_followup:")
    assert jev_router.should_skip_jev({"model": "apex-swarm-auto", "tools": code_tools, "messages": msgs_rc1}, dec_takeover) is True

    # 1-shot session cap: gate NEVER fires a 2nd time on the same task!
    assert cpg.should_run_code_presubmit_gate(messages=msgs_rc1, tools_spec=code_tools, proposed_message=proposed_close) is False

    # Case 2: Dual-brain confirmation vetoes single-30B false positive!
    cpg.clear_presubmit_state()
    msgs_clean = [
        {"role": "system", "content": "Fix lib.py."},
        {"role": "user", "content": "Fix lib.py and verify."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "e1", "function": {"name": "edit_file", "arguments": json.dumps({"path": "lib.py", "old_text": "x", "new_text": "y"})}}]},
        {"role": "tool", "tool_call_id": "e1", "name": "edit_file", "content": "ok"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "e2", "function": {"name": "run_command", "arguments": json.dumps({"command": "pytest"})}}]},
        {"role": "tool", "tool_call_id": "e2", "name": "run_command", "content": "12 passed in 0.2s"},
    ]
    async def c1_rev(_pl):
        return {"choices": [{"message": {"content": json.dumps({"verdict": "REVISE", "issues": ["maybe add a docstring?"]})}}]}
    async def c2_ok(_pl):
        return {"choices": [{"message": {"content": json.dumps({"verdict": "APPROVE", "issues": []})}}]}

    final_m2, meta2 = asyncio.run(
        cpg.run_code_presubmit_gate(
            messages=msgs_clean,
            tools_spec=code_tools,
            proposed_message=proposed_close,
            critic1_chat=c1_rev,
            critic1_model="c1",
            critic2_chat=c2_ok,
            critic2_model="c2",
            regenerate_fn=fake_regen,
        )
    )
    assert meta2["ran"] is True and meta2["verdict"] == "APPROVE" and meta2["source"] == "single_critic_vetoed" and meta2["revised"] is False
    assert final_m2 is proposed_close
    cpg.clear_presubmit_state()


def test_v661_eco48_parallel_scaffold_max_concurrency_and_compute_tables_single_model():
    from inkling_lab import compute_tables as ct
    from inkling_lab import parallel_scaffold as ps

    # 1. Verify max_concurrency=4 semaphore bounds simultaneous flights cleanly on 48GB Eco-VRAM
    in_flight = 0
    peak_flight = 0
    async def mock_chat(pl):
        nonlocal in_flight, peak_flight
        in_flight += 1
        peak_flight = max(peak_flight, in_flight)
        await asyncio.sleep(0.02)
        in_flight -= 1
        u = str((pl.get("messages") or [{}])[-1].get("content") or "")
        if "JSON" in u or "contract" in u.lower():
            return {"choices": [{"message": {"content": json.dumps({"summary": "ok", "files": {}})}}]}
        return {"choices": [{"message": {"content": "```python\nx = 1\n```"}}]}

    spec = ps.detect_multifile_scaffold_request("Create a 6-file Python package consisting of `pkg/a.py`, `pkg/b.py`, `pkg/c.py`, `pkg/d.py`, `pkg/e.py`, and `pkg/f.py`.")
    assert spec is not None
    res = asyncio.run(ps.run_parallel_scaffold("Create 6 files", spec, chat_fn=mock_chat, model="qwen4", max_concurrency=4))
    assert peak_flight <= 4 and len(getattr(res, "files", {})) == 6 and "pkg/f.py" in res.markdown

    # 2. Verify compute_tables works cleanly with specialist=None (48GB Mono-Primary / Eco-VRAM, 2 distinct ASTs)
    call_n = [0]
    async def mock_mono(pl):
        call_n[0] += 1
        if call_n[0] == 1:
            code = "```python\nprint('a,b')\nfor i in range(1, 21):\n    print(f'{i},{i*2}')\n```"
        else:
            code = "```python\nrows = ['a,b'] + [f'{k},{k+k}' for k in range(1, 21)]\nprint('\\n'.join(rows))\n```"
        return {"choices": [{"message": {"content": code}}]}

    tspec = ct.ComputeTableSpec(fmt="csv", expected_rows=20, language="en")
    cres = asyncio.run(ct.run_compute_table("20 rows csv", tspec, fast_chat=mock_mono, fast_model="qwen4-48gb", specialist_chat=None, specialist_model=None))
    assert cres is not None and cres.row_count == 20 and cres.distinct_asts == 2
