"""Comprehensive unit tests for ApexSwarm/inkling_lab/tool_opt.py."""

from __future__ import annotations

import asyncio
import copy
import json
import math
import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inkling_lab import tool_opt


# ---------------------------------------------------------------------------
# 1. validate_code_tool_args
# ---------------------------------------------------------------------------


class TestValidateCodeToolArgs:
    def test_valid_python_write_tools_and_key_aliases(self):
        code = "def add(a: int, b: int) -> int:\n    return a + b\n"
        cases = [
            ("write_file", {"path": "math_utils.py", "content": code}),
            ("create_file", {"file_path": "pkg/mod.py", "code": code}),
            ("save_file", {"target_file": "run.py", "text": code}),
            ("WRITE", {"filename": "script.PY", "new_content": code}),
        ]
        for tool_name, args in cases:
            ok, errs, bonus = tool_opt.validate_code_tool_args(tool_name, args)
            assert ok is True, f"Failed for {tool_name}: {errs}"
            assert errs == []
            assert bonus == pytest.approx(0.35)

    def test_invalid_python_syntax_error(self):
        broken = "def broken(x:\n    return x + 1\n"
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "write_file",
            {"path": "broken.py", "content": broken},
        )
        assert ok is False
        assert len(errs) == 1
        assert "python syntax error line 1:" in errs[0]
        assert bonus == 0.0

    def test_empty_python_file_allowed_without_bonus(self):
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "write_file",
            {"path": "pkg/__init__.py", "content": ""},
        )
        assert (ok, errs, bonus) == (True, [], 0.0)

    def test_valid_and_invalid_json(self):
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "write_file",
            {"path": "config.json", "content": '{"name": "apex", "lanes": [1, 2, 3]}'},
        )
        assert (ok, errs, bonus) == (True, [], 0.25)

        ok2, errs2, bonus2 = tool_opt.validate_code_tool_args(
            "create_file",
            {"path": "config.json", "content": '{"name": "apex", "broken": }'},
        )
        assert ok2 is False
        assert len(errs2) == 1
        assert "json syntax error" in errs2[0]
        assert bonus2 == 0.0

    def test_valid_html_and_htm(self):
        html = (
            "<!DOCTYPE html>\n"
            "<html><head><title>App</title></head>"
            "<body><main><h1>Hello</h1></main>"
            "<script>const x = 1;</script></body></html>"
        )
        for fname in ("index.html", "page.HTM"):
            ok, errs, bonus = tool_opt.validate_code_tool_args(
                "write_file",
                {"path": fname, "content": html},
            )
            assert ok is True, errs
            assert errs == []
            assert bonus == pytest.approx(0.25)

    def test_invalid_html_cases(self):
        # Missing closing </html>
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "write_file",
            {"path": "index.html", "content": "<!doctype html><html><body><h1>Cut off</h1>"},
        )
        assert ok is False and bonus == 0.0
        assert any("</html>" in e for e in errs)

        # Unbalanced <script> tags
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "write_file",
            {"path": "index.html", "content": "<html><body><script>const a = 1;</body></html>"},
        )
        assert ok is False and bonus == 0.0
        assert any("<script>" in e for e in errs)

        # Empty body
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "write_file",
            {"path": "index.html", "content": "<html><body>   <!-- only comment -->  </body></html>"},
        )
        assert ok is False and bonus == 0.0
        assert any("empty" in e for e in errs)

        # Empty document without body tag
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "write_file",
            {"path": "index.html", "content": "<!DOCTYPE html><html><head><title>x</title></head></html>"},
        )
        assert ok is False and bonus == 0.0
        assert any("empty" in e for e in errs)

        # Completely blank HTML
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "write_file",
            {"path": "index.html", "content": "   \n  "},
        )
        assert ok is False and bonus == 0.0

    def test_valid_js_strings_comments_templates_regex_division(self):
        js = r"""
        // Unbalanced delimiters in line comment: ((( {{{ [[[
        /* Unbalanced delimiters in block comment: ))) }}} ]]] */
        const s1 = "unbalanced ({[ inside double quotes \" still inside";
        const s2 = 'unbalanced )]} inside single quotes \' still inside';
        const re = /[({\/]/gi;
        const ratio = (10 + 20) / 5 / 2;
        function render(items) {
            const tmpl = `prefix ( ${items.map((x) => `nested ${x.id} )`).join(",")} [`;
            return { tmpl, ratio, re };
        }
        """
        for ext in (".js", ".mjs", ".cjs"):
            ok, errs, bonus = tool_opt.validate_code_tool_args(
                "write_file",
                {"path": f"app{ext}", "content": js},
            )
            assert ok is True, f"Unexpected JS errors for {ext}: {errs}"
            assert errs == []
            assert bonus == pytest.approx(0.25)

    def test_invalid_js_syntax_cases(self):
        bad_snippets = [
            ("function f(a) { return [1, 2; }", "mismatched"),
            ("function f(a) { return a + 1;", "unclosed"),
            ("const x = 1; }", "unmatched"),
            ('const s = "unterminated;', "unclosed string"),
            ("/* unterminated comment", "unclosed block comment"),
            ("const t = `unterminated ${1 + 2}", "unclosed template"),
        ]
        for code, expected_sub in bad_snippets:
            ok, errs, bonus = tool_opt.validate_code_tool_args(
                "write_file",
                {"path": "bad.js", "content": code},
            )
            assert ok is False, f"Expected failure for: {code}"
            assert bonus == 0.0
            assert any(expected_sub in e for e in errs), f"Got {errs} for {code}"

    def test_partial_edits_never_rejected(self):
        # Partial edit with old_string/new_content
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "edit_file",
            {
                "path": "app.py",
                "old_string": "    return 1",
                "new_content": "    return x + 1",
            },
        )
        assert (ok, errs, bonus) == (True, [], 0.0)

        # Indented Python partial snippet in patch_file without old_string
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "patch_file",
            {"path": "app.py", "new_content": "    if ready:\n        return True\n"},
        )
        assert (ok, errs, bonus) == (True, [], 0.0)

        # Partial JSON fragment in edit_file
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "edit_file",
            {"path": "settings.json", "new_content": '"timeout": 30,'},
        )
        assert (ok, errs, bonus) == (True, [], 0.0)

        # Partial HTML/JS edits are skipped
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "edit_file",
            {"path": "index.html", "content": "<div>partial</div><script>"},
        )
        assert (ok, errs, bonus) == (True, [], 0.0)

        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "patch",
            {"path": "app.js", "content": "if (cond) {"},
        )
        assert (ok, errs, bonus) == (True, [], 0.0)

    def test_full_file_edit_on_python_and_json_is_checked(self):
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "edit_file",
            {"path": "mod.py", "content": "def ok():\n    return 42\n"},
        )
        assert (ok, errs, bonus) == (True, [], 0.35)

        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "edit_file",
            {"path": "mod.py", "content": "def bad(:\n    return 42\n"},
        )
        assert ok is False and bonus == 0.0

        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "edit_file",
            {"path": "cfg.json", "content": '{"ok": true}'},
        )
        assert (ok, errs, bonus) == (True, [], 0.25)

        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "edit_file",
            {"path": "cfg.json", "content": '{"ok": }'},
        )
        assert ok is False and bonus == 0.0

    def test_non_code_and_non_write_tools_passthrough(self):
        assert tool_opt.validate_code_tool_args("read_file", {"path": "a.py", "content": "def (:"}) == (
            True,
            [],
            0.0,
        )
        assert tool_opt.validate_code_tool_args("bash", {"command": "echo hi"}) == (True, [], 0.0)
        assert tool_opt.validate_code_tool_args(
            "write_file",
            {"path": "README.md", "content": "# Title (unclosed"},
        ) == (True, [], 0.0)

    def test_js_validator_is_fast_pure_python(self):
        large_js = "function f(a) { return { k: [a, 'x('] }; }\n" * 1000
        t0 = time.perf_counter()
        ok, errs, bonus = tool_opt.validate_code_tool_args(
            "write_file",
            {"path": "bundle.js", "content": large_js},
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert (ok, errs, bonus) == (True, [], 0.25)
        assert elapsed_ms < 100.0


# ---------------------------------------------------------------------------
# 2. estimate_messages_tokens & fit_request_to_context
# ---------------------------------------------------------------------------


class TestContextFitting:
    def test_estimate_messages_tokens_text_tools_and_images(self):
        msgs = [
            {"role": "system", "content": "a" * 340},  # 100 tokens
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "b" * 340},  # 100 tokens
                    {
                        "type": "image_url",
                        "image_url": {"url": "data:image/png;base64," + "A" * 50000},
                    },  # 672 tokens, NOT 50000/3.4!
                ],
            },
        ]
        tools = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}}]
        est = tool_opt.estimate_messages_tokens(msgs, tools)
        expected_text = math.ceil(680 / 3.4) + 6 * 2
        expected_tools = math.ceil(len(json.dumps(tools, ensure_ascii=False)) / 3.4)
        assert est == expected_text + 672 + expected_tools

    def test_fit_request_clamps_max_tokens_and_max_completion_tokens_without_mutating(self):
        # Simulate T4_28k prompt on a 32768-context GPU
        body = {
            "model": "inkling",
            "messages": [
                {"role": "system", "content": "You are a helpful coding assistant."},
                {"role": "user", "content": "x" * int(28000 * 3.4)},
            ],
            "max_tokens": 8192,
            "max_completion_tokens": 8192,
        }
        snapshot = copy.deepcopy(body)

        fitted, meta = tool_opt.fit_request_to_context(
            body,
            max_context=32768,
            min_completion=1024,
            safety_margin=512,
        )

        # Input body is strictly unmutated
        assert body == snapshot
        assert meta["compacted_tool_msgs"] == 0
        expected_cap = 32768 - meta["est_prompt"] - 512
        assert expected_cap >= 1024
        assert fitted["max_tokens"] == expected_cap
        assert fitted["max_completion_tokens"] == expected_cap
        assert meta["adjusted_max_tokens"] == expected_cap
        assert meta["est_prompt"] + fitted["max_tokens"] + 512 <= 32768

    def test_fit_request_respects_small_explicit_max_tokens_when_plenty_of_room(self):
        body = {
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": 256,
        }
        fitted, meta = tool_opt.fit_request_to_context(body, max_context=32768, min_completion=1024)
        assert fitted["max_tokens"] == 256
        assert meta["adjusted_max_tokens"] == 256

    def test_fit_request_compacts_old_tool_messages_and_preserves_recent_turns(self):
        sys_content = "SYSTEM_PROMPT_" + ("S" * 2000)
        old_tool_1 = "HEAD1_" + ("1" * 4000) + "_TAIL1"
        old_tool_short = "SHORT_TOOL_" + ("s" * 500)  # <= 1200 chars -> untouched
        old_tool_2 = "HEAD2_" + ("2" * 5000) + "_TAIL2"
        recent_tool_1 = "RECENT1_" + ("R" * 3000) + "_END1"
        recent_tool_2 = "RECENT2_" + ("Q" * 3000) + "_END2"
        latest_user = "LATEST_USER_" + ("U" * 2000)

        body = {
            "messages": [
                {"role": "system", "content": sys_content},
                {"role": "tool", "tool_call_id": "t1", "content": old_tool_1},
                {"role": "tool", "tool_call_id": "t2", "content": old_tool_short},
                {"role": "tool", "tool_call_id": "t3", "content": old_tool_2},
                {"role": "tool", "tool_call_id": "t4", "content": recent_tool_1},
                {"role": "tool", "tool_call_id": "t5", "content": recent_tool_2},
                {"role": "user", "content": latest_user},
            ],
            "max_tokens": 4096,
        }
        snapshot = copy.deepcopy(body)
        orig_est = tool_opt.estimate_messages_tokens(body["messages"])

        # Choose max_context tighter than orig_est + 512 + 1024 so compaction triggers
        max_ctx = orig_est + 200
        fitted, meta = tool_opt.fit_request_to_context(
            body,
            max_context=max_ctx,
            min_completion=1024,
            safety_margin=512,
        )

        # Input must remain 100% untouched
        assert body == snapshot

        # Exactly the 2 long old tool outputs should be compacted
        assert meta["compacted_tool_msgs"] == 2
        assert meta["est_prompt"] < orig_est

        fmsgs = fitted["messages"]
        # System prompt untouched
        assert fmsgs[0]["content"] == sys_content
        # Old long tool 1 compacted with head + marker + tail
        assert fmsgs[1]["content"].startswith(old_tool_1[:400])
        assert "[compacted " in fmsgs[1]["content"]
        assert fmsgs[1]["content"].endswith(old_tool_1[-300:])
        # Old short tool untouched
        assert fmsgs[2]["content"] == old_tool_short
        # Old long tool 2 compacted
        assert fmsgs[3]["content"].startswith(old_tool_2[:400])
        assert "[compacted " in fmsgs[3]["content"]
        assert fmsgs[3]["content"].endswith(old_tool_2[-300:])
        # 2 most recent tool messages 100% untouched
        assert fmsgs[4]["content"] == recent_tool_1
        assert fmsgs[5]["content"] == recent_tool_2
        # Latest user message 100% untouched
        assert fmsgs[6]["content"] == latest_user

    def test_fit_request_compacts_multimodal_list_tool_content(self):
        big_text = "A" * 3000
        body = {
            "messages": [
                {"role": "tool", "content": [{"type": "text", "text": big_text}]},
                {"role": "tool", "content": "recent 1"},
                {"role": "tool", "content": "recent 2"},
                {"role": "user", "content": "next"},
            ],
            "max_tokens": 2048,
        }
        snapshot = copy.deepcopy(body)
        fitted, meta = tool_opt.fit_request_to_context(body, max_context=1800, min_completion=1024, safety_margin=512)
        assert body == snapshot
        assert meta["compacted_tool_msgs"] == 1
        assert "[compacted " in fitted["messages"][0]["content"][0]["text"]

    def test_fit_request_omitted_max_tokens_gets_safe_cap(self):
        body = {
            "messages": [{"role": "user", "content": "hello world"}],
        }
        fitted, meta = tool_opt.fit_request_to_context(body, max_context=4096, min_completion=1024, safety_margin=512)
        assert "max_tokens" not in body
        assert fitted["max_tokens"] == 4096 - meta["est_prompt"] - 512
        assert meta["adjusted_max_tokens"] == fitted["max_tokens"]


# ---------------------------------------------------------------------------
# 3. gather_tool_consensus
# ---------------------------------------------------------------------------


class TestGatherToolConsensus:
    def test_early_consensus_cancels_slow_lanes_immediately(self):
        cancelled_lanes: list[int] = []

        async def _run():
            async def fast_lane(idx: int, delay: float, sig: str):
                await asyncio.sleep(delay)
                return {"lane": idx, "valid": True, "sig": sig}

            async def slow_lane(idx: int):
                try:
                    await asyncio.sleep(5.0)
                    return {"lane": idx, "valid": True, "sig": "slow"}
                except asyncio.CancelledError:
                    cancelled_lanes.append(idx)
                    raise

            t0 = time.perf_counter()
            results = await tool_opt.gather_tool_consensus(
                [
                    fast_lane(0, 0.01, "read_file:main.py"),
                    fast_lane(1, 0.02, "read_file:main.py"),
                    slow_lane(2),
                    slow_lane(3),
                ],
                extract_sig=lambda r: (r["valid"], r["sig"]),
                consensus_k=2,
                min_done=3,
                grace_sec=10.0,
            )
            elapsed = time.perf_counter() - t0
            return results, elapsed

        results, elapsed = asyncio.run(_run())
        assert len(results) == 2
        assert {r["lane"] for r in results} == {0, 1}
        assert sorted(cancelled_lanes) == [2, 3]
        assert elapsed < 0.5

    def test_no_consensus_uses_min_done_and_grace_then_cancels_stragglers(self):
        cancelled_lanes: list[int] = []

        async def _run():
            async def lane(idx: int, delay: float, sig: str):
                try:
                    await asyncio.sleep(delay)
                    return {"lane": idx, "valid": True, "sig": sig}
                except asyncio.CancelledError:
                    cancelled_lanes.append(idx)
                    raise

            t0 = time.perf_counter()
            results = await tool_opt.gather_tool_consensus(
                [
                    lane(0, 0.01, "sig_a"),
                    lane(1, 0.02, "sig_b"),
                    lane(2, 0.05, "sig_c"),
                    lane(3, 5.0, "sig_d"),
                ],
                extract_sig=lambda r: (r["valid"], r["sig"]),
                consensus_k=2,
                min_done=2,
                grace_sec=0.12,
            )
            elapsed = time.perf_counter() - t0
            return results, elapsed

        results, elapsed = asyncio.run(_run())
        assert {r["lane"] for r in results} == {0, 1, 2}
        assert cancelled_lanes == [3]
        assert 0.1 <= elapsed < 0.6

    def test_consensus_during_grace_window_exits_early(self):
        cancelled_lanes: list[int] = []

        async def _run():
            async def lane(idx: int, delay: float, sig: str):
                try:
                    await asyncio.sleep(delay)
                    return {"lane": idx, "valid": True, "sig": sig}
                except asyncio.CancelledError:
                    cancelled_lanes.append(idx)
                    raise

            t0 = time.perf_counter()
            results = await tool_opt.gather_tool_consensus(
                [
                    lane(0, 0.01, "sig_a"),
                    lane(1, 0.02, "sig_b"),
                    lane(2, 0.05, "sig_a"),  # Reaches consensus=2 during 10s grace!
                    lane(3, 5.0, "sig_d"),
                ],
                extract_sig=lambda r: (r["valid"], r["sig"]),
                consensus_k=2,
                min_done=2,
                grace_sec=10.0,
            )
            elapsed = time.perf_counter() - t0
            return results, elapsed

        results, elapsed = asyncio.run(_run())
        assert {r["lane"] for r in results} == {0, 1, 2}
        assert cancelled_lanes == [3]
        assert elapsed < 0.5

    def test_invalid_or_empty_signatures_never_trigger_early_consensus(self):
        async def _run():
            async def lane(idx: int, delay: float, valid: bool, sig: str | None):
                await asyncio.sleep(delay)
                return {"lane": idx, "valid": valid, "sig": sig}

            return await tool_opt.gather_tool_consensus(
                [
                    lane(0, 0.01, False, "same_sig"),
                    lane(1, 0.01, False, "same_sig"),
                    lane(2, 0.02, True, None),
                    lane(3, 0.02, True, ""),
                    lane(4, 0.05, True, "real_sig"),
                ],
                extract_sig=lambda r: (r["valid"], r["sig"]),
                consensus_k=2,
                min_done=5,
                grace_sec=1.0,
            )

        results = asyncio.run(_run())
        assert len(results) == 5
        assert any(r["sig"] == "real_sig" for r in results)

    def test_exception_in_one_lane_does_not_break_consensus(self):
        async def _run():
            async def failing():
                await asyncio.sleep(0.01)
                raise RuntimeError("transient lane error")

            async def ok_lane(idx: int, delay: float):
                await asyncio.sleep(delay)
                return {"lane": idx, "sig": "edit:foo.py"}

            return await tool_opt.gather_tool_consensus(
                [failing(), ok_lane(1, 0.02), ok_lane(2, 0.03), ok_lane(3, 5.0)],
                extract_sig=lambda r: (True, r["sig"]),
                consensus_k=2,
                min_done=3,
                grace_sec=5.0,
            )

        results = asyncio.run(_run())
        assert len(results) == 2
        assert {r["lane"] for r in results} == {1, 2}

    def test_empty_coros_returns_empty_list(self):
        assert asyncio.run(tool_opt.gather_tool_consensus([], extract_sig=lambda r: (True, str(r)))) == []


# ---------------------------------------------------------------------------
# 4. concise_continuation_overrides & build_shared_prefix_web_messages
# ---------------------------------------------------------------------------


class TestConciseAndSharedPrefix:
    def test_concise_continuation_overrides_default_and_effort_guards(self, monkeypatch):
        monkeypatch.delenv("APEX_CONCISE_TOOL_CONT", raising=False)
        monkeypatch.delenv("APEX_CONCISE_TOOL_EFFORT", raising=False)

        assert tool_opt.concise_continuation_overrides("clean_tool_continuation:read_file") == {
            "reasoning_effort": "none",
            "thinking_token_budget": 0,
        }
        assert tool_opt.concise_continuation_overrides("clean_tool_continuation", "medium") == {
            "reasoning_effort": "none",
            "thinking_token_budget": 0,
        }
        # Explicit high/xhigh effort must NOT be downgraded
        assert tool_opt.concise_continuation_overrides("clean_tool_continuation:read_file", "high") == {}
        assert tool_opt.concise_continuation_overrides("clean_tool_continuation:read_file", "XHIGH") == {}
        # Non-matching route reason
        assert tool_opt.concise_continuation_overrides("tool_swarm:write_file", "") == {}
        assert tool_opt.concise_continuation_overrides("", "") == {}

    def test_concise_continuation_overrides_env_controls(self, monkeypatch):
        monkeypatch.setenv("APEX_CONCISE_TOOL_CONT", "0")
        assert tool_opt.concise_continuation_overrides("clean_tool_continuation:ls") == {}

        monkeypatch.setenv("APEX_CONCISE_TOOL_CONT", "1")
        monkeypatch.setenv("APEX_CONCISE_TOOL_EFFORT", "minimal")
        assert tool_opt.concise_continuation_overrides("clean_tool_continuation:ls") == {
            "reasoning_effort": "minimal",
            "thinking_token_budget": 64,
        }

        monkeypatch.setenv("APEX_CONCISE_TOOL_EFFORT", "low")
        assert tool_opt.concise_continuation_overrides("clean_tool_continuation:ls") == {
            "reasoning_effort": "low",
            "thinking_token_budget": 256,
        }

        # Invalid env value falls back cleanly to "none"
        monkeypatch.setenv("APEX_CONCISE_TOOL_EFFORT", "bogus")
        assert tool_opt.concise_continuation_overrides("clean_tool_continuation:ls") == {
            "reasoning_effort": "none",
            "thinking_token_budget": 0,
        }

    def test_build_shared_prefix_web_messages_byte_identical_prefix(self):
        sys_contract = "You are a master web engineer. Deliver a single complete HTML5 file."
        user_prompt = "Build an interactive solar system simulation with orbital telemetry."
        blueprint = "1. Canvas2D Kepler solver\n2. HUD panel\n3. Time-warp slider"

        m_a = tool_opt.build_shared_prefix_web_messages(
            sys_contract,
            user_prompt,
            blueprint,
            "Swiss International Typographic Style — crisp grid and hairline rules.",
        )
        m_b = tool_opt.build_shared_prefix_web_messages(
            sys_contract,
            user_prompt,
            blueprint,
            "Aerospace Mission Control — obsidian elevation, amber telemetry.",
        )

        # System messages are 100% byte-identical
        assert m_a[0] == m_b[0] == {"role": "system", "content": sys_contract}

        # User messages share 100% byte-identical prefix up to and including the style marker
        marker = "\n\n[DESIGN SCHOOL DIRECTIVE]\n"
        assert marker in m_a[1]["content"]
        assert marker in m_b[1]["content"]

        prefix_a, suffix_a = m_a[1]["content"].split(marker, 1)
        prefix_b, suffix_b = m_b[1]["content"].split(marker, 1)
        assert prefix_a == prefix_b
        assert prefix_a.encode("utf-8") == prefix_b.encode("utf-8")
        assert prefix_a.startswith(user_prompt)
        assert blueprint in prefix_a
        assert suffix_a.startswith("Swiss International")
        assert suffix_b.startswith("Aerospace Mission Control")
        assert m_a[1]["content"].endswith(suffix_a)
        assert m_b[1]["content"].endswith(suffix_b)

    def test_build_shared_prefix_web_messages_handles_empty_optional_fields(self):
        msgs = tool_opt.build_shared_prefix_web_messages("SYS", "PROMPT", "", "")
        assert msgs == [
            {"role": "system", "content": "SYS"},
            {"role": "user", "content": "PROMPT"},
        ]


def test_esm_module_script_passes_validate_web_artifact():
    from inkling_lab.routing import validate_web_artifact
    esm_html = """<!DOCTYPE html>
<html><head><style>.hidden { display: none !important; }</style></head>
<body><canvas id="c"></canvas>
<script type="module">
import * as THREE from "https://unpkg.com/three@0.160.0/build/three.module.js";
const scene = new THREE.Scene();
export const ready = Boolean(scene);
</script></body></html>"""
    ok, errs, bonus = validate_web_artifact(esm_html, "pagoda.html")
    assert ok is True, f"ESM Three.js HTML should pass! errs={errs}"
    assert errs == []
    assert bonus >= 0.75


def test_concise_continuation_uses_low_effort_when_write_tools_present(monkeypatch):
    from inkling_lab.tool_opt import concise_continuation_overrides
    monkeypatch.delenv("APEX_CONCISE_TOOL_EFFORT", raising=False)
    monkeypatch.delenv("APEX_CONCISE_TOOL_CONT", raising=False)
    ov_ro = concise_continuation_overrides("clean_tool_continuation:read_file", "", has_write_tools=False)
    assert ov_ro["reasoning_effort"] == "none"
    ov_rw = concise_continuation_overrides("clean_tool_continuation:read_file", "", has_write_tools=True)
    assert ov_rw["reasoning_effort"] == "low"
    assert ov_rw["thinking_token_budget"] > 0
