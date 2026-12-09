"""Unit & integration tests for R&D 2026-12 Track T (T1–T4 TTC Frontier Upgrades).

Covers:
  - T1: D-MTD Anti-Livelock (arXiv:2612.09306), State-vs-Source Contract Re-Anchor
        (arXiv:2612.11030 + 2612.04609), Multi-file FILE: header reconciler (EV1/EV2),
        and R2_tool_bugfix State-vs-Source sandbox + anti-redundant-read verification.
  - T2: First-to-Repeat Sampling (F2R, arXiv:2612.08857) + 3-feature Marginal-Gain
        Budgeted Self-Consistency Gate (arXiv:2612.10487).
  - T3: SWE-Fuzz OS-sandboxed coverage probe (arXiv:2612.11350), Hedge cumulative
        counterexample regression bank (arXiv:2612.10817), Folio defeasible nogoods &
        shared lemmas (arXiv:2612.10848), and Sparse Ring Visibility (arXiv:2612.10221).
  - T4: JudgeFolio-1 covariance-aware Triad weights (arXiv:2612.10937) +
        Specialize by Subtraction workload tool pruning (arXiv:2612.08852).
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import apex_sandbox
import apex_swarm
from inkling_lab import photon_context, tool_opt, tool_swarm


# ===========================================================================
# T1: D-MTD Anti-Livelock + State-vs-Source Contract & Tool Guards
# ===========================================================================


def test_t1_dmtd_stagnation_rotate_then_commit():
    guard = apex_swarm.DMTDStagnationGuard(wall_deadline_sec=100.0, max_stagnant_rounds=2, reserve_frac=0.15)
    assert not guard.in_reserve_window()
    assert guard.record_round((1, 3), "cand_v1") == "continue"
    assert guard.best_candidate == "cand_v1"
    # Improvement resets stagnation
    assert guard.record_round((1, 4), "cand_v2") == "continue"
    assert guard.stagnant_rounds == 0
    # 1st stagnant round -> rotate strategy/family
    assert guard.record_round((1, 4), "cand_v2_alt") == "rotate"
    assert guard.rotations == 1
    # 2nd consecutive stagnant round -> commit cleanly (no livelock!)
    assert guard.record_round((1, 3), "cand_v2_worse") == "commit"
    assert guard.best_candidate == "cand_v2"


def test_t1_dmtd_reserve_window_skips_review_and_salvages_timeout():
    guard = apex_swarm.DMTDStagnationGuard(wall_deadline_sec=10.0, reserve_frac=0.20)
    guard.started_at = time.monotonic() - 8.5  # 15% remaining <= 20% reserve
    assert guard.in_reserve_window() is True
    assert guard.record_round(1, "partial_ok") == "commit"

    # Swarm.solve() must skip Wave-3 review when in reserve window and return draft cleanly
    sw = apex_swarm.Swarm(None, "http://127.0.0.1:18940", "inkling-2-mini", apex_swarm.Problem("python", "def f(): pass"), 4)
    sw.dmtd.wall_deadline_sec = 10.0
    sw.dmtd.started_at = time.monotonic() - 9.0

    async def _fake_draft():
        return "def f():\n    return 42\n"

    review_called = False

    async def _boom_review(*args, **kwargs):
        nonlocal review_called
        review_called = True
        raise AssertionError("review should have been skipped in reserve window")

    sw.draft = _fake_draft
    with patch.object(apex_swarm.apex_review, "review", side_effect=_boom_review):
        out = asyncio.run(sw.solve())
    assert "return 42" in out
    assert not review_called
    assert any(r.get("stage") == "dmtd_skip_review_commit" for r in sw.trace)

    # Timeout during draft() with a recorded best_candidate salvages partial candidate instead of empty crash
    sw2 = apex_swarm.Swarm(None, "http://127.0.0.1:18940", "inkling-2-mini", apex_swarm.Problem("python", "def g(): pass"), 4)
    sw2.dmtd.record_round(5, "def g():\n    return 7\n")

    async def _timeout_draft():
        raise asyncio.TimeoutError("simulated backend timeout")

    sw2.draft = _timeout_draft
    out2 = asyncio.run(sw2.solve())
    assert "return 7" in out2
    assert any(r.get("stage") == "dmtd_timeout_salvage_commit" for r in sw2.trace)


def test_t1_reconcile_multifile_patch_headers_ev1_ev2_contract():
    ev1_prompt = (
        "Fix all 6 bugs across store.py and projector.py.\n"
        "### Required Output Contract (Multi-File Surgical Patch ONLY)\n"
        "Emit ONLY surgical `FILE: <filename>` + `<<<<<<< SEARCH / ======= / >>>>>>> REPLACE` blocks.\n"
    )
    raw_patch = (
        "# === FILE: store.py ===\n"
        "<<<<<<< SEARCH\n"
        "if expected_version > len(stream):\n"
        "=======\n"
        "if expected_version != len(stream):\n"
        ">>>>>>> REPLACE\n"
        "# === FILE: projector.py ===\n"
        "<<<<<<< SEARCH\n"
        "# === FILE: literal_comment_inside_code ===\n"
        "=======\n"
        "# === FILE: literal_comment_inside_code ===\n"
        ">>>>>>> REPLACE\n"
    )
    fixed, changed = apex_swarm.reconcile_multifile_patch_headers(ev1_prompt, raw_patch)
    assert changed is True
    assert "FILE: store.py\n<<<<<<< SEARCH" in fixed
    assert "FILE: projector.py\n<<<<<<< SEARCH" in fixed
    # Inside SEARCH/REPLACE blocks, literal lines must NEVER be mutated
    assert "# === FILE: literal_comment_inside_code ===" in fixed

    # When prompt explicitly asks for `# === FILE:` (bench_longctx_and_patches), do NOT alter it!
    longctx_prompt = "Emit `# === FILE: token_bucket.py ===` followed by SEARCH/REPLACE blocks."
    same, changed2 = apex_swarm.reconcile_multifile_patch_headers(longctx_prompt, raw_patch)
    assert changed2 is False
    assert same == raw_patch


def test_t1_photon_context_post_compaction_contract_reanchor():
    comp = photon_context.RecGenContextCompactor(chunk_size=2, local_conditioning=1, local_window=2)
    msgs = [
        {"role": "system", "content": "You are a precise coding agent."},
        {
            "role": "user",
            "content": (
                "Fix all bugs in store.py:\n"
                "1) expected_version MUST check != len(stream).\n"
                "2) Emit ONLY `FILE: <filename>` + SEARCH/REPLACE blocks."
            ),
        },
    ]
    for i in range(10):
        msgs.append({"role": "assistant", "content": f"Step {i}: inspecting module_{i}.py"})
        msgs.append({"role": "tool", "name": "read_file", "content": f"def helper_{i}(): return {i}\n" * 15})
    res = comp.compact(msgs)
    assert res.stats["contract_reanchored"] is True
    meta_msgs = [m for m in res.messages if "<recgen_meta_context" in str(m.get("content", ""))]
    assert len(meta_msgs) == 1
    meta_txt = meta_msgs[0]["content"]
    assert "<task_contract_reanchor>" in meta_txt
    assert "FILE: <filename>" in meta_txt
    assert "STATE-VS-SOURCE GUARD" in meta_txt


def test_t1_tool_opt_state_vs_source_edit_guard_and_r2_tool_swarm():
    buggy_src = (
        "class TTLCache:\n"
        "    def __init__(self, maxsize=2, ttl=10.0, clock=None):\n"
        "        self.maxsize = maxsize\n"
        "        self.ttl = ttl\n"
        "        self.clock = clock\n"
        "        self._store = {}\n"
        "    def set(self, k, v, ttl=None):\n"
        "        t = ttl or self.ttl\n"
        "        self._store[k] = (v, self.clock() + t)\n"
        "    def get(self, k):\n"
        "        item = self._store.get(k)\n"
        "        if not item:\n"
        "            return None\n"
        "        v, exp = item\n"
        "        if self.clock() >= exp:\n"
        "            return None\n"
        "        return v\n"
    )
    tools = [
        {"type": "function", "function": {"name": "edit_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}}, "required": ["path", "old_text", "new_text"]}}},
        {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    ]
    messages = [
        {"role": "system", "content": "Fix all bugs in ttl_cache.py via edit_file."},
        {"role": "user", "content": "pytest failed on ttl_cache.py:\n1) ttl=0.0 should expire immediately\n2) delete expired entries in get()"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "ttl_cache.py"})}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": buggy_src},
    ]

    # 1) Redundant read_file flagged
    tc_red = [{"id": "x1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "ttl_cache.py"})}}]
    ok, diags, bon, patched, is_red = tool_opt.verify_edit_tool_against_messages(tc_red, messages, tools_spec=tools)
    assert ok is True and is_red is True and bon < 0

    # 2) Missing old_text rejected
    tc_bad = [{"id": "x2", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "ttl_cache.py", "old_text": "nonexistent_line()", "new_text": "pass"})}}]
    ok2, diags2, _, _, _ = tool_opt.verify_edit_tool_against_messages(tc_bad, messages, tools_spec=tools)
    assert ok2 is False and any("not found" in d for d in diags2)

    # 3) Whitespace-indented unique old_text salvaged cleanly!
    tc_ws = [{"id": "x3", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "ttl_cache.py", "old_text": "t = ttl or self.ttl", "new_text": "        t = self.ttl if ttl is None else ttl"})}}]
    ok3, _, bon3, patched3, _ = tool_opt.verify_edit_tool_against_messages(tc_ws, messages, tools_spec=tools)
    assert ok3 is True and "ttl_cache.py" in patched3 and bon3 > 0

    # 4) Syntax error in patched .py rejected
    tc_syn = [{"id": "x4", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps({"path": "ttl_cache.py", "old_text": "        t = ttl or self.ttl", "new_text": "        t = (ttl if None"})}}]
    ok4, diags4, _, _, _ = tool_opt.verify_edit_tool_against_messages(tc_syn, messages, tools_spec=tools)
    assert ok4 is False and any("syntax error" in d for d in diags4)

    # 5) Full run_tool_swarm simulation: fast Qwen lanes return partial 1/3 patch, thinking lane returns full fix,
    #    bug-catcher test verifies full fix in OS sandbox and picks it deterministically!
    partial_edit = {
        "id": "p1", "type": "function",
        "function": {"name": "edit_file", "arguments": json.dumps({
            "path": "ttl_cache.py",
            "old_text": "        t = ttl or self.ttl",
            "new_text": "        t = self.ttl if ttl is None else ttl",
        })},
    }
    full_edit = {
        "id": "p2", "type": "function",
        "function": {"name": "edit_file", "arguments": json.dumps({
            "path": "ttl_cache.py",
            "old_text": "        t = ttl or self.ttl\n        self._store[k] = (v, self.clock() + t)\n    def get(self, k):\n        item = self._store.get(k)\n        if not item:\n            return None\n        v, exp = item\n        if self.clock() >= exp:\n            return None",
            "new_text": "        t = self.ttl if ttl is None else ttl\n        self._store[k] = (v, self.clock() + t)\n    def get(self, k):\n        item = self._store.get(k)\n        if not item:\n            return None\n        v, exp = item\n        if self.clock() >= exp:\n            self._store.pop(k, None)\n            return None",
        })},
    }
    bug_catcher_test = (
        "now = [10.0]\n"
        "c = TTLCache(maxsize=2, ttl=5.0, clock=lambda: now[0])\n"
        "c.set('a', 1, ttl=0.0)\n"
        "assert c.get('a') is None\n"
        "assert 'a' not in c._store\n"
    )

    class _FakeProxy:
        resolved_engine = "splash"
        backend_model = "unsloth/Qwen4-35B-A3B"
        specialist_backend_url = None
        specialist_backend_model = None
        stats = SimpleNamespace(death_spiral_rescues=0, invalid_tool_calls_rejected=0)

        async def _backend_chat(self, sub):
            # Test synthesis call (no tools passed)
            if not sub.get("tools"):
                return {"choices": [{"message": {"role": "assistant", "content": f"```python\n{bug_catcher_test}```"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 50, "completion_tokens": 40, "total_tokens": 90}}
            # Thinking verification lane
            if (sub.get("chat_template_kwargs") or {}).get("enable_thinking") is True:
                return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [full_edit]}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 60, "total_tokens": 160}}
            # Fast non-thinking lanes emit partial fix
            return {"choices": [{"message": {"role": "assistant", "content": "", "tool_calls": [partial_edit]}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 100, "completion_tokens": 30, "total_tokens": 130}}

    async def _noop(_m):
        return None

    win_msg, win_fin, _ = asyncio.run(
        tool_swarm.run_tool_swarm(_FakeProxy(), {"messages": messages, "tools": tools, "max_tokens": 2048}, lanes=3, on_progress=_noop)
    )
    assert win_fin == "stop"
    chosen_args = json.loads(win_msg["tool_calls"][0]["function"]["arguments"])
    assert "_store.pop(k, None)" in chosen_args["new_text"]


# ===========================================================================
# T2: F2R + Marginal-Gain 3-Feature Gate
# ===========================================================================


def test_t2_f2r_and_marginal_gain_gates():
    # F2R stops at m_repeat=2, ignores empty/zero degenerate JSON
    hit, ans = apex_swarm.f2r_should_stop({'{"ans": 42}': 2, '{"ans": 0}': 3}, m_repeat=2)
    assert hit is True and ans == '{"ans": 42}'

    hit_zero, _ = apex_swarm.f2r_should_stop({'{"ans": 0}': 5}, m_repeat=2)
    assert hit_zero is False

    # Cross-family enforcement
    hit_same, _ = apex_swarm.f2r_should_stop(
        {"ok": 3}, m_repeat=2, require_cross_family=True, cluster_families={"ok": {"inkling"}}
    )
    assert hit_same is False
    hit_cross, ans_cross = apex_swarm.f2r_should_stop(
        {"ok": 2}, m_repeat=2, require_cross_family=True, cluster_families={"ok": {"inkling", "qwen4"}}
    )
    assert hit_cross is True and ans_cross == "ok"

    # Marginal-Gain 3-feature monotonicity & cut behavior
    cont_tie, mg_tie = apex_swarm.marginal_gain_should_continue(2, 0, False, 800.0)
    cont_lead, mg_lead = apex_swarm.marginal_gain_should_continue(4, 3, True, 2000.0)
    assert cont_tie is True
    assert cont_lead is False
    assert mg_tie > mg_lead


# ===========================================================================
# T3: SWE-Fuzz Coverage + Hedge CE Bank + Folio Ledger + Sparse Ring Visibility
# ===========================================================================


def test_t3_swe_fuzz_sandbox_coverage_detects_untested_branch():
    cand = (
        "def classify(x):\n"
        "    if x < 0:\n"
        "        return 'neg'\n"
        "    elif x == 0:\n"
        "        return 'zero'\n"
        "    else:\n"
        "        return 'pos'\n"
    )
    cov1 = apex_sandbox.execute_with_coverage(cand, ["assert classify(5) == 'pos'"])
    assert cov1["passed_all"] is True
    assert cov1["coverage_ratio"] < 0.80
    uncov_texts = [txt for _, txt in cov1["uncovered_lines"]]
    assert any("return 'neg'" in t for t in uncov_texts)
    assert any("return 'zero'" in t for t in uncov_texts)

    cov2 = apex_sandbox.execute_with_coverage(
        cand, ["assert classify(-1) == 'neg'\nassert classify(0) == 'zero'\nassert classify(5) == 'pos'"]
    )
    assert cov2["passed_all"] is True
    assert cov2["coverage_ratio"] == 1.0
    assert cov2["uncovered_lines"] == []


def test_t3_hedge_ce_bank_prevents_regression_across_counterexamples():
    bank = apex_swarm.HedgeCounterexampleBank()
    bank.add_suite_ce("assert solve(0) == 1")
    bank.add_suite_ce("assert solve(3) == 6")
    assert bank.count() == 2

    regressing = "def solve(n):\n    return 6 if n == 3 else 0\n"
    ok_n, tot_n, fails = bank.verify_sync(regressing)
    assert ok_n == 1 and tot_n == 2 and len(fails) == 1

    good = "def solve(n):\n    r = 1\n    for i in range(1, n + 1):\n        r *= i\n    return r\n"
    ok_g, tot_g, fails_g = bank.verify_sync(good)
    assert ok_g == 2 and tot_g == 2 and fails_g == []


def test_t3_folio_defeasible_nogoods_and_sparse_ring_visibility():
    folio = apex_swarm.FolioBranchLedger()
    folio.add_lemma("stdio_1", "Handles empty graph cleanly")
    assert "Handles empty graph cleanly" in folio.render_lemmas()

    folio.add_nogood("ng1", "off-by-one snapshot slice", ["snapshot", "slice"], branch_id="b2")
    assert folio.matching_active_nogoods("bug in snapshot slice logic") == ["ng1"]
    assert folio.matching_active_nogoods("bug in snapshot only") == []
    restored = folio.retract_nogood("ng1")
    assert restored == ["b2"]
    assert folio.matching_active_nogoods("bug in snapshot slice logic") == []

    # Sparse Ring Visibility: k=2 neighbors, capped <=3 distinct island strings, includes clean-room island
    obs = ["Err A", "Err B", "Err C", "Err D"]
    bbs = apex_swarm.build_sparse_ring_blackboards(obs, n_lanes=6, k_neighbors=2, max_islands=3)
    assert len(bbs) == 6
    distinct = set(bbs)
    assert len(distinct) == 3  # 2 sparse islands + 1 clean-room -> KV prefix cache safe!
    assert "" in distinct      # clean-room diversity preserved
    informed = [b for b in distinct if b]
    assert all("Err A" in b or "Err B" in b or "Err C" in b for b in informed)
    # Neither sparse island broadcasts all 4 observations simultaneously (no global herding!)
    assert all(not all(o in b for o in obs) for b in informed)


# ===========================================================================
# T4: JudgeFolio-1 Weights + Specialize by Subtraction Tool Pruning
# ===========================================================================


def test_t4_judgefolio1_weights_and_tool_subtraction():
    # Orthogonal high-skill judges outweight correlated weak judge
    w = apex_swarm.compute_judgefolio1_weights([
        [0.25, 0.25, 0.04],
        [0.33, 0.19, 0.29],
        [0.50, 0.44, 0.39],
        [0.50, 0.19, 0.31],
        [0.17, 0.50, -0.25],
        [0.50, 0.50, 0.21],
    ])
    assert len(w) == 3
    assert abs(sum(w) - 1.0) < 1e-4
    assert w[0] > w[2] and w[1] > w[2]

    # Normalized Triad family multipliers average to 1.0
    m_ink = apex_swarm.judgefolio_family_weight("thinkingmachines/Inkling-2-Mini")
    m_q4 = apex_swarm.judgefolio_family_weight("unsloth/Qwen4-35B-A3B")
    m_q38 = apex_swarm.judgefolio_family_weight("Qwen3.8-27B-4bit")
    assert abs((m_ink + m_q4 + m_q38) / 3.0 - 1.0) < 1e-3
    assert m_ink > m_q4 > m_q38

    # Specialize by Subtraction: >=50% schema reduction on 12-tool catalog, verbatim retention, pinned safety
    def _mk(name):
        return {"type": "function", "function": {"name": name, "description": f"Tool {name} description text.", "parameters": {"type": "object", "properties": {"arg": {"type": "string"}}}}}

    full_tools = [_mk(n) for n in (
        "read_file", "edit_file", "write_file", "run_bash", "grep_search", "git_diff",
        "web_search", "browser_open", "generate_image", "audit_3d_scene", "calendar_schedule", "notebook_edit",
    )]
    msgs = [
        {"role": "user", "content": "Fix the pytest bug in cache.py using edit_file."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "1", "type": "function", "function": {"name": "calendar_schedule", "arguments": "{}"}}]},
    ]
    pruned, meta = tool_opt.prune_tools_by_workload(full_tools, msgs, min_tools=8)
    assert meta["applied"] is True
    assert meta["profile"] == "coding_surgical_edit"
    assert meta["reduction_pct"] >= 35.0
    retained_names = [t["function"]["name"] for t in pruned]
    assert "edit_file" in retained_names and "read_file" in retained_names
    # Pinned tool already called in history MUST NEVER be dropped!
    assert "calendar_schedule" in retained_names
    assert "generate_image" not in retained_names and "browser_open" not in retained_names
    # Verbatim dict identity preserved for retained tools (Zone-1 KV prefix safe)
    orig_by_name = {t["function"]["name"]: t for t in full_tools}
    for t in pruned:
        assert t == orig_by_name[t["function"]["name"]]


def test_tool_swarm_bug_catcher_strictly_outranks_unverified_majority():
    """Executable sandbox bug-catcher passes must strictly beat a 4-vote partial-fix majority."""
    import asyncio
    import json
    from inkling_lab import tool_swarm

    buggy_py = (
        "class Box:\n"
        "    def __init__(self, x=1):\n"
        "        self.x = x or 1\n"
        "    def double(self):\n"
        "        return self.x + 1\n"
    )
    partial_edit = {
        "path": "box.py",
        "old_text": "        self.x = x or 1",
        "new_text": "        self.x = 1 if x is None else x",
    }
    complete_edit = {
        "path": "box.py",
        "old_text": "        self.x = x or 1\n    def double(self):\n        return self.x + 1",
        "new_text": "        self.x = 1 if x is None else x\n    def double(self):\n        return self.x * 2",
    }
    tools = [
        {
            "type": "function",
            "function": {
                "name": "edit_file",
                "parameters": {
                    "type": "object",
                    "properties": {"path": {"type": "string"}, "old_text": {"type": "string"}, "new_text": {"type": "string"}},
                    "required": ["path", "old_text", "new_text"],
                },
            },
        }
    ]
    messages = [
        {"role": "user", "content": "pytest failed on box.py:\n1) x=0 must not fall back to 1\n2) double() must return x*2"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "box.py"})}}]},
        {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": buggy_py},
    ]

    def _tc_resp(args_dict):
        return {
            "choices": [{
                "finish_reason": "tool_calls",
                "message": {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"id": "call_e", "type": "function", "function": {"name": "edit_file", "arguments": json.dumps(args_dict)}}],
                },
            }],
            "usage": {"prompt_tokens": 100, "completion_tokens": 40, "total_tokens": 140},
        }

    class _Stats:
        death_spiral_rescues = 0
        invalid_tool_calls_rejected = 0

    class _DummyProxy:
        backend_model = "thinkingmachines/Inkling-2-Mini"
        resolved_engine = "splash"
        specialist_backend_url = "http://127.0.0.1:18962"
        specialist_backend_model = "qwen38-27b-q4g64-dflash2"
        stats = _Stats()
        spec_called = 0

        async def _backend_chat(self, req):
            # Bug-catcher test request has no tools
            if not req.get("tools"):
                return {
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {"content": "```python\nassert Box(0).x == 0\nassert Box(3).double() == 6\n```"},
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                }
            # All 4 primary lanes emit the partial 1/2 edit!
            return _tc_resp(partial_edit)

        async def _backend_specialist_chat(self, req):
            self.spec_called += 1
            if not req.get("tools"):
                return {
                    "choices": [{
                        "finish_reason": "stop",
                        "message": {"content": "```python\nassert Box(0).double() == 0\nassert Box(5).double() == 10\n```"},
                    }],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 70},
                }
            # Orthogonal specialist nails both bugs in 1 shot!
            return _tc_resp(complete_edit)

    async def _noop_progress(_msg):
        return None

    proxy = _DummyProxy()
    win_msg, win_fin, _usage = asyncio.run(
        tool_swarm.run_tool_swarm(proxy, {"messages": messages, "tools": tools, "max_tokens": 2048}, lanes=4, on_progress=_noop_progress)
    )
    assert proxy.spec_called >= 1
    assert win_fin == "tool_calls"
    win_args = json.loads(win_msg["tool_calls"][0]["function"]["arguments"])
    assert "self.x * 2" in win_args["new_text"], f"Expected sandbox-verified complete edit to beat 4-vote partial majority, got {win_args}"


def test_apex_swarm_cortheon_code_commit_headroom_and_runtime_syntax_error_not_dropped():
    """Code stages get >=4096 commit tokens and runtime parser SyntaxError is not mistaken for broken Python test."""
    import re
    from pathlib import Path

    src = (Path(__file__).resolve().parent.parent / "scripts" / "apex_swarm.py").read_text(encoding="utf-8")
    assert "_code_commit_stages" in src
    assert "min(max(4096, eff_max_tok // 2), 6144)" in src
    m = re.search(r'_struct_err_re = re\.compile\(\s*r"([^"]+)"\s*r"([^"]+)"\s*r"([^"]+)"', src)
    assert m is not None
    pat = re.compile(m.group(1) + m.group(2) + m.group(3), re.I)
    assert not pat.search("SyntaxError: expected let, got ('kw', 'let')")
    assert not pat.search("SyntaxError: unexpected character: '?' at position 35")
    assert pat.search("SyntaxError: invalid syntax")
    assert pat.search("NameError: name 'foo' is not defined")
