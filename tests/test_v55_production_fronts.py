"""Regression & real-world tests for ApexSwarm v5.5 production fronts:
  1. Foveated Visual QA default-ON & opt-out
  2. Monolithic State-Machine Component-Swarm Bypass (protocols/controllers)
  3. Formal Numeric & Mathematical Invariants in apex_verify_guards
  4. SimVerify Behavioral Micro-Simulator + Trace Repair + Zero-Token AST Micro-Polish
  5. Multi-File Parallel Code Scaffolding detector + AST/import cross-file audit
  6. MoE-Spec vectorized budgeting + lossless pad64 active-expert preservation (CPU MLX)
"""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from inkling_lab import foveated_qa, parallel_scaffold, sim_verify
import apex_component_swarm
import apex_sandbox
import apex_verify_guards


def test_foveated_qa_defaults_on_with_clean_opt_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("APEX_FOVEATED_QA", raising=False)
    assert foveated_qa.is_foveated_qa_enabled() is True
    monkeypatch.setenv("APEX_FOVEATED_QA", "0")
    assert foveated_qa.is_foveated_qa_enabled() is False


def test_component_swarm_bypasses_monolithic_protocol_and_controller(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APEX_FORCE_COMPONENT_SWARM", "1")
    monkeypatch.delenv("APEX_COMPONENT_SWARM", raising=False)
    monkeypatch.delenv("APEX_COMPONENT_SWARM_BYPASS", raising=False)

    # Real-world stateful distributed consensus node -> MUST bypass multi-slot slicing
    raft_prompt = (
        "Implement class `RaftNode` in Python with methods `on_tick()`, `on_message(msg)`, "
        "`propose(cmd)`, and `snapshot()` handling leader election, append_entries, request_vote, "
        "quorum commits, network partition healing, and term transitions. " * 3
    )
    assert apex_component_swarm.should_use_component_swarm(raft_prompt, "python") is False

    # Real-world adaptive circuit breaker / rate limiter -> MUST bypass multi-slot slicing
    cb_prompt = (
        "Build class `AdaptiveCircuitBreaker` with methods `allow_request()`, `observe(latency_ms, ok)`, "
        "`step(now)`, and `state()` implementing a closed-loop feedback loop with hysteresis, "
        "sliding-window error throttling, backpressure, and automatic cooldown recovery. " * 3
    )
    assert apex_component_swarm.should_use_component_swarm(cb_prompt, "python") is False

    # Genuine multi-subsystem 3-class project -> MUST STILL allow component swarm
    multi_sys_prompt = (
        "Implement a modular SQL engine with three cooperating classes: "
        "class `Lexer` (methods `tokenize()`, `peek()`), "
        "class `Parser` (methods `parse_select()`, `parse_where()`, `parse_expr()`), and "
        "class `QueryExecutor` (methods `execute()`, `scan_table()`, `eval_filter()`). "
        "Ensure the parser, planner, and storage cache support full query execution. " * 3
    )
    assert apex_component_swarm.should_use_component_swarm(multi_sys_prompt, "python") is True


def test_formal_invariants_reject_impossible_and_allow_valid_signed_deltas() -> None:
    # Catches negative variance, out-of-range probability, NaN
    assert apex_verify_guards.check_answer_format_gate("Compute stats", {"p1_variance": -2.0}) != ""
    assert apex_verify_guards.check_answer_format_gate("Estimate risk", {"failure_probability": 1.35}) != ""
    assert apex_verify_guards.check_answer_format_gate("Evaluate latency", {"p95_latency_ms": -5.0}) != ""
    assert apex_verify_guards.check_answer_format_gate("Compute", {"score": float("nan")}) != ""

    # MUST allow valid real-world signed quantities & percentages
    valid_payload = {
        "p1_variance": 0.42,
        "failure_probability": 0.12,
        "accuracy_pct": 94.5,
        "growth_rate": -0.08,
        "sharpe_ratio": 2.35,
        "latency_delta": -14.2,
        "cost_savings": -5.0,
        "profit": -120.0,
    }
    assert apex_verify_guards.check_answer_format_gate("Financial summary", valid_payload) == ""


def test_sim_verify_gate_promotes_and_micro_polishes_real_controller() -> None:
    prompt = (
        "Implement class `AdaptiveThrottle` with `step(load, health)` implementing a closed-loop "
        "feedback loop with hysteresis and adaptive throttling to maintain throughput without collapse."
    )
    broken_cand = (
        "class AdaptiveThrottle:\n"
        "    def __init__(self):\n"
        "        self.cap = 100.0\n"
        "        self.alpha = 0.5\n"
        "    def step(self, load, health):\n"
        "        self.cap = max(10.0, self.cap * 0.5)\n"
        "        return self.cap\n"
    )
    suboptimal_cand = (
        "class AdaptiveThrottle:\n"
        "    def __init__(self):\n"
        "        self.cap = 100.0\n"
        "        self.thresh_high = 0.50\n"
        "    def step(self, load, health):\n"
        "        if health < self.thresh_high:\n"
        "            self.cap = max(20.0, self.cap * 0.8)\n"
        "        else:\n"
        "            self.cap = min(100.0, self.cap + 10.0)\n"
        "        return self.cap\n"
    )
    sim_code = (
        "import json\n"
        "ctrl = AdaptiveThrottle()\n"
        "vals = [ctrl.step(50.0, 0.60) for _ in range(8)]\n"
        "vals2 = [ctrl.step(90.0, 0.30) for _ in range(4)]\n"
        "healthy_mean = sum(vals) / len(vals)\n"
        "stress_end = vals2[-1]\n"
        "hard_ok = healthy_mean > 60.0 and stress_end < 80.0\n"
        "score = max(0.0, min(1.0, (healthy_mean / 100.0) * (1.0 if stress_end < 80.0 else 0.4)))\n"
        "if ctrl.thresh_high > 0.55 if hasattr(ctrl, 'thresh_high') else False:\n"
        "    score = min(1.0, score + 0.05)\n"
        f"print('{sim_verify.SIM_RESULT_SENTINEL}' + json.dumps({{'score': score, 'hard_ok': hard_ok, 'trace': f'healthy={{healthy_mean:.1f}},stress={{stress_end:.1f}}'}}))\n"
    )

    # 1. Sanity gate must accept valid simulator and reject vacuous simulator
    ok, reason = sim_verify.sanity_gate_simulator(sim_code, suboptimal_cand, apex_sandbox.execute)
    assert ok, f"Valid simulator rejected: {reason}"

    vacuous_sim = (
        "import json\n"
        f"print('{sim_verify.SIM_RESULT_SENTINEL}' + json.dumps({{'score': 0.95, 'hard_ok': True, 'trace': ''}}))\n"
    )
    v_ok, v_reason = sim_verify.sanity_gate_simulator(vacuous_sim, suboptimal_cand, apex_sandbox.execute)
    assert not v_ok and "vacuous" in v_reason

    # 2. Full async SimVerifyGate must promote healthy sibling over collapsing candidate
    async def _ask_sim(_p: str, idx: int) -> str:
        return f"```python\n{sim_code}\n```" if idx == 0 else ""

    async def _ask_rep(_p: str) -> str:
        return f"```python\n{suboptimal_cand}\n```"

    async def _static_ok(_src: str) -> bool:
        return True

    outcome = asyncio.run(
        sim_verify.run_sim_verify_gate(
            prompt=prompt,
            candidates=[broken_cand, suboptimal_cand],
            cur_best_idx=0,
            cur_code=broken_cand,
            ask_sim_fn=_ask_sim,
            ask_repair_fn=_ask_rep,
            verify_static_fn=_static_ok,
            executor=apex_sandbox.execute,
        )
    )
    assert outcome.activated is True
    assert outcome.verified_sims == 1
    assert outcome.final_score > outcome.initial_score
    assert outcome.selected_code is not None
    assert outcome.action in ("promoted_sibling", "micro_polished")


def test_parallel_scaffold_detector_strict_scope_and_ast_import_audit() -> None:
    # MUST trigger on explicit 3..6 source-file creation
    good_req = (
        "Create a small Python invoice CLI with 4 files: models.py, store.py, "
        "calculator.py, and cli.py. Support adding invoices, computing totals, and listing."
    )
    spec = parallel_scaffold.detect_multifile_scaffold_request(good_req)
    assert spec is not None
    assert spec.files == ("models.py", "store.py", "calculator.py", "cli.py")
    assert spec.primary_lang == "python"

    # MUST NOT trigger on prose/reports, patches, reviews, or <3 files
    assert parallel_scaffold.detect_multifile_scaffold_request(
        "Write an executive CTO architecture report covering security, cost, latency, and scaling."
    ) is None
    assert parallel_scaffold.detect_multifile_scaffold_request(
        "Apply a unified diff patch to models.py, store.py, and cli.py to fix a bug."
    ) is None
    assert parallel_scaffold.detect_multifile_scaffold_request(
        "Create models.py and cli.py for a tiny script."
    ) is None

    # Deterministic cross-file AST & import audit
    clean_files = {
        "models.py": "from dataclasses import dataclass\n@dataclass\nclass Item:\n    name: str\n    price: float\n",
        "calc.py": "from models import Item\ndef total(items: list[Item]) -> float:\n    return sum(i.price for i in items)\n",
        "cli.py": "from models import Item\nfrom calc import total\ndef main():\n    return total([Item('a', 1.5)])\n",
    }
    assert parallel_scaffold.audit_multifile_ast_and_imports(clean_files) == []

    broken_files = dict(clean_files)
    broken_files["cli.py"] = "from models import MissingSymbol\nfrom calc import total\n"
    issues = parallel_scaffold.audit_multifile_ast_and_imports(broken_files)
    assert len(issues) == 1 and "MissingSymbol" in issues[0]


def test_moespec_cpu_budget_invariant_and_bit_exact_below_threshold() -> None:
    mx = pytest.importorskip("mlx.core")
    import numpy as np
    from inkling_lab import moespec

    mx.set_default_device(mx.cpu)
    rng = np.random.default_rng(123)
    logits = mx.array(rng.standard_normal((1, 24, 128)).astype(np.float32))
    probs = mx.softmax(logits, axis=-1)

    # Budgeted (M=24 >= min_tokens=24): strictly <= 20 unique experts
    idx, w, dummy_e = moespec.apply_moespec_budget(
        probs, probs, top_k=8, budget=20, route_scale=1.0, min_tokens=24
    )
    mx.eval(idx, w, dummy_e)
    uniq = set(np.asarray(idx).reshape(-1).tolist())
    assert len(uniq) <= 20
    assert int(np.asarray(dummy_e)) in uniq
    assert np.allclose(np.asarray(w).sum(axis=-1), 1.0, atol=1e-5)

    # Below threshold (L=4 < 24): bit-exact unbudgeted routing
    p_small = probs[:, :4, :]
    idx_s, w_s, _ = moespec.apply_moespec_budget(
        p_small, p_small, top_k=8, budget=12, route_scale=1.0, min_tokens=24
    )
    idx_u, w_u, _ = moespec.apply_moespec_budget(
        p_small, p_small, top_k=8, budget=0, route_scale=1.0, min_tokens=24
    )
    mx.eval(idx_s, w_s, idx_u, w_u)
    assert np.array_equal(np.asarray(idx_s), np.asarray(idx_u))
    assert np.allclose(np.asarray(w_s), np.asarray(w_u), atol=1e-6)


def test_creative_evolve_default_on_and_strict_domain_scoping(monkeypatch: pytest.MonkeyPatch) -> None:
    from inkling_lab import creative_evolve

    monkeypatch.delenv("APEX_CREATIVE_EVOLVE", raising=False)
    assert creative_evolve.is_creative_evolve_enabled() is True
    monkeypatch.setenv("APEX_CREATIVE_EVOLVE", "0")
    assert creative_evolve.is_creative_evolve_enabled() is False

    # Positive: open-ended architecture & strategy (English + Spanish)
    arch_en = (
        "Design a multi-region distributed payment ledger architecture sustaining 50,000 TPS "
        "with p99 latency under 120 ms, zero double-spend under network partition, and GDPR data residency."
    )
    assert creative_evolve.detect_open_ended_creation(arch_en) == creative_evolve.CreationMode.ARCHITECTURE_DESIGN

    strat_es = (
        "Diseña una estrategia de negocio y hoja de ruta a 18 meses para nuestro SaaS B2B con "
        "economía unitaria, nueva estructura de precios, criterios de parada y análisis de runway."
    )
    assert creative_evolve.detect_open_ended_creation(strat_es) == creative_evolve.CreationMode.STRATEGY_ECONOMIC

    # Negative: executable algorithms, HTML5 apps, short Q&A, diffs, JSON-only MUST stay excluded!
    algo_py = (
        "Invent and implement a novel Python class NoveltyCache(capacity) with O(log C) eviction "
        "that resists spam streams while keeping rare keys under memory limits."
    )
    assert creative_evolve.detect_open_ended_creation(algo_py) == creative_evolve.CreationMode.NONE

    html_app = (
        "Write a single-file HTML5 Canvas interactive 2D acoustic wave simulator with presets, "
        "controls, and real-time visualization."
    )
    assert creative_evolve.detect_open_ended_creation(html_app) == creative_evolve.CreationMode.NONE
    assert creative_evolve.detect_open_ended_creation("What is the CAP theorem?") == creative_evolve.CreationMode.NONE
    assert creative_evolve.detect_open_ended_creation("Apply a unified diff to architecture.py for multi-region failover.") == creative_evolve.CreationMode.NONE


def test_creative_evolve_pipeline_crossover_and_strict_monotonic_ratchet() -> None:
    from inkling_lab import creative_evolve

    prompt = (
        "Design a multi-region active-active ledger architecture supporting 50,000 TPS, "
        "p99 < 120 ms, explicit failover under network partition, and bounded monthly infrastructure cost."
    )

    async def _fast_chat(pl: dict) -> dict:
        user_txt = pl["messages"][-1]["content"]
        if "standalone Python 3 script" in user_txt:
            code = "```python\nprint('TPS_PER_SHARD=1000', 'SHARDS_NEEDED=50')\n```"
            return {"choices": [{"message": {"content": code}}], "usage": {"prompt_tokens": 50, "completion_tokens": 30, "total_tokens": 80}}
        return {
            "choices": [{"message": {"content": "BET A SIMPLE SPINE: Regional single-writer shards with explicit escrow quotas and 50 shards at 1000 TPS each. " * 3}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 90, "total_tokens": 190},
        }

    async def _spec_chat(pl: dict) -> dict:
        sys_txt = pl["messages"][0]["content"]
        user_txt = pl["messages"][-1]["content"]
        if "strict, impartial double-blind technical judge" in sys_txt:
            # Prefer whichever candidate contains GRAFTED_ESCROW_GEN1
            a_part = user_txt.split("=== CANDIDATE A ===")[1].split("=== CANDIDATE B ===")[0]
            winner = "A" if "GRAFTED_ESCROW_GEN1" in a_part else "B"
            sa, sb = (9.2, 6.0) if winner == "A" else (6.0, 9.2)
            return {"choices": [{"message": {"content": f'{{"winner":"{winner}","score_a":{sa},"score_b":{sb},"reason":"stronger mechanism"}}'}}], "usage": {"total_tokens": 60}}
        if "Output ONLY strict, concise JSON" in sys_txt:
            return {
                "choices": [{"message": {"content": '{"best_spine":"B","spine_reason":"strongest consistency","stolen_mechanisms":["Regional escrow reservation quotas from A","Epoch-fenced partition journal from C"],"mandatory_fixes":["Explicit split-brain recovery math","Bounded cross-region reconciliation lag"],"slop_to_ban":["Generic eventual consistency hand-waving"]}'}}],
                "usage": {"total_tokens": 120},
            }
        return {
            "choices": [{"message": {"content": "BET B SYSTEMS SPINE: Deterministic partitioned Raft groups per currency corridor with strict serializability and 50 shards. " * 3}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 95, "total_tokens": 195},
        }

    async def _prim_chat(pl: dict) -> dict:
        sys_txt = pl["messages"][0]["content"]
        if "MECHANISM-LEVEL GENETIC CROSSOVER" in sys_txt:
            return {
                "choices": [{"message": {"content": "GRAFTED_ESCROW_GEN1: Deterministic Raft spine + Regional escrow reservation quotas + Epoch-fenced partition journal verified for 50 shards at 1000 TPS. " * 3}}],
                "usage": {"prompt_tokens": 300, "completion_tokens": 220, "total_tokens": 520},
            }
        return {
            "choices": [{"message": {"content": "BET C CONTRARIAN: Zero-coordination local escrow buckets with epoch-fenced append-only partition journals and bounded reconciliation. " * 3}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 100, "total_tokens": 200},
        }

    # Case 1: Gen 1 wins -> PROMOTE_GEN1 + real sandbox oracle executed
    res = asyncio.run(
        creative_evolve.run_creative_evolution(
            prompt,
            primary_chat=_prim_chat,
            primary_model="primary-m",
            fast_chat=_fast_chat,
            fast_model="fast-m",
            specialist_chat=_spec_chat,
            specialist_model="spec-m",
            sandbox_exec=apex_sandbox.execute,
            serialize_families=False,
        )
    )
    assert res.promoted_gen1 is True
    assert "PROMOTE_GEN1" in res.ratchet_verdict
    assert "GRAFTED_ESCROW_GEN1" in res.final_content
    assert "SHARDS_NEEDED=50" in res.oracle_evidence
    assert res.usage["total_tokens"] > 0

    # Case 2: Regressed Gen 1 -> Strict Monotonic Ratchet MUST keep Spine B!
    async def _regressed_prim(pl: dict) -> dict:
        if "MECHANISM-LEVEL GENETIC CROSSOVER" in pl["messages"][0]["content"]:
            return {"choices": [{"message": {"content": "Generic bland summary without concrete mechanisms or numbers. " * 3}}]}
        return await _prim_chat(pl)

    async def _strict_judge_spec(pl: dict) -> dict:
        if "strict, impartial double-blind technical judge" in pl["messages"][0]["content"]:
            a_part = pl["messages"][-1]["content"].split("=== CANDIDATE A ===")[1].split("=== CANDIDATE B ===")[0]
            winner = "A" if "BET B SYSTEMS SPINE" in a_part else "B"
            sa, sb = (8.8, 4.0) if winner == "A" else (4.0, 8.8)
            return {"choices": [{"message": {"content": f'{{"winner":"{winner}","score_a":{sa},"score_b":{sb},"reason":"spine superior"}}'}}]}
        return await _spec_chat(pl)

    res_rej = asyncio.run(
        creative_evolve.run_creative_evolution(
            prompt,
            primary_chat=_regressed_prim,
            primary_model="primary-m",
            fast_chat=_fast_chat,
            fast_model="fast-m",
            specialist_chat=_strict_judge_spec,
            specialist_model="spec-m",
            sandbox_exec=None,
            serialize_families=True,
        )
    )
    assert res_rej.promoted_gen1 is False
    assert "KEEP_SPINE_B" in res_rej.ratchet_verdict
    assert "BET B SYSTEMS SPINE" in res_rej.final_content
