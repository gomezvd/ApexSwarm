"""Comprehensive unit & async tests for `inkling_lab.idea_seed`.

Covers:
  1. `detect_problem_archetype` across all 6 structural archetypes + `sim_verify` aliases.
  2. `build_orthogonal_mechanism_seeds`: deterministic zero-latency seed bank,
     rich invariants & anti-patterns, high pairwise Jaccard orthogonality across every archetype.
  3. `select_orthogonal_seeds`: deduplicating correlated algorithmic clones while keeping
     genuinely orthogonal paradigms.
  4. `generate_multi_family_seeds`: parallel multi-backend execution, correlated-failure
     breaking via Jaccard deduplication + orthogonal bank backfill, and fault tolerance
     against timeouts, exceptions, and malformed non-JSON responses.
  5. `inject_seed_into_solver_prompt` & `assign_seeds_to_lanes`: preserves trailing
     code-only output directives in `Swarm.code` solver prompts.
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab import idea_seed


# ---------------------------------------------------------------------------
# 1. Structural Archetype Detection (All 6 Archetypes)
# ---------------------------------------------------------------------------


def test_detect_problem_archetype_all_six_families() -> None:
    # 1. closed_loop_control (HC1 / HC4 style)
    hc1_prompt = (
        "Implement class `BlindCascadeController` with `step(demand, health)` implementing "
        "a closed-loop feedback loop with hysteresis and adaptive load shedding to prevent "
        "tipping point cascade collapse."
    )
    assert idea_seed.detect_problem_archetype(hc1_prompt) == "closed_loop_control"

    hc4_prompt = (
        "Build an online early-warning drift detector with `observe(metrics)` and `step()` "
        "that detects memory leaks while avoiding false alarms during benign deploy step changes."
    )
    assert idea_seed.detect_problem_archetype(hc4_prompt) == "closed_loop_control"

    # 2. online_pomdp_probe (HC6 style — MUST distinguish from generic closed-loop control!)
    hc6_prompt = (
        "Implement an uncalibrated sensor budgeted POMDP policy with `step()`, `decide()`, "
        "and a strict probe budget. Balance active probing information gain (VOI) against "
        "probe cost using Bayesian posterior updates over sensor sensitivity and specificity."
    )
    assert idea_seed.detect_problem_archetype(hc6_prompt) == "online_pomdp_probe"

    # 3. distributed_consensus (AR1 Raft / HC7 Byzantine BFT style)
    ar1_prompt = (
        "Implement class `RaftNode` handling leader election, request_vote, append_entries, "
        "quorum commits, and network partition healing for a replicated KV store."
    )
    assert idea_seed.detect_problem_archetype(ar1_prompt) == "distributed_consensus"

    hc7_prompt = (
        "Implement a 7-node Byzantine fault-tolerant consensus replica handling prepare, commit, "
        "view-change, quorum certificates (QC), and colluding equivocation attacks."
    )
    assert idea_seed.detect_problem_archetype(hc7_prompt) == "distributed_consensus"

    # 4. stateful_spec_engine (order book / SQL / discrete-event engine)
    sse_prompt = (
        "Implement a deterministic limit order book matching engine and discrete-event "
        "scheduler supporting cancellations, FIFO price-time priority, and state-machine transitions."
    )
    assert idea_seed.detect_problem_archetype(sse_prompt) == "stateful_spec_engine"

    sql_prompt = (
        "Implement a transactional SQL engine with a parser producing an AST, query planner, "
        "and MVCC commit/rollback isolation semantics."
    )
    assert idea_seed.detect_problem_archetype(sql_prompt) == "stateful_spec_engine"

    # 5. combinatorial_algo (competitive graph / DP / flow)
    comb_prompt = (
        "Given a weighted directed graph with 1 <= N <= 10^5 vertices and edges, compute the "
        "minimum-cost shortest path using Dijkstra and bitmask dynamic programming modulo 10^9 + 7."
    )
    assert idea_seed.detect_problem_archetype(comb_prompt) == "combinatorial_algo"

    # 6. standard (general utility)
    std_prompt = "Write a Python function `slugify(text: str) -> str` converting titles into ASCII URL slugs."
    assert idea_seed.detect_problem_archetype(std_prompt) == "standard"


def test_archetype_aliases_from_sim_verify_work_seamlessly() -> None:
    seeds_dc = idea_seed.build_orthogonal_mechanism_seeds("Consensus task", "distributed_protocol", n_seeds=3)
    assert len(seeds_dc) == 3
    assert all(s.archetype == "distributed_consensus" for s in seeds_dc)

    seeds_clc = idea_seed.build_orthogonal_mechanism_seeds("Throttle task", "closed_loop_controller", n_seeds=3)
    assert all(s.archetype == "closed_loop_control" for s in seeds_clc)

    seeds_sse = idea_seed.build_orthogonal_mechanism_seeds("Sim task", "stateful_simulation", n_seeds=3)
    assert all(s.archetype == "stateful_spec_engine" for s in seeds_sse)

    seeds_std = idea_seed.build_orthogonal_mechanism_seeds("Simple task", "general", n_seeds=3)
    assert all(s.archetype == "standard" for s in seeds_std)


# ---------------------------------------------------------------------------
# 2. Deterministic Zero-Latency Orthogonal Seed Bank
# ---------------------------------------------------------------------------


def test_deterministic_seed_bank_orthogonality_and_zero_latency() -> None:
    t0 = time.perf_counter()
    for arch in idea_seed.ProblemArchetype:
        seeds = idea_seed.build_orthogonal_mechanism_seeds(
            f"Solve a {arch.value} problem thoroughly.", arch, n_seeds=3
        )
        assert len(seeds) == 3
        # Unique IDs and paradigm names
        assert len({s.seed_id for s in seeds}) == 3
        assert len({s.paradigm_name for s in seeds}) == 3
        for s in seeds:
            assert s.archetype == arch.value
            assert s.core_mechanism.strip()
            assert len(s.invariants) >= 2
            assert len(s.anti_patterns) >= 1
            assert s.source == "deterministic_bank"
            d = s.to_dict()
            assert d["seed_id"] == s.seed_id
        # High structural orthogonality across all pairs in the bank
        min_orth = idea_seed.pairwise_orthogonality(seeds)
        assert min_orth >= 0.65, f"Archetype {arch.value} seeds not orthogonal enough: {min_orth}"

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 250.0

    # Edge counts
    assert idea_seed.build_orthogonal_mechanism_seeds("test", "standard", n_seeds=0) == []
    assert len(idea_seed.build_orthogonal_mechanism_seeds("test", "standard", n_seeds=1)) == 1
    assert len(idea_seed.build_orthogonal_mechanism_seeds("test", "standard", n_seeds=4)) == 4


def test_select_orthogonal_seeds_deduplicates_correlated_clones() -> None:
    # 3 correlated variants of the exact same EMA-throttling algorithm
    ema_1 = idea_seed.MechanismSeed(
        seed_id="ema_1",
        archetype="closed_loop_control",
        paradigm_name="EMA Capacity Throttle",
        core_mechanism="Compute exponential moving average ema of served throughput and throttle cap linearly.",
        invariants=("Keep throttle bounded.",),
        anti_patterns=(),
    )
    ema_2 = idea_seed.MechanismSeed(
        seed_id="ema_2",
        archetype="closed_loop_control",
        paradigm_name="Adaptive EMA Capacity Throttle",
        core_mechanism="Compute exponential moving average ema of served throughput and throttle cap aggressively.",
        invariants=("Keep throttle bounded.",),
        anti_patterns=(),
    )
    ema_3 = idea_seed.MechanismSeed(
        seed_id="ema_3",
        archetype="closed_loop_control",
        paradigm_name="Smoothed EMA Capacity Throttle",
        core_mechanism="Compute exponential moving average ema of served throughput and throttle cap smoothly.",
        invariants=("Keep throttle bounded.",),
        anti_patterns=(),
    )
    # 2 genuinely distinct paradigms
    hyst = idea_seed.MechanismSeed(
        seed_id="hyst_fsm",
        archetype="closed_loop_control",
        paradigm_name="Hysteresis Regime State Machine",
        core_mechanism="Use asymmetric deadband enter/exit bands with persistence cooldown counters and AIMD recovery.",
        invariants=("Zero chatter under noise.",),
        anti_patterns=(),
    )
    cusum = idea_seed.MechanismSeed(
        seed_id="cusum_mad",
        archetype="closed_loop_control",
        paradigm_name="Robust Median-MAD CUSUM Change-Point Detector",
        core_mechanism="Normalize residuals via rolling median and MAD with deploy re-baselining and Page-Hinkley accumulator.",
        invariants=("Zero false alarms on step shifts.",),
        anti_patterns=(),
    )

    picked = idea_seed.select_orthogonal_seeds(
        [ema_1, ema_2, ema_3, hyst, cusum], n_seeds=3, max_jaccard=0.45
    )
    picked_ids = {s.seed_id for s in picked}
    assert len(picked) == 3
    # At most 1 EMA clone survives; both orthogonal paradigms MUST be selected!
    assert len(picked_ids & {"ema_1", "ema_2", "ema_3"}) == 1
    assert {"hyst_fsm", "cusum_mad"}.issubset(picked_ids)
    assert idea_seed.pairwise_orthogonality(picked) >= 0.55


# ---------------------------------------------------------------------------
# 3. Async Multi-Family Parallel Hypothesis Generation
# ---------------------------------------------------------------------------


def test_generate_multi_family_seeds_runs_in_parallel_and_preserves_distinct_ideas() -> None:
    async def _primary(p: str) -> str:
        await asyncio.sleep(0.08)
        return json.dumps(
            {
                "paradigm_name": "Kalman Health Observer + Feedforward Control",
                "core_mechanism": "Estimate exogenous plant latency independently using Kalman gain updates and feedforward allocation.",
                "invariants": ["Never couple actuator clipping into baseline estimation."],
                "anti_patterns": ["Self-referential EMA collapse."],
            }
        )

    async def _specialist(p: str) -> str:
        await asyncio.sleep(0.08)
        return "```json\n" + json.dumps(
            {
                "paradigm_name": "Hysteresis AIMD Deadband Regime Machine",
                "core_mechanism": "Switch nominal/caution/shed modes using asymmetric deadband counters and additive ramp recovery.",
                "invariants": ["Single-tick spike cannot trip shed mode."],
                "anti_patterns": ["Symmetric bang-bang oscillation."],
            }
        ) + "\n```"

    async def _fast(p: str) -> str:
        await asyncio.sleep(0.08)
        return json.dumps(
            {
                "paradigm_name": "Robust Median-MAD Page-Hinkley Drift Isolator",
                "core_mechanism": "Track trimmed median residuals with deploy step rebaselining and one-sided CUSUM drift accumulation.",
                "invariants": ["Zero false alarms on benign step shifts."],
                "anti_patterns": ["Raw unnormalized variance thresholds."],
            }
        )

    t0 = time.monotonic()
    seeds = asyncio.run(
        idea_seed.generate_multi_family_seeds(
            "Implement a closed-loop adaptive tipping-point throttle with hysteresis.",
            backend_callables={"primary": _primary, "specialist": _specialist, "fast": _fast},
            n_seeds=3,
            max_jaccard=0.45,
        )
    )
    elapsed = time.monotonic() - t0

    # Concurrent execution (3 x 0.08s parallel -> well under 0.22s serial bound)
    assert elapsed < 0.22
    assert len(seeds) == 3
    assert {s.source for s in seeds} == {"llm:primary", "llm:specialist", "llm:fast"}
    assert idea_seed.pairwise_orthogonality(seeds) >= 0.55


def test_generate_multi_family_seeds_breaks_correlated_llm_clones_via_bank_backfill() -> None:
    same_json = json.dumps(
        {
            "paradigm_name": "Greedy Beta-Bernoulli Sensor Filter",
            "core_mechanism": "Estimate sensor sensitivity specificity via Beta counts and skip probes below epsilon threshold.",
            "invariants": ["Track Beta counts per sensor."],
            "anti_patterns": ["Overspending budget."],
        }
    )

    async def _clone_a(_p: str) -> str:
        return same_json

    async def _clone_b(_p: str) -> str:
        return same_json.replace("Greedy", "Standard")

    async def _clone_c(_p: str) -> str:
        return same_json.replace("Greedy", "Simple")

    seeds = asyncio.run(
        idea_seed.generate_multi_family_seeds(
            "Implement an uncalibrated sensor budgeted POMDP active probing policy.",
            backend_callables={"fam_a": _clone_a, "fam_b": _clone_b, "fam_c": _clone_c},
            n_seeds=3,
            max_jaccard=0.45,
            fallback_to_bank=True,
        )
    )

    assert len(seeds) == 3
    llm_count = sum(1 for s in seeds if s.source.startswith("llm:"))
    bank_count = sum(1 for s in seeds if s.source == "deterministic_bank")
    # Correlated duplicates collapsed to 1 LLM seed + 2 orthogonal bank seeds!
    assert llm_count == 1
    assert bank_count == 2
    assert idea_seed.pairwise_orthogonality(seeds) >= 0.55


def test_generate_multi_family_seeds_fault_tolerant_and_empty_fast_path() -> None:
    async def _boom(_p: str) -> str:
        raise RuntimeError("backend offline")

    async def _hang(_p: str) -> str:
        await asyncio.sleep(2.0)
        return "{}"

    async def _plain_text(_p: str) -> str:
        return "Pacemaker Chained QC Engine\nSeparate locked-value quorum safety from exponential backoff pacemaker liveness."

    seeds = asyncio.run(
        idea_seed.generate_multi_family_seeds(
            "Implement a Byzantine fault-tolerant consensus protocol with view-change and quorum certificates.",
            backend_callables={"broken": _boom, "hung": _hang, "prose": _plain_text},
            n_seeds=3,
            timeout_s=0.10,
            fallback_to_bank=True,
        )
    )
    assert len(seeds) == 3
    assert any(s.source == "llm:prose" for s in seeds)
    assert sum(1 for s in seeds if s.source == "deterministic_bank") == 2

    # Zero-backend fast path returns deterministic bank immediately
    fast_seeds = asyncio.run(
        idea_seed.generate_multi_family_seeds("Simple task", backend_callables=None, n_seeds=3)
    )
    assert len(fast_seeds) == 3
    assert all(s.source == "deterministic_bank" for s in fast_seeds)


# ---------------------------------------------------------------------------
# 4. Solver Prompt Injection & Lane Assignment
# ---------------------------------------------------------------------------


def test_inject_seed_preserves_trailing_output_format_instructions() -> None:
    seeds = idea_seed.build_orthogonal_mechanism_seeds(
        "Implement class RaftNode with leader election and quorum commits.",
        "distributed_consensus",
        n_seeds=3,
    )
    seed = seeds[0]

    # Case 1: Swarm.code Direct Deep Wave prompt ending in "Output ONLY..."
    ddw_prompt = (
        "Implement the complete requested solution cleanly and thoroughly using ONLY standard "
        "pure-Python deterministic modules.\n"
        "Optimize the exact objective, constraints, and safety criteria specified in <problem>.\n"
        "Output ONLY the final executable code."
    )
    injected = idea_seed.inject_seed_into_solver_prompt(ddw_prompt, seed)
    assert f'id="{seed.seed_id}"' in injected
    assert seed.paradigm_name in injected
    assert seed.core_mechanism in injected
    assert injected.rstrip().endswith("Output ONLY the final executable code.")
    assert "Optimize the exact objective" in injected

    # Case 2: Swarm.code PlanSearch prompt with "Deliver only the final source."
    ps_prompt = (
        "Implement the requested solution. Keep the code concise, clean, and complete.\n"
        "Deliver only the final source.\n"
        "Plan: Track term and votes carefully.\n"
        "Check: edge cases and partitions"
    )
    injected_ps = idea_seed.inject_seed_into_solver_prompt(ps_prompt, seed)
    assert "<mechanism_seed" in injected_ps
    assert "Deliver only the final source." in injected_ps
    assert "Plan: Track term and votes carefully." in injected_ps
    # Seed inserted cleanly before trailing directive block
    assert injected_ps.index("</mechanism_seed>") < injected_ps.index("Deliver only the final source.")

    # Case 3: None seed and empty base prompt
    assert idea_seed.inject_seed_into_solver_prompt(ddw_prompt, None) == ddw_prompt
    assert "<mechanism_seed" in idea_seed.inject_seed_into_solver_prompt("", seed)

    # Case 4: Round-robin lane assignment
    assigned = idea_seed.assign_seeds_to_lanes(5, seeds)
    assert [s.seed_id for s in assigned] == [
        seeds[0].seed_id,
        seeds[1].seed_id,
        seeds[2].seed_id,
        seeds[0].seed_id,
        seeds[1].seed_id,
    ]
