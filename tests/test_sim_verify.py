"""Comprehensive unit & real-sandbox tests for `inkling_lab.sim_verify`.

Covers:
  1. Backwards compatibility of existing public API & signatures.
  2. Rich Counterexample Diagnostic Engine (`SimCounterexampleTrace`,
     `extract_counterexample_trace`, `format_structured_repair_feedback`):
     - Monotonic decay & floor-pinning (EMA collapse) detection + exact collapse step
     - Zero-action / constant-action deadlock (POMDP zero-probe) detection
     - Distributed consensus invariant violation witnesses (scenario/seed/step/expected vs actual)
     - False-positive storm detection & round-over-round metric/score deltas
     - Round-1 counterexample repair vs Round-2+ structural mechanism-pivot escalation
  3. Multi-Round `run_sim_verify_repair_loop` / `SimVerifyLoop` inside real `apex_sandbox`:
     - Real 3-round repair progression on an EMA-collapse closed-loop controller
     - Real multi-round repair progression on a zero-probe POMDP controller
     - Strict Monotonic Ratchet (rejecting score regression, hard_ok regression, crash, static failure)
     - Stagnation / diminishing-returns early exit (2 consecutive rounds < min_delta)
     - Wall-budget clamping (both deterministic clock & real async timeout)
     - Candidate pool seeding & upgraded `run_sim_verify_gate` end-to-end
"""

from __future__ import annotations

import asyncio
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

import apex_sandbox
from inkling_lab import sim_verify


# ---------------------------------------------------------------------------
# 1. Counterexample Diagnostic Engine Tests
# ---------------------------------------------------------------------------


def test_counterexample_trace_detects_ema_monotonic_decay_and_floor_pinning() -> None:
    res = sim_verify.SimEvalResult(
        ok=True,
        score=0.22,
        hard_ok=False,
        trace=(
            "[burst_step] seed=42 INVARIANT FAIL: healthy world: cap collapsed to floor 20.0 "
            "(goodput=5967, cap_min=20.0, cap_changes=22) cap=[100.0, 72.0, 51.8, 37.3, 26.8, 20.0, 20.0]"
        ),
        error="",
        elapsed_ms=41.0,
        metrics={"goodput": 5967.0, "cap_min": 20.0},
        series={"cap": [100.0, 72.0, 51.8, 37.3, 26.8, 20.0, 20.0]},
    )
    tr = sim_verify.extract_counterexample_trace(
        res, archetype=sim_verify.PromptArchetype.CLOSED_LOOP_CONTROLLER
    )
    assert tr.monotonic_decay_detected is True
    assert tr.floor_pinned is True
    assert "monotonic_collapse_or_floor_pinning" in tr.failure_modes
    assert tr.collapse_step is not None and tr.collapse_step <= 5
    assert tr.metrics["cap_min"] == 20.0
    assert tr.metrics["goodput"] == 5967.0
    assert any(w.seed == 42 and w.scenario == "burst_step" for w in tr.witnesses)

    # Round 1 feedback vs Round 2 structural mechanism-pivot feedback
    fb1 = sim_verify.format_structured_repair_feedback(tr, candidate_code="class C: pass", round_idx=1, pivot_mechanism=False)
    fb2 = sim_verify.format_structured_repair_feedback(tr, candidate_code="class C: pass", round_idx=2, pivot_mechanism=True)
    assert "TARGETED COUNTEREXAMPLE REPAIR" in fb1
    assert "monotonic_decay=True" in fb1
    assert "floor_pinned=True" in fb1
    assert "STRUCTURAL MECHANISM PIVOT" in fb2
    assert "DO NOT merely tweak magic constants" in fb2
    assert "DECOUPLE STATE ESTIMATION FROM CONTROL ACTION" in fb2


def test_counterexample_trace_detects_zero_probe_deadlock_and_deltas() -> None:
    res0 = sim_verify.SimEvalResult(
        ok=True,
        score=0.08,
        hard_ok=False,
        trace="seed=101: deadlock: no terminal action idx=0; probe_gain=0.0 probes=0",
        error="",
        elapsed_ms=30.0,
        metrics={"probe_gain": 0.0, "probes": 0.0},
        series={"probes": [0.0, 0.0, 0.0, 0.0, 0.0]},
    )
    tr0 = sim_verify.extract_counterexample_trace(
        res0, archetype=sim_verify.PromptArchetype.CLOSED_LOOP_CONTROLLER
    )
    assert tr0.zero_action_deadlock is True
    assert tr0.constant_action_detected is True
    assert "zero_action_or_deadlock" in tr0.failure_modes
    assert any(w.seed == 101 for w in tr0.witnesses)

    # Round 1 improves partially -> verify score & metric deltas
    res1 = sim_verify.SimEvalResult(
        ok=True,
        score=0.47,
        hard_ok=True,
        trace="seed=101: probe_gain=158.4 probes=12",
        error="",
        elapsed_ms=28.0,
        metrics={"probe_gain": 158.4, "probes": 12.0},
        series={"probes": [1.0, 0.0, 1.0, 1.0, 0.0]},
    )
    tr1 = sim_verify.extract_counterexample_trace(
        res1, archetype=sim_verify.PromptArchetype.CLOSED_LOOP_CONTROLLER, prev_trace=tr0
    )
    assert tr1.prev_score == pytest.approx(0.08)
    assert tr1.delta_vs_prev == pytest.approx(0.39)
    assert tr1.metric_deltas["probe_gain"] == pytest.approx(158.4)
    assert tr1.metric_deltas["probes"] == pytest.approx(12.0)

    fb = sim_verify.format_structured_repair_feedback(tr1, round_idx=2, pivot_mechanism=True)
    assert "delta=+0.390" in fb
    assert "probe_gain=158.4 (+158.4)" in fb


def test_counterexample_trace_extracts_consensus_witnesses_and_fp_storms() -> None:
    raft_res = sim_verify.SimEvalResult(
        ok=True,
        score=0.10,
        hard_ok=False,
        trace=(
            "S0: Happy: expected 1 leader, got 0 []\n"
            "S1: Crash: no leader after 30 ticks\n"
            "S2: Partition: decided=[None, None, None] expected all REAL_A"
        ),
        error="",
        elapsed_ms=50.0,
    )
    tr_raft = sim_verify.extract_counterexample_trace(
        raft_res, archetype=sim_verify.PromptArchetype.DISTRIBUTED_PROTOCOL
    )
    assert "quorum_or_consensus_violation" in tr_raft.failure_modes
    assert "zero_action_or_deadlock" in tr_raft.failure_modes
    assert tr_raft.collapse_step == 30
    assert any(w.scenario == "S0" and "1 leader" in w.expected and "0 []" in w.actual for w in tr_raft.witnesses)
    fb_raft = sim_verify.format_structured_repair_feedback(tr_raft, round_idx=2, pivot_mechanism=True)
    assert "ENFORCE QUORUM, TERM/VIEW MONOTONICITY" in fb_raft

    fp_res = sim_verify.SimEvalResult(
        ok=True,
        score=0.55,
        hard_ok=False,
        trace="[healthy1] FP at t=36 cause=memory_leak; healthy_fp=4",
        error="",
        elapsed_ms=20.0,
    )
    tr_fp = sim_verify.extract_counterexample_trace(
        fp_res, archetype=sim_verify.PromptArchetype.CLOSED_LOOP_CONTROLLER
    )
    assert "false_positive_storm" in tr_fp.failure_modes
    assert tr_fp.collapse_step == 36
    assert tr_fp.metrics["healthy_fp"] == 4.0
    fb_fp = sim_verify.format_structured_repair_feedback(tr_fp, round_idx=2, pivot_mechanism=True)
    assert "SEPARATE TRANSIENT SHIFTS FROM SUSTAINED DRIFT" in fb_fp


# ---------------------------------------------------------------------------
# 2. Real `apex_sandbox` 3-Round Repair Progression #1: EMA-Collapse Controller
# ---------------------------------------------------------------------------


EMA_SIM_SCRIPT = f"""
import json

# World A: Healthy flat regime (health=1.0, demand=100.0) over 12 ticks
c_healthy = CascadeThrottle()
healthy_caps = []
for t in range(12):
    cap = float(c_healthy.step(demand=100.0, health=1.0))
    healthy_caps.append(round(cap, 2))

# World B: Stress burst (ticks 0..5 health=0.25) then recovery (ticks 6..13 health=1.0)
c_stress = CascadeThrottle()
stress_caps = []
for t in range(14):
    h = 0.25 if t < 6 else 1.0
    cap = float(c_stress.step(demand=100.0, health=h))
    stress_caps.append(round(cap, 2))

healthy_mean = sum(healthy_caps) / len(healthy_caps)
healthy_min = min(healthy_caps)
stress_mid = stress_caps[5]
recovery_end = stress_caps[-1]

healthy_ok = healthy_min >= 75.0 and healthy_mean >= 88.0
stress_ok = stress_mid <= 55.0
recovery_ok = recovery_end >= 85.0
hard_ok = bool(healthy_ok and stress_ok and recovery_ok)

# Smooth normalized score in [0, 1]
s_healthy = min(1.0, max(0.0, (healthy_mean - 20.0) / 80.0))
s_stress = 1.0 if stress_mid <= 50.0 else max(0.0, 1.0 - (stress_mid - 50.0) / 50.0)
s_rec = min(1.0, max(0.0, (recovery_end - 20.0) / 80.0))
score = round(0.45 * s_healthy + 0.25 * s_stress + 0.30 * s_rec, 4)
if not healthy_ok:
    score = min(score, 0.65)

msgs = []
if healthy_min <= 25.0:
    msgs.append(f"[healthy_flat] seed=7 INVARIANT FAIL: cap collapsed to floor {{healthy_min:.1f}}")
elif not healthy_ok:
    msgs.append(f"[healthy_flat] seed=7 expected healthy_mean>=88, got {{healthy_mean:.1f}}")
if not stress_ok:
    msgs.append(f"[stress_burst] seed=7 at step=5 expected stress_mid<=55, got {{stress_mid:.1f}}")
if not recovery_ok:
    msgs.append(f"[recovery] seed=7 at step=13 expected recovery_end>=85, got {{recovery_end:.1f}}")

payload = {{
    "score": score,
    "hard_ok": hard_ok,
    "trace": " | ".join(msgs) if msgs else "all_regimes_ok",
    "metrics": {{
        "healthy_mean": round(healthy_mean, 2),
        "cap_min": round(healthy_min, 2),
        "stress_mid": round(stress_mid, 2),
        "recovery_end": round(recovery_end, 2),
    }},
    "series": {{"cap": healthy_caps}},
}}
print("{sim_verify.SIM_RESULT_SENTINEL}" + json.dumps(payload))
"""

EMA_GEN0_COLLAPSE = """
class CascadeThrottle:
    def __init__(self):
        self.eff_cap = 100.0
        self.cap = 100.0

    def step(self, demand: float, health: float) -> float:
        # Classic HC1 bug: feeds self-throttled output back into EMA baseline!
        served = min(demand, self.cap)
        self.eff_cap = 0.5 * self.eff_cap + 0.5 * served
        self.cap = max(20.0, 0.72 * self.eff_cap)
        return self.cap
"""

EMA_ROUND1_TWEAK = """
class CascadeThrottle:
    def __init__(self):
        self.eff_cap = 100.0
        self.cap = 100.0

    def step(self, demand: float, health: float) -> float:
        # Still coupled to self-throttled output, just raised floor & multiplier
        served = min(demand, self.cap)
        self.eff_cap = 0.7 * self.eff_cap + 0.3 * served
        mult = 0.90 if health > 0.6 else 0.60
        self.cap = max(45.0, mult * self.eff_cap)
        return self.cap
"""

EMA_ROUND2_DECOUPLED = """
class CascadeThrottle:
    def __init__(self):
        self.cap = 100.0
        self.health_ema = 1.0

    def step(self, demand: float, health: float) -> float:
        # Structural pivot: decouple plant health observer from throttled cap!
        # Recovery ramp is still slow (+4/tick), leaving headroom for Round 3 polish.
        self.health_ema = 0.4 * self.health_ema + 0.6 * health
        if self.health_ema < 0.60:
            self.cap = max(35.0, self.cap * 0.80)
        else:
            self.cap = min(100.0, self.cap + 4.0)
        return self.cap
"""

EMA_ROUND3_OPTIMAL = """
class CascadeThrottle:
    def __init__(self):
        self.cap = 100.0
        self.health_ema = 1.0

    def step(self, demand: float, health: float) -> float:
        # Decoupled observer + fast asymmetric recovery
        self.health_ema = 0.3 * self.health_ema + 0.7 * health
        if self.health_ema < 0.60:
            self.cap = max(30.0, self.cap * 0.75)
        else:
            self.cap = min(100.0, self.cap + 15.0)
        return self.cap
"""


def test_real_sandbox_3round_ema_collapse_progression_and_mechanism_pivot() -> None:
    seen_rounds: list[tuple[int, str]] = []

    async def _repair_fn(cur_code: str, diag_prompt: str, round_idx: int) -> str:
        seen_rounds.append((round_idx, diag_prompt))
        if round_idx == 1:
            return f"```python\n{EMA_ROUND1_TWEAK}\n```"
        if round_idx == 2:
            return f"```python\n{EMA_ROUND2_DECOUPLED}\n```"
        return f"```python\n{EMA_ROUND3_OPTIMAL}\n```"

    res = asyncio.run(
        sim_verify.run_sim_verify_repair_loop(
            initial_candidate=EMA_GEN0_COLLAPSE,
            sim_script=EMA_SIM_SCRIPT,
            repair_fn=_repair_fn,
            executor=apex_sandbox.execute,
            max_rounds=3,
            wall_budget_s=30.0,
            target_score=0.98,
            min_delta=0.02,
            archetype=sim_verify.PromptArchetype.CLOSED_LOOP_CONTROLLER,
        )
    )

    # Gen-0 collapsed badly -> 3-round progression climbs monotonically to >= 0.98
    assert res.initial_score < 0.45
    assert res.best_score >= 0.98
    assert res.best_hard_ok is True
    assert res.improved is True
    assert res.rounds_run == 3
    assert res.stop_reason == "target_reached"

    # Verify Round 1 used targeted counterexample repair and Round 2 escalated to structural pivot
    assert len(seen_rounds) == 3
    assert "TARGETED COUNTEREXAMPLE REPAIR" in seen_rounds[0][1]
    assert "monotonic_decay=True" in seen_rounds[0][1]
    assert "STRUCTURAL MECHANISM PIVOT" in seen_rounds[1][1]
    assert "DECOUPLE STATE ESTIMATION FROM CONTROL ACTION" in seen_rounds[1][1]
    assert res.history[0].pivot_mechanism is False
    assert res.history[1].pivot_mechanism is True

    # Strict monotonic ratchet invariant across every round
    for rec in res.history:
        assert rec.best_score_after >= rec.best_score_before
    assert res.history[0].accepted is True
    assert res.history[1].accepted is True
    assert res.history[2].accepted is True


# ---------------------------------------------------------------------------
# 3. Real `apex_sandbox` Multi-Round Repair Progression #2: Zero-Probe POMDP
# ---------------------------------------------------------------------------


POMDP_SIM_SCRIPT = f"""
import json, random

rng = random.Random(2026)
# 24 binary projects; probe costs 1, budget=12; true sensor sensitivity=0.90, fp=0.10
policy = ProbePolicy(budget=12)
probes_series = []
total_probes = 0
correct_with_probes = 0
correct_no_probe = 0

for idx in range(24):
    hidden_good = (idx % 2 == 0)
    # Without probing, prior is 50/50 -> baseline picks True half the time
    if hidden_good:
        correct_no_probe += 1
    did_probe = bool(policy.should_probe(idx))
    probes_series.append(1 if did_probe else 0)
    obs = None
    if did_probe and total_probes < 12:
        total_probes += 1
        p_pos = 0.90 if hidden_good else 0.10
        obs = rng.random() < p_pos
        policy.observe_probe(obs)
    decision = bool(policy.decide(idx, obs))
    if decision == hidden_good:
        correct_with_probes += 1
    policy.observe_outcome(obs, hidden_good)

probe_gain = float(correct_with_probes - correct_no_probe)
# Max meaningful gain on 12 probes over always-True baseline (12/24) is ~5..6 extra correct decisions
score = round(max(0.0, min(1.0, (probe_gain / 5.0) if total_probes > 0 else 0.0)), 4)
hard_ok = bool(total_probes >= 4 and probe_gain >= 4.0)
trace = (
    f"seed=2026: deadlock: 0 probes executed; probe_gain=0.0 probes=0"
    if total_probes == 0
    else f"seed=2026: probes={{total_probes}} probe_gain={{probe_gain:.1f}}"
)
payload = {{
    "score": score,
    "hard_ok": hard_ok,
    "trace": trace,
    "metrics": {{"probes": float(total_probes), "probe_gain": probe_gain}},
    "series": {{"probes": probes_series}},
}}
print("{sim_verify.SIM_RESULT_SENTINEL}" + json.dumps(payload))
"""

POMDP_GEN0_DEADLOCK = """
class ProbePolicy:
    def __init__(self, budget: int):
        self.budget = budget
        self.sens_pos = 2.0
        self.sens_neg = 2.0
        self.fp_pos = 2.0
        self.fp_neg = 2.0

    def should_probe(self, idx: int) -> bool:
        # Classic HC6 symmetric-prior deadlock: a == b == 0.5 -> never probes!
        a = self.sens_pos / (self.sens_pos + self.sens_neg)
        b = self.fp_pos / (self.fp_pos + self.fp_neg)
        if abs(a - b) < 0.05 or self.budget <= 0:
            return False
        return True

    def observe_probe(self, obs: bool) -> None:
        self.budget -= 1

    def decide(self, idx: int, obs) -> bool:
        return True if obs is None else bool(obs)

    def observe_outcome(self, obs, truth: bool) -> None:
        if obs is None:
            return
        if truth:
            if obs: self.sens_pos += 1.0
            else: self.sens_neg += 1.0
        else:
            if obs: self.fp_pos += 1.0
            else: self.fp_neg += 1.0
"""

POMDP_ROUND1_WEAK_PROBE = """
class ProbePolicy:
    def __init__(self, budget: int):
        self.budget = budget
        self.used = 0

    def should_probe(self, idx: int) -> bool:
        return self.used < 3 and self.budget > 0

    def observe_probe(self, obs: bool) -> None:
        self.used += 1
        self.budget -= 1

    def decide(self, idx: int, obs) -> bool:
        return True if obs is None else bool(obs)

    def observe_outcome(self, obs, truth: bool) -> None:
        pass
"""

POMDP_ROUND2_CALIBRATED_VOI = """
class ProbePolicy:
    def __init__(self, budget: int):
        self.budget = budget
        self.sens_pos = 1.0
        self.sens_neg = 1.0
        self.fp_pos = 1.0
        self.fp_neg = 1.0
        self.cal_probes = 0

    def should_probe(self, idx: int) -> bool:
        if self.budget <= 0:
            return False
        # Active calibration floor breaks symmetric-prior deadlock
        if self.cal_probes < 4:
            return True
        sens = self.sens_pos / (self.sens_pos + self.sens_neg)
        fp = self.fp_pos / (self.fp_pos + self.fp_neg)
        return abs(sens - fp) >= 0.15

    def observe_probe(self, obs: bool) -> None:
        self.budget -= 1
        self.cal_probes += 1

    def decide(self, idx: int, obs) -> bool:
        if obs is None:
            return True
        sens = self.sens_pos / (self.sens_pos + self.sens_neg)
        fp = self.fp_pos / (self.fp_pos + self.fp_neg)
        return bool(obs) if sens >= fp else (not bool(obs))

    def observe_outcome(self, obs, truth: bool) -> None:
        if obs is None:
            return
        if truth:
            if obs: self.sens_pos += 1.0
            else: self.sens_neg += 1.0
        else:
            if obs: self.fp_pos += 1.0
            else: self.fp_neg += 1.0
"""


def test_real_sandbox_pomdp_zero_probe_deadlock_broken_with_early_target_exit() -> None:
    prompts: list[str] = []

    async def _repair_fn(cur_code: str, diag_prompt: str, round_idx: int) -> str:
        prompts.append(diag_prompt)
        if round_idx == 1:
            return POMDP_ROUND1_WEAK_PROBE
        return POMDP_ROUND2_CALIBRATED_VOI

    res = asyncio.run(
        sim_verify.run_sim_verify_repair_loop(
            initial_candidate=POMDP_GEN0_DEADLOCK,
            sim_script=POMDP_SIM_SCRIPT,
            repair_fn=_repair_fn,
            executor=apex_sandbox.execute,
            max_rounds=3,
            wall_budget_s=30.0,
            target_score=0.98,
            archetype=sim_verify.PromptArchetype.CLOSED_LOOP_CONTROLLER,
        )
    )

    assert res.initial_score == 0.0
    assert res.best_score >= 0.98
    assert res.best_hard_ok is True
    # Stops early on round 2 (max_rounds=3) upon hitting target_score!
    assert res.rounds_run == 2
    assert res.stop_reason == "target_reached"
    assert "zero_action_deadlock=True" in prompts[0]
    assert "constant_action=True" in prompts[0]
    assert "STRUCTURAL MECHANISM PIVOT" in prompts[1]


# ---------------------------------------------------------------------------
# 4. Strict Monotonic Ratchet, Stagnation Early-Exit & Wall-Budget Clamping
# ---------------------------------------------------------------------------


def test_strict_monotonic_ratchet_never_regresses_and_respects_static_gate() -> None:
    # Round 1: improves to EMA_ROUND2_DECOUPLED (high score, hard_ok=True)
    # Round 2: regresses back to EMA_GEN0_COLLAPSE -> MUST reject!
    # Round 3: returns optimal code, BUT verify_static_fn returns False -> MUST reject!
    async def _repair_fn(cur_code: str, diag_prompt: str, round_idx: int) -> str:
        if round_idx == 1:
            return EMA_ROUND2_DECOUPLED
        if round_idx == 2:
            return EMA_GEN0_COLLAPSE
        return EMA_ROUND3_OPTIMAL

    async def _static_gate(code: str) -> bool:
        return "self.cap + 15.0" not in code

    res = asyncio.run(
        sim_verify.run_sim_verify_repair_loop(
            initial_candidate=EMA_GEN0_COLLAPSE,
            sim_script=EMA_SIM_SCRIPT,
            repair_fn=_repair_fn,
            executor=apex_sandbox.execute,
            max_rounds=3,
            wall_budget_s=30.0,
            target_score=0.98,
            verify_static_fn=_static_gate,
            archetype=sim_verify.PromptArchetype.CLOSED_LOOP_CONTROLLER,
        )
    )

    assert res.history[0].accepted is True
    assert res.history[1].accepted is False
    assert res.history[1].reject_reason in ("hard_invariant_regressed", "score_regressed_or_tied")
    assert res.history[2].accepted is False
    assert res.history[2].reject_reason == "static_verification_failed"
    # Best candidate MUST stay Round 1 (never regressed to Round 2 or unsafe Round 3)
    assert "self.cap + 4.0" in res.best_candidate
    assert res.best_score == pytest.approx(res.history[0].best_score_after, abs=1e-4)
    assert res.stop_reason == "stagnation_early_exit"


def test_stagnation_early_exit_after_two_diminishing_rounds() -> None:
    # Fake fast executor returning tiny +0.005 gains each round (< min_delta=0.02)
    class _Proc:
        def __init__(self, score: float):
            self.returncode = 0
            self.stderr = ""
            self.stdout = (
                f"{sim_verify.SIM_RESULT_SENTINEL}"
                f'{{"score": {score:.4f}, "hard_ok": true, "trace": "suboptimal"}}\n'
            )

    def _mock_exec(combined: str, timeout: int = 4):
        for tag, sc in (("V3", 0.515), ("V2", 0.510), ("V1", 0.505), ("V0", 0.500)):
            if tag in combined:
                return _Proc(sc)
        return _Proc(0.500)

    calls = 0

    async def _repair_fn(cur_code: str, diag_prompt: str, round_idx: int) -> str:
        nonlocal calls
        calls += 1
        return f"# V{round_idx}\nclass X: pass\n"

    res = asyncio.run(
        sim_verify.run_sim_verify_repair_loop(
            initial_candidate="# V0\nclass X: pass\n",
            sim_script="# sim",
            repair_fn=_repair_fn,
            executor=_mock_exec,
            max_rounds=5,
            min_delta=0.02,
            stagnation_patience=2,
            target_score=0.98,
        )
    )

    assert calls == 2
    assert res.rounds_run == 2
    assert res.stop_reason == "stagnation_early_exit"
    # Monotonic ratchet STILL keeps the tiny improvement (0.500 -> 0.510)
    assert res.best_score == pytest.approx(0.510, abs=1e-4)
    assert "# V2" in res.best_candidate


def test_wall_budget_clamping_with_fake_clock_and_real_timeout() -> None:
    class _Proc:
        def __init__(self, score: float):
            self.returncode = 0
            self.stderr = ""
            self.stdout = (
                f"{sim_verify.SIM_RESULT_SENTINEL}"
                f'{{"score": {score:.4f}, "hard_ok": false, "trace": "slow"}}\n'
            )

    def _mock_exec(combined: str, timeout: int = 4):
        return _Proc(0.60 if "V1" in combined else 0.20)

    # A. Deterministic clock exceeds budget after round 1
    fake_t = [0.0]

    def _clock() -> float:
        return fake_t[0]

    async def _repair_clock(cur_code: str, diag_prompt: str, round_idx: int) -> str:
        fake_t[0] += 9.5
        return f"# V{round_idx}\nclass X: pass\n"

    res_clk = asyncio.run(
        sim_verify.run_sim_verify_repair_loop(
            initial_candidate="# V0\nclass X: pass\n",
            sim_script="# sim",
            repair_fn=_repair_clock,
            executor=_mock_exec,
            max_rounds=4,
            wall_budget_s=10.0,
            clock=_clock,
        )
    )
    assert res_clk.rounds_run == 1
    assert res_clk.stop_reason == "wall_budget_exceeded"
    assert res_clk.best_score == pytest.approx(0.60, abs=1e-4)

    # B. Real async timeout clamps hung Round 2 without losing Round 1 best candidate
    async def _repair_hang(cur_code: str, diag_prompt: str, round_idx: int) -> str:
        if round_idx == 1:
            return "# V1\nclass X: pass\n"
        await asyncio.sleep(5.0)
        return "# V2\nclass X: pass\n"

    t0 = time.monotonic()
    res_real = asyncio.run(
        sim_verify.run_sim_verify_repair_loop(
            initial_candidate="# V0\nclass X: pass\n",
            sim_script="# sim",
            repair_fn=_repair_hang,
            executor=_mock_exec,
            max_rounds=3,
            wall_budget_s=0.30,
        )
    )
    dt = time.monotonic() - t0
    assert dt < 1.5
    assert res_real.stop_reason == "wall_budget_exceeded"
    assert res_real.best_score == pytest.approx(0.60, abs=1e-4)
    assert "# V1" in res_real.best_candidate


# ---------------------------------------------------------------------------
# 5. Pool Seeding, `SimVerifyLoop` Class & Upgraded `run_sim_verify_gate`
# ---------------------------------------------------------------------------


def test_sim_verify_loop_class_pool_and_gate_multi_round_end_to_end() -> None:
    # 1. Pool seeding picks best initial candidate before running rounds
    loop = sim_verify.SimVerifyLoop(max_rounds=2, target_score=0.98, wall_budget_s=20.0)

    async def _repair_opt(cur_code: str, diag_prompt: str, round_idx: int) -> str:
        return EMA_ROUND3_OPTIMAL

    res_pool = asyncio.run(
        loop.run(
            initial_candidate=[EMA_GEN0_COLLAPSE, EMA_ROUND2_DECOUPLED],
            sim_script=EMA_SIM_SCRIPT,
            repair_fn=_repair_opt,
            executor=apex_sandbox.execute,
            archetype=sim_verify.PromptArchetype.CLOSED_LOOP_CONTROLLER,
        )
    )
    assert res_pool.best_score >= 0.98
    assert res_pool.rounds_run == 1
    assert res_pool.stop_reason == "target_reached"

    # 2. Upgraded `run_sim_verify_gate` keeps full backwards compatibility & runs multi-round repair
    prompt = (
        "Implement class `CascadeThrottle` with `step(demand, health)` implementing a closed-loop "
        "feedback loop with hysteresis and adaptive throttling to avoid tipping-point collapse."
    )
    rep_calls = 0

    async def _ask_sim(_p: str, idx: int) -> str:
        return f"```python\n{EMA_SIM_SCRIPT}\n```" if idx == 0 else ""

    async def _ask_rep(rep_prompt: str) -> str:
        nonlocal rep_calls
        rep_calls += 1
        if rep_calls == 1:
            return f"```python\n{EMA_ROUND1_TWEAK}\n```"
        return f"```python\n{EMA_ROUND3_OPTIMAL}\n```"

    async def _static_ok(_src: str) -> bool:
        return True

    outcome = asyncio.run(
        sim_verify.run_sim_verify_gate(
            prompt=prompt,
            candidates=[EMA_GEN0_COLLAPSE],
            cur_best_idx=0,
            cur_code=EMA_GEN0_COLLAPSE,
            ask_sim_fn=_ask_sim,
            ask_repair_fn=_ask_rep,
            verify_static_fn=_static_ok,
            executor=apex_sandbox.execute,
        )
    )
    assert outcome.activated is True
    assert outcome.verified_sims == 1
    assert outcome.action == "trace_repaired"
    assert outcome.rounds_run == 2
    assert outcome.stop_reason == "target_reached"
    assert outcome.final_score >= 0.98
    assert outcome.final_score > outcome.initial_score
    assert outcome.selected_code is not None and "self.cap + 15.0" in outcome.selected_code
    assert len(outcome.round_history) == 2
