"""Deterministic unit & offline harness tests for inkling_lab.cloud_turbo & scripts/bench_cloud_2000tps.py."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import time
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (str(REPO_ROOT), str(REPO_ROOT / "scripts")):
    if p not in sys.path:
        sys.path.insert(0, p)

from inkling_lab.cloud_turbo import (
    HybridEdgeCloudRouter,
    ModelLaneSpec,
    OverlappedPipelineExecutor,
    SpeculativeMultiFamilyRacer,
)
from inkling_lab.creative_evolve import CreationMode
import bench_cloud_2000tps


def _mock_resp(content: str, *, p_tok: int = 120, c_tok: int = 240, model: str = "mock") -> dict[str, Any]:
    return {
        "id": "resp-mock",
        "model": model,
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
    }


def test_speculative_racer_first_verified_wins_cancels_slow_lanes() -> None:
    cancelled_events: list[str] = []

    async def fast_fn(_payload: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.03)
        return _mock_resp("ANSWER=42", c_tok=180, model="fast-m")

    async def slow_fn(name: str, delay: float):
        async def _inner(_payload: dict[str, Any]) -> dict[str, Any]:
            try:
                await asyncio.sleep(delay)
                return _mock_resp("ANSWER=42", c_tok=300, model=name)
            except asyncio.CancelledError:
                cancelled_events.append(name)
                raise

        return _inner

    async def _run():
        lanes = [
            ModelLaneSpec("lane_fast", "fast-m", "fast", fast_fn, expected_latency_s=0.05),
            ModelLaneSpec("lane_primary", "primary-m", "primary", await slow_fn("lane_primary", 1.5), expected_latency_s=1.5),
            ModelLaneSpec("lane_spec", "spec-m", "specialist", await slow_fn("lane_spec", 2.0), expected_latency_s=2.0),
        ]
        racer = SpeculativeMultiFamilyRacer(lanes, quorum=1, cancel_on_quorum=True)
        res = await racer.race_prompt("Compute 6*7", verifier=lambda txt: "ANSWER=42" in txt)
        return res

    res = asyncio.run(_run())
    assert res.quorum_met is True
    assert res.winner is not None
    assert res.winner.lane_id == "lane_fast"
    assert res.winner.status == "won"
    assert res.wall_sec < 0.45, f"Expected immediate cancellation, took {res.wall_sec:.3f}s"
    assert set(res.cancelled_lanes) == {"lane_primary", "lane_spec"}
    assert set(cancelled_events) == {"lane_primary", "lane_spec"}
    assert res.wall_saved_s >= 1.5
    assert res.effective_tps > 500.0
    assert res.raw_aggregate_tps >= res.effective_tps


def test_speculative_racer_rejects_bad_fast_candidate_and_promotes_verified_primary() -> None:
    cancelled_events: list[str] = []

    async def bad_fast(_p: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.02)
        return _mock_resp("WRONG_ANSWER", c_tok=100)

    async def good_primary(_p: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.06)
        return _mock_resp("VALID_SOLUTION_OK", c_tok=250)

    async def slow_spec(_p: dict[str, Any]) -> dict[str, Any]:
        try:
            await asyncio.sleep(1.5)
            return _mock_resp("VALID_SOLUTION_OK", c_tok=280)
        except asyncio.CancelledError:
            cancelled_events.append("lane_spec")
            raise

    async def async_verifier(text: str) -> dict[str, Any]:
        await asyncio.sleep(0.005)
        ok = "VALID_SOLUTION_OK" in text
        return {"passed": ok, "score": 0.95 if ok else 0.0, "reason": "matched" if ok else "mismatch"}

    lanes = [
        ModelLaneSpec("lane_fast", "m-fast", "fast", bad_fast),
        ModelLaneSpec("lane_primary", "m-primary", "primary", good_primary),
        ModelLaneSpec("lane_spec", "m-spec", "specialist", slow_spec, expected_latency_s=1.5),
    ]
    racer = SpeculativeMultiFamilyRacer(lanes, quorum=1, cancel_on_quorum=True)
    res = asyncio.run(racer.race_prompt("Solve puzzle", verifier=async_verifier))

    assert res.quorum_met is True
    assert res.winner is not None
    assert res.winner.lane_id == "lane_primary"
    assert res.cancelled_lanes == ["lane_spec"]
    assert cancelled_events == ["lane_spec"]
    fast_outcome = next(o for o in res.outcomes if o.lane_id == "lane_fast")
    assert fast_outcome.status == "failed_verify"


def test_speculative_racer_quorum_2_selects_highest_score_and_cancels_tail() -> None:
    async def lane_a(_p: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.02)
        return _mock_resp("SCORE=0.80", c_tok=120)

    async def lane_b(_p: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.05)
        return _mock_resp("SCORE=0.97", c_tok=160)

    async def lane_c(_p: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(1.2)
        return _mock_resp("SCORE=0.99", c_tok=180)

    def verifier(txt: str) -> tuple[bool, float, str]:
        if "SCORE=" not in txt:
            return False, 0.0, "missing"
        sc = float(txt.split("SCORE=", 1)[1])
        return True, sc, "ok"

    lanes = [
        ModelLaneSpec("a", "ma", "fast", lane_a),
        ModelLaneSpec("b", "mb", "primary", lane_b),
        ModelLaneSpec("c", "mc", "specialist", lane_c, expected_latency_s=1.2),
    ]
    racer = SpeculativeMultiFamilyRacer(lanes, quorum=2, cancel_on_quorum=True)
    res = asyncio.run(racer.race_prompt("Rank candidates", verifier=verifier))

    assert res.quorum_met is True
    assert len(res.verified_lanes) == 2
    assert res.winner is not None
    assert res.winner.lane_id == "b"
    assert res.cancelled_lanes == ["c"]
    assert res.wall_sec < 0.4


def test_overlapped_solver_and_blind_test_generation() -> None:
    async def buggy_solver(_p: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.08)
        return _mock_resp("```python\ndef add(a, b):\n    return a - b\n```", c_tok=80)

    async def good_solver(_p: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.09)
        return _mock_resp("```python\ndef add(a, b):\n    return a + b\n```", c_tok=90)

    async def blind_tests(_p: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.08)
        return _mock_resp("```python\nassert add(2, 3) == 5\nassert add(-1, 1) == 0\n```", c_tok=70)

    async def redteam(_p: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.08)
        return _mock_resp("1. Negative numbers\n2. Zero boundary", c_tok=60)

    def run_tests(code: str, tests: str) -> tuple[bool, float, str]:
        ns: dict[str, Any] = {}
        try:
            exec(code + "\n" + tests, ns, ns)
            return True, 1.0, "all_tests_passed"
        except Exception as exc:
            return False, 0.0, f"failed:{exc}"

    executor = OverlappedPipelineExecutor()
    res = asyncio.run(
        executor.run_solver_with_blind_tests(
            "Implement add(a, b)",
            solver_lanes=[
                ModelLaneSpec("s_buggy", "m1", "fast", buggy_solver),
                ModelLaneSpec("s_good", "m2", "primary", good_solver),
            ],
            test_gen_lane=ModelLaneSpec("t_gen", "m3", "specialist", blind_tests),
            redteam_lane=ModelLaneSpec("rt", "m3", "specialist", redteam),
            run_tests_fn=run_tests,
        )
    )

    assert res.passed_blind_tests is True
    assert res.winner_lane == "s_good"
    assert "return a + b" in res.solution_code
    assert "assert add(2, 3) == 5" in res.generated_tests
    assert "Negative numbers" in res.redteam_notes
    # 4 stages of ~0.08-0.09s overlapped -> wall ~0.10s vs serial ~0.33s
    assert res.overlap_saved_s > 0.15
    assert res.wall_sec < res.serial_wall_s * 0.65


def test_overlapped_apexforge_parallel_remote_vs_serial_local() -> None:
    in_flight = 0
    max_in_flight = 0

    def _make_lane(slot: str, content: str, delay: float = 0.06) -> ModelLaneSpec:
        async def _fn(_p: dict[str, Any]) -> dict[str, Any]:
            nonlocal in_flight, max_in_flight
            in_flight += 1
            max_in_flight = max(max_in_flight, in_flight)
            try:
                await asyncio.sleep(delay)
                return _mock_resp(content, c_tok=200)
            finally:
                in_flight -= 1

        return ModelLaneSpec(f"lane_{slot}", f"m_{slot}", slot, _fn)

    bet_lanes = {
        "fast": _make_lane("fast", "Bet A: minimalist architecture with 4 shards"),
        "specialist": _make_lane("specialist", "Bet B: quantitative quorum model"),
        "primary": _make_lane("primary", "Bet C: escrow partition inversion"),
    }
    oracle_lane = _make_lane("oracle", "```python\nprint('SHARDS_NEEDED=8')\n```")
    rt_lane = _make_lane("redteam", "- Split-brain risk under WAN partition")

    def fake_sandbox(code: str) -> dict[str, Any]:
        assert "SHARDS_NEEDED=8" in code
        return {"ok": True, "returncode": 0, "stdout": "SHARDS_NEEDED=8\n"}

    executor = OverlappedPipelineExecutor()

    # 1. Remote uncontended -> full async fan-out of 3 bets + oracle + redteam (5 concurrent!)
    res_par = asyncio.run(
        executor.run_apexforge_overlapped(
            "Design a 100k TPS multi-region ledger",
            bet_lanes=bet_lanes,
            mode=CreationMode.ARCHITECTURE_DESIGN,
            oracle_prep_lane=oracle_lane,
            redteam_prep_lane=rt_lane,
            is_remote_uncontended=True,
            sandbox_exec=fake_sandbox,
        )
    )
    assert res_par.ran_parallel is True
    assert len(res_par.gen0_bets) == 3
    assert res_par.oracle_stdout == "SHARDS_NEEDED=8"
    assert "Split-brain" in res_par.redteam_checklist
    assert max_in_flight >= 4
    assert res_par.overlap_saved_s > 0.15

    # 2. Local UMA-contended -> strictly serialized (max_in_flight == 1)
    max_in_flight = 0
    res_ser = asyncio.run(
        executor.run_apexforge_overlapped(
            "Design a 100k TPS multi-region ledger",
            bet_lanes=bet_lanes,
            mode=CreationMode.ARCHITECTURE_DESIGN,
            oracle_prep_lane=oracle_lane,
            redteam_prep_lane=rt_lane,
            is_remote_uncontended=False,
            sandbox_exec=fake_sandbox,
        )
    )
    assert res_ser.ran_parallel is False
    assert max_in_flight == 1
    assert len(res_ser.gen0_bets) == 3


def test_fanout_batch_concurrency_and_budget_guard() -> None:
    async def fast_worker(_p: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.03)
        return _mock_resp("def ok(): return 1", p_tok=100, c_tok=400)

    lane = ModelLaneSpec(
        "batch_lane",
        "cloud-fast",
        "fast",
        fast_worker,
        cost_per_1m_prompt_usd=10.0,
        cost_per_1m_completion_usd=100.0,
    )
    items = [(f"t_{i}", [{"role": "user", "content": f"Task {i}"}]) for i in range(20)]
    executor = OverlappedPipelineExecutor()

    res = asyncio.run(executor.run_fanout_batch(items, lane, max_concurrency=16))
    assert res.succeeded == 20
    assert res.failed == 0
    assert res.speedup >= 5.0
    assert res.raw_aggregate_tps > 2000.0  # 8,000 tokens in ~0.07s

    # Tight budget stops remaining tasks
    res_budget = asyncio.run(executor.run_fanout_batch(items, lane, max_concurrency=2, budget_usd=0.0001))
    assert res_budget.budget_stopped is True
    assert res_budget.failed > 0


def test_hybrid_edge_cloud_router_policy_and_failopen() -> None:
    router = HybridEdgeCloudRouter(
        local_edge_url="http://127.0.0.1:8088/v1",
        local_edge_model="edge-4b",
        cloud_url="https://api.example-cloud.invalid/v1",
        cloud_models={"fast": "cloud-fast", "primary": "cloud-primary"},
        edge_ttft_budget_ms=150.0,
        cloud_nominal_ttft_ms=2600.0,
    )
    router.record_edge_success(42.0)

    # 1-token JEV gate -> local edge (<50ms)
    d_gate = router.decide("Classify task", is_1tok_gate=True)
    assert d_gate.target == "local_edge"
    assert d_gate.estimated_ttft_ms <= 50.0

    # Trivial turn -> local edge (<150ms)
    d_triv = router.decide("Summarize this bash command: ls -la")
    assert d_triv.target == "local_edge"
    assert d_triv.estimated_ttft_ms < 150.0

    # Hard architecture / verifiable prompt -> cloud_race
    d_hard = router.decide(
        "Design a multi-region Raft distributed ledger architecture with consensus failover",
        jev_e_diff=3.4,
        verifiable=True,
    )
    assert d_hard.target == "cloud_race"
    assert d_hard.endpoint_url == "https://api.example-cloud.invalid/v1"

    # Multi-file scaffold -> cloud_fanout
    d_fan = router.decide("Create 8 files", expected_files=8)
    assert d_fan.target == "cloud_fanout"
    assert d_fan.recommended_concurrency == 8

    # Edge failure -> automatic fail-open to cloud
    now = time.monotonic()
    router.record_edge_failure(now_ts=now)
    d_fail = router.decide("Hello!", now_ts=now + 1.0)
    assert d_fail.target == "cloud_single"
    assert d_fail.escalated_from_edge is True

    # After cooldown expires -> edge healthy again
    d_rec = router.decide("Hello!", now_ts=now + 60.0)
    assert d_rec.target == "local_edge"

    metrics = router.to_metrics_dict()
    assert metrics["routed_edge"] == 3
    assert metrics["routed_cloud"] == 3
    assert metrics["estimated_ttft_saved_ms"] > 5000.0


def test_bench_cloud_2000tps_dry_run_end_to_end(tmp_path: Path) -> None:
    out_file = tmp_path / "cloud_bench_dryrun.json"
    rc = bench_cloud_2000tps.main(
        [
            "--dry-run",
            "--models",
            "fast-mock,primary-mock,spec-mock",
            "--concurrency",
            "16",
            "--batch-size",
            "16",
            "--budget-usd",
            "5.0",
            "--output",
            str(out_file),
        ]
    )
    assert rc == 0
    assert out_file.is_file()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["dry_run"] is True
    assert set(data["summary"]["scenarios_completed"]) == {"scaffold_8file", "swarm_batch", "speculative_race"}
    assert data["scenarios"]["scaffold_8file"]["file_count"] == 8
    assert data["scenarios"]["scaffold_8file"]["audit_issues_final"] == 0
    assert data["scenarios"]["swarm_batch"]["succeeded"] == 16
    assert data["scenarios"]["speculative_race"]["tasks_run"] == 3
    assert data["scenarios"]["speculative_race"]["total_cancelled_lanes"] > 0
    assert data["scenarios"]["speculative_race"]["total_wall_saved_s"] > 0.0


def test_speculative_racer_handles_lane_errors_and_timeouts_gracefully() -> None:
    async def err_lane(_p: dict[str, Any]) -> dict[str, Any]:
        raise RuntimeError("upstream 503")

    async def timeout_lane(_p: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.5)
        return _mock_resp("OK", c_tok=50)

    async def ok_lane(_p: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(0.02)
        return _mock_resp("OK_RESULT", c_tok=120)

    lanes = [
        ModelLaneSpec("err", "m1", "fast", err_lane),
        ModelLaneSpec("slow_to", "m2", "primary", timeout_lane, timeout_s=0.05),
        ModelLaneSpec("ok", "m3", "specialist", ok_lane),
    ]
    racer = SpeculativeMultiFamilyRacer(lanes, quorum=1, cancel_on_quorum=True)
    res = asyncio.run(racer.race_prompt("Test resilience", verifier=lambda s: "OK_RESULT" in s))
    assert res.quorum_met is True
    assert res.winner is not None and res.winner.lane_id == "ok"
    err_o = next(o for o in res.outcomes if o.lane_id == "err")
    assert err_o.status == "error"

    # All-failed verifier -> quorum_met=False, falls back to best non-empty candidate
    racer_fail = SpeculativeMultiFamilyRacer([ModelLaneSpec("only", "m1", "fast", ok_lane)], quorum=1)
    res_fail = asyncio.run(racer_fail.race_prompt("Impossible", verifier=lambda _s: (False, 0.3, "nope")))
    assert res_fail.quorum_met is False
    assert res_fail.winner is not None
    assert res_fail.winning_content == "OK_RESULT"


def test_hybrid_router_sheds_edge_on_high_ewma_ttft() -> None:
    router = HybridEdgeCloudRouter(
        local_edge_url="http://127.0.0.1:8088/v1",
        cloud_url="https://api.example-cloud.invalid/v1",
        edge_ttft_budget_ms=100.0,
    )
    # 3 slow samples push EWMA > 200ms -> automatically sheds routine turns to cloud
    for _ in range(4):
        router.record_edge_success(320.0)
    assert router.is_edge_healthy() is False
    d_shed = router.decide("Hello!")
    assert d_shed.target == "cloud_single"
    assert d_shed.escalated_from_edge is True

    # Fast samples pull EWMA back below threshold -> edge re-enabled
    for _ in range(8):
        router.record_edge_success(35.0)
    assert router.is_edge_healthy() is True
    assert router.decide("Hello!").target == "local_edge"
