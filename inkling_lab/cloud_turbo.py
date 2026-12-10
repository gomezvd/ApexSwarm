"""Cloud Ultra-Wide Async Engine: Speculative Multi-Family Racing, Overlapped Pipelines & Hybrid Edge-Cloud Routing.

Completely backend-agnostic OpenAI-compatible async orchestration engine designed
for uncontended remote multi-model cloud endpoints paired with an optional local
low-latency edge node:

  1. `SpeculativeMultiFamilyRacer`:
     Runs N distinct cloud model lanes concurrently with first-verified-wins or
     K-of-N quorum early cancellation (`asyncio.Task.cancel()` immediately frees
     slow tail lanes once a deterministic verifier or quorum succeeds).
     Tracks exact `effective_tps`, `raw_aggregate_tps`, `cancelled_lanes`, and
     `wall_saved_s`.

  2. `OverlappedPipelineExecutor`:
     Eliminates serial stage latency on uncontended remote backends by overlapping:
       - Solver generation + blind unit-test generation + optional red-team prep
       - ApexForge Gen-0 orthogonal bets + Stage-2 quantitative oracle prep
       - Ultra-wide semaphore-bounded async fan-out batches (8-file scaffolds,
         16-32x multi-task swarm batches)

  3. `HybridEdgeCloudRouter`:
     Routes <50ms Tier-0 turns, 1-token semantic/JEV gates, and trivial requests
     to a local edge node (`local_edge_url`) while escalating deep reasoning,
     complex code, multi-file scaffolds, and multimodal tasks to remote cloud
     endpoints — reducing perceived TTFT on routine turns from ~2-8s to <150ms
     with automatic health-aware fail-open escalation.
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
import inspect
import json
import math
import re
import time
from typing import Any, Awaitable, Callable, Sequence

from .creative_evolve import (
    BetArtifact,
    CreationMode,
    OrthogonalBetSpec,
    get_orthogonal_bets,
)


ChatFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]
VerifyReturn = bool | tuple[bool, float] | tuple[bool, float, str] | dict[str, Any]
VerifierFn = Callable[[str], VerifyReturn | Awaitable[VerifyReturn]]


# ---------------------------------------------------------------------------
# Generic OpenAI-Compatible Async HTTP Client Helper
# ---------------------------------------------------------------------------


def _normalize_chat_endpoint(base_url: str) -> str:
    url = str(base_url or "").strip().rstrip("/")
    if not url:
        raise ValueError("base_url must be non-empty")
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def make_openai_chat_fn(
    base_url: str,
    *,
    api_key: str = "",
    timeout_s: float = 90.0,
    session: Any = None,
    extra_headers: dict[str, str] | None = None,
) -> ChatFn:
    """Create a generic OpenAI-compatible async ChatFn for any remote/local server."""
    endpoint = _normalize_chat_endpoint(base_url)
    headers: dict[str, str] = {"Content-Type": "application/json"}
    token = str(api_key or "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    if extra_headers:
        for k, v in extra_headers.items():
            if k and v is not None:
                headers[str(k)] = str(v)

    async def _call(payload: dict[str, Any]) -> dict[str, Any]:
        import aiohttp

        req_timeout = aiohttp.ClientTimeout(total=float(timeout_s))
        if session is not None:
            async with session.post(endpoint, json=payload, headers=headers, timeout=req_timeout) as resp:
                body = await resp.text()
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status} from {endpoint}: {body[:300]}")
                return json.loads(body)

        async with aiohttp.ClientSession(timeout=req_timeout) as own_session:
            async with own_session.post(endpoint, json=payload, headers=headers) as resp:
                body = await resp.text()
                if resp.status >= 400:
                    raise RuntimeError(f"HTTP {resp.status} from {endpoint}: {body[:300]}")
                return json.loads(body)

    return _call


# ---------------------------------------------------------------------------
# Response & Usage Extraction Utilities
# ---------------------------------------------------------------------------


def _extract_content(resp: dict[str, Any] | None) -> str:
    if not isinstance(resp, dict):
        return ""
    choices = resp.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    msg = choices[0].get("message") or {}
    if isinstance(msg, dict) and msg.get("content") is not None:
        return str(msg.get("content") or "").strip()
    if choices[0].get("text") is not None:
        return str(choices[0].get("text") or "").strip()
    return ""


def _extract_usage(resp: dict[str, Any] | None, fallback_content: str = "") -> tuple[int, int, int]:
    """Return `(prompt_tokens, completion_tokens, total_tokens)` with safe fallback."""
    usage = resp.get("usage") if isinstance(resp, dict) else None
    p_tok = 0
    c_tok = 0
    t_tok = 0
    if isinstance(usage, dict):
        p_tok = max(0, int(usage.get("prompt_tokens") or 0))
        c_tok = max(0, int(usage.get("completion_tokens") or 0))
        t_tok = max(0, int(usage.get("total_tokens") or 0))
    if c_tok == 0 and fallback_content:
        c_tok = max(1, math.ceil(len(fallback_content) / 4.0))
    if t_tok == 0:
        t_tok = p_tok + c_tok
    return p_tok, c_tok, t_tok


def _add_usage(acc: dict[str, int], p_tok: int, c_tok: int, t_tok: int) -> None:
    acc["prompt_tokens"] = acc.get("prompt_tokens", 0) + int(p_tok)
    acc["completion_tokens"] = acc.get("completion_tokens", 0) + int(c_tok)
    acc["total_tokens"] = acc.get("total_tokens", 0) + int(t_tok)


def _estimate_cost_usd(
    prompt_tokens: int,
    completion_tokens: int,
    cost_per_1m_prompt: float,
    cost_per_1m_completion: float,
) -> float:
    return (
        (max(0, prompt_tokens) / 1_000_000.0) * max(0.0, float(cost_per_1m_prompt))
        + (max(0, completion_tokens) / 1_000_000.0) * max(0.0, float(cost_per_1m_completion))
    )


def _extract_code_block(text: str, lang: str = "python") -> str:
    if not text:
        return ""
    blocks = re.findall(rf"```{re.escape(lang)}\s*\n(.*?)```", text, flags=re.S | re.I)
    if not blocks:
        blocks = re.findall(r"```[A-Za-z0-9_+-]*\s*\n(.*?)```", text, flags=re.S)
    if blocks:
        return max(blocks, key=len).strip()
    return text.strip()


def _percentile(values: Sequence[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(float(v) for v in values)
    if len(ordered) == 1:
        return round(ordered[0], 4)
    idx = (max(0.0, min(100.0, pct)) / 100.0) * (len(ordered) - 1)
    lo = int(math.floor(idx))
    hi = int(math.ceil(idx))
    if lo == hi:
        return round(ordered[lo], 4)
    frac = idx - lo
    return round(ordered[lo] * (1.0 - frac) + ordered[hi] * frac, 4)


async def _run_verifier(verifier: VerifierFn | None, content: str) -> tuple[bool, float, str]:
    """Normalize sync/async verifier results into `(passed, score, reason)`."""
    if verifier is None:
        ok = bool((content or "").strip())
        return ok, (1.0 if ok else 0.0), ("non_empty" if ok else "empty_response")
    raw = verifier(content)
    if inspect.isawaitable(raw):
        raw = await raw
    if isinstance(raw, bool):
        return raw, (1.0 if raw else 0.0), ("verified" if raw else "rejected")
    if isinstance(raw, tuple):
        if len(raw) >= 3:
            return bool(raw[0]), float(raw[1]), str(raw[2])
        if len(raw) == 2:
            return bool(raw[0]), float(raw[1]), ("verified" if raw[0] else "rejected")
        if len(raw) == 1:
            return bool(raw[0]), (1.0 if raw[0] else 0.0), ("verified" if raw[0] else "rejected")
        return False, 0.0, "empty_tuple"
    if isinstance(raw, dict):
        passed = bool(raw.get("passed", raw.get("ok", False)))
        score = float(raw.get("score", 1.0 if passed else 0.0))
        reason = str(raw.get("reason", raw.get("error", "verified" if passed else "rejected")))
        return passed, score, reason
    ok = bool(raw)
    return ok, (1.0 if ok else 0.0), ("verified" if ok else "rejected")


# ---------------------------------------------------------------------------
# 1. SpeculativeMultiFamilyRacer
# ---------------------------------------------------------------------------


@dataclass
class ModelLaneSpec:
    """Configuration for a single model lane participating in speculative racing or fan-out."""

    lane_id: str
    model: str
    family: str
    chat_fn: ChatFn
    base_url: str = ""
    temperature: float = 0.2
    max_tokens: int = 2048
    timeout_s: float = 60.0
    extra_payload: dict[str, Any] = field(default_factory=dict)
    expected_latency_s: float | None = None
    cost_per_1m_prompt_usd: float = 0.0
    cost_per_1m_completion_usd: float = 0.0

    def build_payload(
        self,
        messages: list[dict[str, Any]],
        *,
        overrides: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
        }
        if self.extra_payload:
            payload.update(self.extra_payload)
        if overrides:
            payload.update(overrides)
        return payload


@dataclass
class LaneOutcome:
    """Execution telemetry and verification result for a single raced lane."""

    lane_id: str
    model: str
    family: str
    status: str  # "won" | "verified" | "failed_verify" | "cancelled" | "error" | "timeout"
    content: str = ""
    passed_verify: bool = False
    verify_score: float = 0.0
    verify_reason: str = ""
    wall_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    lane_tps: float = 0.0
    estimated_cost_usd: float = 0.0
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "lane_id": self.lane_id,
            "model": self.model,
            "family": self.family,
            "status": self.status,
            "passed_verify": self.passed_verify,
            "verify_score": round(self.verify_score, 4),
            "verify_reason": self.verify_reason[:160],
            "wall_sec": round(self.wall_sec, 4),
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "lane_tps": round(self.lane_tps, 2),
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "error": self.error[:240],
        }


@dataclass
class RaceResult:
    """Aggregated result of a SpeculativeMultiFamilyRacer run."""

    winner: LaneOutcome | None
    winning_content: str
    quorum_met: bool
    quorum_target: int
    verified_lanes: list[LaneOutcome]
    outcomes: list[LaneOutcome]
    cancelled_lanes: list[str]
    wall_sec: float
    serial_wall_s: float
    wall_saved_s: float
    effective_tps: float
    raw_aggregate_tps: float
    estimated_cost_usd: float
    usage: dict[str, int]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "winner_lane": self.winner.lane_id if self.winner else None,
            "winner_model": self.winner.model if self.winner else None,
            "winner_family": self.winner.family if self.winner else None,
            "quorum_met": self.quorum_met,
            "quorum_target": self.quorum_target,
            "verified_count": len(self.verified_lanes),
            "cancelled_lanes": list(self.cancelled_lanes),
            "wall_sec": round(self.wall_sec, 4),
            "serial_wall_s": round(self.serial_wall_s, 4),
            "wall_saved_s": round(self.wall_saved_s, 4),
            "effective_tps": round(self.effective_tps, 2),
            "raw_aggregate_tps": round(self.raw_aggregate_tps, 2),
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "usage": dict(self.usage),
            "outcomes": [o.to_dict() for o in self.outcomes],
        }


class SpeculativeMultiFamilyRacer:
    """Concurrent N-lane cloud model racer with first-verified-wins / quorum early cancellation."""

    def __init__(
        self,
        lanes: Sequence[ModelLaneSpec],
        *,
        quorum: int = 1,
        cancel_on_quorum: bool = True,
        stagger_ms: float = 0.0,
        quorum_selector: Callable[[list[LaneOutcome]], LaneOutcome] | None = None,
    ) -> None:
        if not lanes:
            raise ValueError("SpeculativeMultiFamilyRacer requires at least 1 ModelLaneSpec")
        self.lanes: list[ModelLaneSpec] = list(lanes)
        self.quorum: int = max(1, min(int(quorum), len(self.lanes)))
        self.cancel_on_quorum: bool = bool(cancel_on_quorum)
        self.stagger_ms: float = max(0.0, float(stagger_ms))
        self.quorum_selector = quorum_selector

    async def race(
        self,
        messages: list[dict[str, Any]],
        *,
        verifier: VerifierFn | None = None,
        payload_overrides: dict[str, Any] | None = None,
        on_lane_done: Callable[[LaneOutcome], Any] | None = None,
    ) -> RaceResult:
        """Race all configured model lanes concurrently, cancelling slow tail lanes on quorum."""
        t0 = time.perf_counter()

        async def _run_lane(idx: int, spec: ModelLaneSpec) -> LaneOutcome:
            if self.stagger_ms > 0.0 and idx > 0:
                await asyncio.sleep((self.stagger_ms * idx) / 1000.0)
            lt0 = time.perf_counter()
            payload = spec.build_payload(messages, overrides=payload_overrides)
            try:
                resp = await asyncio.wait_for(spec.chat_fn(payload), timeout=spec.timeout_s)
                elapsed = max(1e-6, time.perf_counter() - lt0)
                content = _extract_content(resp)
                p_tok, c_tok, t_tok = _extract_usage(resp, fallback_content=content)
                cost = _estimate_cost_usd(
                    p_tok, c_tok, spec.cost_per_1m_prompt_usd, spec.cost_per_1m_completion_usd
                )
                passed, score, reason = await _run_verifier(verifier, content)
                status = "verified" if passed else "failed_verify"
                return LaneOutcome(
                    lane_id=spec.lane_id,
                    model=spec.model,
                    family=spec.family,
                    status=status,
                    content=content,
                    passed_verify=passed,
                    verify_score=score,
                    verify_reason=reason,
                    wall_sec=elapsed,
                    prompt_tokens=p_tok,
                    completion_tokens=c_tok,
                    total_tokens=t_tok,
                    lane_tps=c_tok / elapsed,
                    estimated_cost_usd=cost,
                )
            except asyncio.CancelledError:
                raise
            except asyncio.TimeoutError:
                elapsed = max(1e-6, time.perf_counter() - lt0)
                return LaneOutcome(
                    lane_id=spec.lane_id,
                    model=spec.model,
                    family=spec.family,
                    status="timeout",
                    wall_sec=elapsed,
                    error=f"Lane timed out after {spec.timeout_s:.1f}s",
                )
            except Exception as exc:
                elapsed = max(1e-6, time.perf_counter() - lt0)
                return LaneOutcome(
                    lane_id=spec.lane_id,
                    model=spec.model,
                    family=spec.family,
                    status="error",
                    wall_sec=elapsed,
                    error=f"{type(exc).__name__}: {str(exc)[:220]}",
                )

        task_to_spec: dict[asyncio.Task[LaneOutcome], ModelLaneSpec] = {}
        task_start_ts: dict[asyncio.Task[LaneOutcome], float] = {}
        for idx, spec in enumerate(self.lanes):
            task = asyncio.create_task(_run_lane(idx, spec), name=f"cloud_race:{spec.lane_id}")
            task_to_spec[task] = spec
            task_start_ts[task] = time.perf_counter()

        pending: set[asyncio.Task[LaneOutcome]] = set(task_to_spec.keys())
        outcomes_by_id: dict[str, LaneOutcome] = {}
        verified_lanes: list[LaneOutcome] = []
        cancelled_lanes: list[str] = []

        try:
            while pending:
                done, pending = await asyncio.wait(pending, return_when=asyncio.FIRST_COMPLETED)
                for finished in done:
                    spec = task_to_spec[finished]
                    if finished.cancelled():
                        elapsed = max(1e-6, time.perf_counter() - task_start_ts[finished])
                        outcome = LaneOutcome(
                            lane_id=spec.lane_id,
                            model=spec.model,
                            family=spec.family,
                            status="cancelled",
                            wall_sec=elapsed,
                        )
                        cancelled_lanes.append(spec.lane_id)
                    else:
                        exc = finished.exception()
                        if exc is not None:
                            elapsed = max(1e-6, time.perf_counter() - task_start_ts[finished])
                            outcome = LaneOutcome(
                                lane_id=spec.lane_id,
                                model=spec.model,
                                family=spec.family,
                                status="error",
                                wall_sec=elapsed,
                                error=f"{type(exc).__name__}: {str(exc)[:220]}",
                            )
                        else:
                            outcome = finished.result()
                    outcomes_by_id[spec.lane_id] = outcome
                    if outcome.passed_verify:
                        verified_lanes.append(outcome)
                    if on_lane_done is not None:
                        cb_res = on_lane_done(outcome)
                        if inspect.isawaitable(cb_res):
                            await cb_res

                if len(verified_lanes) >= self.quorum and self.cancel_on_quorum and pending:
                    for ptask in list(pending):
                        ptask.cancel()
                    await asyncio.gather(*pending, return_exceptions=True)
                    for ptask in list(pending):
                        pspec = task_to_spec[ptask]
                        elapsed = max(1e-6, time.perf_counter() - task_start_ts[ptask])
                        cancelled_lanes.append(pspec.lane_id)
                        outcomes_by_id[pspec.lane_id] = LaneOutcome(
                            lane_id=pspec.lane_id,
                            model=pspec.model,
                            family=pspec.family,
                            status="cancelled",
                            wall_sec=elapsed,
                        )
                    pending.clear()
                    break
        except asyncio.CancelledError:
            for ptask in list(pending):
                ptask.cancel()
            if pending:
                await asyncio.gather(*pending, return_exceptions=True)
            raise

        wall_sec = max(1e-6, time.perf_counter() - t0)
        ordered_outcomes = [outcomes_by_id[s.lane_id] for s in self.lanes if s.lane_id in outcomes_by_id]

        quorum_met = len(verified_lanes) >= self.quorum
        winner: LaneOutcome | None = None
        if verified_lanes:
            if self.quorum_selector is not None:
                winner = self.quorum_selector(list(verified_lanes))
            else:
                winner = max(verified_lanes, key=lambda o: (o.verify_score, -o.wall_sec))
            winner.status = "won"
        else:
            non_empty = [o for o in ordered_outcomes if o.content.strip()]
            if non_empty:
                winner = max(non_empty, key=lambda o: (o.verify_score, len(o.content), -o.wall_sec))

        usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        total_cost = 0.0
        for o in ordered_outcomes:
            _add_usage(usage, o.prompt_tokens, o.completion_tokens, o.total_tokens)
            total_cost += o.estimated_cost_usd

        spec_by_id = {s.lane_id: s for s in self.lanes}
        serial_wall_est = 0.0
        max_expected_lane = wall_sec
        for o in ordered_outcomes:
            sp = spec_by_id.get(o.lane_id)
            if o.status == "cancelled" and sp is not None and sp.expected_latency_s is not None:
                est = max(o.wall_sec, float(sp.expected_latency_s))
                serial_wall_est += est
                max_expected_lane = max(max_expected_lane, est)
            else:
                serial_wall_est += o.wall_sec
                if sp is not None and sp.expected_latency_s is not None:
                    max_expected_lane = max(max_expected_lane, float(sp.expected_latency_s))

        wall_saved_s = max(0.0, max(serial_wall_est, max_expected_lane) - wall_sec)
        winner_comp_tokens = winner.completion_tokens if winner is not None else 0
        raw_aggregate_tps = usage["completion_tokens"] / wall_sec
        effective_tps = winner_comp_tokens / wall_sec if winner_comp_tokens > 0 else 0.0

        return RaceResult(
            winner=winner,
            winning_content=winner.content if winner is not None else "",
            quorum_met=quorum_met,
            quorum_target=self.quorum,
            verified_lanes=verified_lanes,
            outcomes=ordered_outcomes,
            cancelled_lanes=cancelled_lanes,
            wall_sec=wall_sec,
            serial_wall_s=serial_wall_est,
            wall_saved_s=wall_saved_s,
            effective_tps=effective_tps,
            raw_aggregate_tps=raw_aggregate_tps,
            estimated_cost_usd=total_cost,
            usage=usage,
        )

    async def race_prompt(
        self,
        prompt: str,
        *,
        system_prompt: str = "You are a precise, concise engineering assistant.",
        verifier: VerifierFn | None = None,
        payload_overrides: dict[str, Any] | None = None,
    ) -> RaceResult:
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": prompt},
        ]
        return await self.race(messages, verifier=verifier, payload_overrides=payload_overrides)


# ---------------------------------------------------------------------------
# 2. OverlappedPipelineExecutor
# ---------------------------------------------------------------------------


@dataclass
class OverlappedSolveResult:
    """Result from overlapping solver lanes with blind test generation and red-team prep."""

    winner_lane: str | None
    solution_code: str
    passed_blind_tests: bool
    generated_tests: str
    redteam_notes: str
    candidate_results: list[dict[str, Any]]
    wall_sec: float
    serial_wall_s: float
    overlap_saved_s: float
    effective_tps: float
    raw_aggregate_tps: float
    usage: dict[str, int]
    stage_timings: dict[str, float]


@dataclass
class OverlappedForgeResult:
    """Result from running ApexForge Gen-0 orthogonal bets overlapped with Stage-2 oracle prep."""

    mode: CreationMode
    gen0_bets: list[BetArtifact]
    oracle_code: str
    oracle_stdout: str
    redteam_checklist: str
    ran_parallel: bool
    wall_sec: float
    serial_wall_s: float
    overlap_saved_s: float
    effective_tps: float
    raw_aggregate_tps: float
    usage: dict[str, int]


@dataclass
class FanoutTaskResult:
    task_id: str
    ok: bool
    content: str = ""
    wall_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    estimated_cost_usd: float = 0.0
    error: str = ""


@dataclass
class FanoutBatchResult:
    """Result of an ultra-wide async multi-task fan-out batch."""

    total_tasks: int
    succeeded: int
    failed: int
    concurrency: int
    wall_sec: float
    serial_wall_s: float
    speedup: float
    p50_latency_s: float
    p95_latency_s: float
    effective_tps: float
    raw_aggregate_tps: float
    estimated_cost_usd: float
    budget_stopped: bool
    usage: dict[str, int]
    results: list[FanoutTaskResult]

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "total_tasks": self.total_tasks,
            "succeeded": self.succeeded,
            "failed": self.failed,
            "concurrency": self.concurrency,
            "wall_sec": round(self.wall_sec, 4),
            "serial_wall_s": round(self.serial_wall_s, 4),
            "speedup": round(self.speedup, 2),
            "p50_latency_s": self.p50_latency_s,
            "p95_latency_s": self.p95_latency_s,
            "effective_tps": round(self.effective_tps, 2),
            "raw_aggregate_tps": round(self.raw_aggregate_tps, 2),
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "budget_stopped": self.budget_stopped,
            "usage": dict(self.usage),
        }


class OverlappedPipelineExecutor:
    """Async stage-overlapping & ultra-wide fan-out executor for remote cloud backends."""

    async def run_solver_with_blind_tests(
        self,
        prompt: str,
        *,
        solver_lanes: Sequence[ModelLaneSpec],
        test_gen_lane: ModelLaneSpec,
        redteam_lane: ModelLaneSpec | None = None,
        run_tests_fn: Callable[[str, str], VerifyReturn | Awaitable[VerifyReturn]] | None = None,
        language: str = "python",
    ) -> OverlappedSolveResult:
        """Overlap N solver lanes with blind test generation & optional red-team prompt prep."""
        if not solver_lanes:
            raise ValueError("solver_lanes must contain at least one ModelLaneSpec")
        t0 = time.perf_counter()
        usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        timings: dict[str, float] = {}

        async def _call_lane(
            spec: ModelLaneSpec,
            sys_msg: str,
            user_msg: str,
            tag: str,
        ) -> tuple[str, str, float, int, int, int, str]:
            lt0 = time.perf_counter()
            payload = spec.build_payload(
                [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ]
            )
            try:
                resp = await asyncio.wait_for(spec.chat_fn(payload), timeout=spec.timeout_s)
                dt = max(1e-6, time.perf_counter() - lt0)
                content = _extract_content(resp)
                p_tok, c_tok, t_tok = _extract_usage(resp, fallback_content=content)
                return tag, content, dt, p_tok, c_tok, t_tok, ""
            except Exception as exc:
                dt = max(1e-6, time.perf_counter() - lt0)
                return tag, "", dt, 0, 0, 0, f"{type(exc).__name__}: {str(exc)[:200]}"

        solver_sys = (
            f"You are an expert {language} engineer. Write complete, bug-free, self-contained {language} code "
            "handling all edge cases cleanly."
        )
        test_sys = (
            f"You are an adversarial QA engineer. Write a concise, standalone blind {language} test suite "
            "that tests core behavior, boundary conditions, and tricky edge cases from the specification alone."
        )
        test_user = (
            f"Specification:\n{prompt[:4500]}\n\n"
            f"Return ONLY a standalone ```{language}``` test script covering normal and edge cases."
        )

        tasks: list[Awaitable[tuple[str, str, float, int, int, int, str]]] = []
        for sl in solver_lanes:
            tasks.append(_call_lane(sl, solver_sys, prompt, f"solver:{sl.lane_id}"))
        tasks.append(_call_lane(test_gen_lane, test_sys, test_user, "blind_tests"))
        if redteam_lane is not None:
            rt_sys = (
                "You are an adversarial code reviewer. List the top 5 subtle failure modes, "
                "boundary traps, and invariant violations likely to break naive implementations."
            )
            tasks.append(_call_lane(redteam_lane, rt_sys, prompt[:4000], "redteam_prep"))

        gen_t0 = time.perf_counter()
        raw_results = await asyncio.gather(*tasks)
        timings["overlapped_gen_s"] = round(time.perf_counter() - gen_t0, 4)

        solver_outputs: list[tuple[str, str, float, int, str]] = []
        generated_tests = ""
        redteam_notes = ""
        serial_gen_sum = 0.0

        for tag, content, dt, p_tok, c_tok, t_tok, err in raw_results:
            _add_usage(usage, p_tok, c_tok, t_tok)
            serial_gen_sum += dt
            timings[f"lane_{tag}_s"] = round(dt, 4)
            if tag.startswith("solver:"):
                solver_outputs.append((tag.split(":", 1)[1], content, dt, c_tok, err))
            elif tag == "blind_tests":
                generated_tests = _extract_code_block(content, language) if content else ""
            elif tag == "redteam_prep":
                redteam_notes = content

        verify_t0 = time.perf_counter()

        async def _eval_candidate(
            lane_id: str,
            raw_content: str,
            dt: float,
            c_tok: int,
            err: str,
        ) -> dict[str, Any]:
            code = _extract_code_block(raw_content, language) if raw_content else ""
            if err or not code:
                return {
                    "lane_id": lane_id,
                    "passed": False,
                    "score": 0.0,
                    "reason": err or "empty_code",
                    "code": code,
                    "completion_tokens": c_tok,
                    "wall_sec": round(dt, 4),
                }
            if run_tests_fn is None:
                return {
                    "lane_id": lane_id,
                    "passed": True,
                    "score": 1.0,
                    "reason": "no_test_runner",
                    "code": code,
                    "completion_tokens": c_tok,
                    "wall_sec": round(dt, 4),
                }
            try:
                res = run_tests_fn(code, generated_tests)
                if inspect.isawaitable(res):
                    res = await res
                if isinstance(res, bool):
                    passed, score, reason = res, (1.0 if res else 0.0), ("passed" if res else "failed")
                elif isinstance(res, tuple):
                    passed = bool(res[0])
                    score = float(res[1]) if len(res) >= 2 else (1.0 if passed else 0.0)
                    reason = str(res[2]) if len(res) >= 3 else ("passed" if passed else "failed")
                elif isinstance(res, dict):
                    passed = bool(res.get("passed", res.get("ok", False)))
                    score = float(res.get("score", 1.0 if passed else 0.0))
                    reason = str(res.get("reason", res.get("error", "")))
                else:
                    passed, score, reason = bool(res), (1.0 if res else 0.0), "evaluated"
            except Exception as exc:
                passed, score, reason = False, 0.0, f"{type(exc).__name__}: {str(exc)[:180]}"
            return {
                "lane_id": lane_id,
                "passed": passed,
                "score": score,
                "reason": reason,
                "code": code,
                "completion_tokens": c_tok,
                "wall_sec": round(dt, 4),
            }

        candidate_results = list(
            await asyncio.gather(*(_eval_candidate(*row) for row in solver_outputs))
        )
        timings["verify_s"] = round(time.perf_counter() - verify_t0, 4)

        passing = [c for c in candidate_results if c["passed"]]
        if passing:
            best = max(passing, key=lambda c: (c["score"], -c["wall_sec"]))
        elif candidate_results:
            best = max(candidate_results, key=lambda c: (c["score"], len(c["code"]), -c["wall_sec"]))
        else:
            best = {"lane_id": None, "code": "", "passed": False, "completion_tokens": 0}

        wall_sec = max(1e-6, time.perf_counter() - t0)
        serial_wall_s = serial_gen_sum + timings["verify_s"]
        overlap_saved_s = max(0.0, serial_wall_s - wall_sec)
        raw_aggregate_tps = usage["completion_tokens"] / wall_sec
        usable_tokens = int(best.get("completion_tokens") or 0) + (
            max(1, math.ceil(len(generated_tests) / 4.0)) if generated_tests else 0
        )
        effective_tps = usable_tokens / wall_sec

        return OverlappedSolveResult(
            winner_lane=best.get("lane_id"),
            solution_code=str(best.get("code") or ""),
            passed_blind_tests=bool(best.get("passed")),
            generated_tests=generated_tests,
            redteam_notes=redteam_notes,
            candidate_results=[
                {k: v for k, v in c.items() if k != "code"} for c in candidate_results
            ],
            wall_sec=wall_sec,
            serial_wall_s=serial_wall_s,
            overlap_saved_s=overlap_saved_s,
            effective_tps=effective_tps,
            raw_aggregate_tps=raw_aggregate_tps,
            usage=usage,
            stage_timings=timings,
        )

    async def run_apexforge_overlapped(
        self,
        prompt: str,
        *,
        bet_lanes: dict[str, ModelLaneSpec],
        mode: CreationMode = CreationMode.ARCHITECTURE_DESIGN,
        bet_specs: Sequence[OrthogonalBetSpec] | None = None,
        oracle_prep_lane: ModelLaneSpec | None = None,
        redteam_prep_lane: ModelLaneSpec | None = None,
        is_remote_uncontended: bool = True,
        sandbox_exec: Callable[[str], Any] | None = None,
    ) -> OverlappedForgeResult:
        """Run ApexForge Gen-0 orthogonal bets + Stage-2 oracle prep in full async fan-out."""
        t0 = time.perf_counter()
        specs = list(bet_specs) if bet_specs is not None else get_orthogonal_bets(mode)
        if not bet_lanes:
            raise ValueError("bet_lanes must contain at least one lane")
        fallback_lane = next(iter(bet_lanes.values()))
        usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        serial_sum = 0.0

        async def _run_bet(spec: OrthogonalBetSpec) -> tuple[BetArtifact | None, float]:
            lane = bet_lanes.get(spec.family_slot) or fallback_lane
            bt0 = time.perf_counter()
            sys_prompt = (
                "You are an elite principal architect/strategist competing in an orthogonal design tournament.\n"
                f"{spec.mandate}\n"
                "Commit to concrete numbers, explicit mechanisms, failure modes, and verifiable math."
            )
            payload = lane.build_payload(
                [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": prompt},
                ]
            )
            try:
                resp = await asyncio.wait_for(lane.chat_fn(payload), timeout=lane.timeout_s)
                dt = max(1e-6, time.perf_counter() - bt0)
                content = _extract_content(resp)
                p_tok, c_tok, t_tok = _extract_usage(resp, fallback_content=content)
                _add_usage(usage, p_tok, c_tok, t_tok)
                if not content:
                    return None, dt
                return (
                    BetArtifact(
                        bet_id=spec.bet_id,
                        axis_name=spec.axis_name,
                        family_slot=spec.family_slot,
                        content=content,
                        wall_sec=round(dt, 4),
                    ),
                    dt,
                )
            except Exception:
                return None, max(1e-6, time.perf_counter() - bt0)

        async def _run_oracle_prep() -> tuple[str, str, float]:
            if oracle_prep_lane is None:
                return "", "", 0.0
            ot0 = time.perf_counter()
            payload = oracle_prep_lane.build_payload(
                [
                    {
                        "role": "system",
                        "content": "Write a concise standalone Python 3 quantitative sanity-check script (<45 lines, stdlib only).",
                    },
                    {
                        "role": "user",
                        "content": (
                            "Extract the hardest quantitative constraints (TPS, latency, capacity, burn/runway, headroom) "
                            f"from this request and print exact feasibility bounds.\nReturn ONLY a ```python``` block.\n\n{prompt[:3200]}"
                        ),
                    },
                ]
            )
            try:
                resp = await asyncio.wait_for(
                    oracle_prep_lane.chat_fn(payload), timeout=oracle_prep_lane.timeout_s
                )
                content = _extract_content(resp)
                p_tok, c_tok, t_tok = _extract_usage(resp, fallback_content=content)
                _add_usage(usage, p_tok, c_tok, t_tok)
                code = _extract_code_block(content, "python")
                stdout = ""
                if code and sandbox_exec is not None:
                    res = await asyncio.to_thread(sandbox_exec, code)
                    if isinstance(res, dict):
                        ok = bool(res.get("ok")) or res.get("returncode") == 0
                        stdout = str(res.get("stdout") or "").strip() if ok else ""
                    else:
                        ok = bool(getattr(res, "ok", False)) or getattr(res, "returncode", None) == 0
                        stdout = str(getattr(res, "stdout", "") or "").strip() if ok else ""
                return code, stdout[:1400], max(1e-6, time.perf_counter() - ot0)
            except Exception:
                return "", "", max(1e-6, time.perf_counter() - ot0)

        async def _run_redteam_prep() -> tuple[str, float]:
            if redteam_prep_lane is None:
                return "", 0.0
            rt0 = time.perf_counter()
            payload = redteam_prep_lane.build_payload(
                [
                    {
                        "role": "system",
                        "content": "List the 5 sharpest adversarial killer failure modes for this system/strategy prompt.",
                    },
                    {"role": "user", "content": prompt[:3200]},
                ]
            )
            try:
                resp = await asyncio.wait_for(
                    redteam_prep_lane.chat_fn(payload), timeout=redteam_prep_lane.timeout_s
                )
                content = _extract_content(resp)
                p_tok, c_tok, t_tok = _extract_usage(resp, fallback_content=content)
                _add_usage(usage, p_tok, c_tok, t_tok)
                return content, max(1e-6, time.perf_counter() - rt0)
            except Exception:
                return "", max(1e-6, time.perf_counter() - rt0)

        gen0_bets: list[BetArtifact] = []
        oracle_code = ""
        oracle_stdout = ""
        redteam_checklist = ""

        if is_remote_uncontended:
            bet_coros = [_run_bet(s) for s in specs]
            all_res = await asyncio.gather(
                asyncio.gather(*bet_coros),
                _run_oracle_prep(),
                _run_redteam_prep(),
            )
            bet_results, (oracle_code, oracle_stdout, o_dt), (redteam_checklist, r_dt) = all_res
            for art, dt in bet_results:
                serial_sum += dt
                if art is not None:
                    gen0_bets.append(art)
            serial_sum += o_dt + r_dt
        else:
            for s in specs:
                art, dt = await _run_bet(s)
                serial_sum += dt
                if art is not None:
                    gen0_bets.append(art)
            oracle_code, oracle_stdout, o_dt = await _run_oracle_prep()
            redteam_checklist, r_dt = await _run_redteam_prep()
            serial_sum += o_dt + r_dt

        wall_sec = max(1e-6, time.perf_counter() - t0)
        overlap_saved_s = max(0.0, serial_sum - wall_sec)
        raw_tps = usage["completion_tokens"] / wall_sec
        return OverlappedForgeResult(
            mode=mode,
            gen0_bets=gen0_bets,
            oracle_code=oracle_code,
            oracle_stdout=oracle_stdout,
            redteam_checklist=redteam_checklist,
            ran_parallel=is_remote_uncontended,
            wall_sec=wall_sec,
            serial_wall_s=serial_sum,
            overlap_saved_s=overlap_saved_s,
            effective_tps=raw_tps,
            raw_aggregate_tps=raw_tps,
            usage=usage,
        )

    async def run_fanout_batch(
        self,
        items: Sequence[tuple[str, list[dict[str, Any]]]],
        lane: ModelLaneSpec,
        *,
        max_concurrency: int = 16,
        budget_usd: float | None = None,
        payload_overrides: dict[str, Any] | None = None,
    ) -> FanoutBatchResult:
        """Execute an ultra-wide semaphore-bounded async swarm batch across remote cloud lanes."""
        t0 = time.perf_counter()
        conc = max(1, int(max_concurrency))
        sem = asyncio.Semaphore(conc)
        spend_lock = asyncio.Lock()
        spent_usd = 0.0
        budget_stopped = False

        async def _worker(task_id: str, messages: list[dict[str, Any]]) -> FanoutTaskResult:
            nonlocal spent_usd, budget_stopped
            async with sem:
                if budget_usd is not None:
                    async with spend_lock:
                        if spent_usd >= budget_usd:
                            budget_stopped = True
                            return FanoutTaskResult(
                                task_id=task_id,
                                ok=False,
                                error=f"Skipped: budget limit ${budget_usd:.4f} reached",
                            )
                lt0 = time.perf_counter()
                payload = lane.build_payload(messages, overrides=payload_overrides)
                try:
                    resp = await asyncio.wait_for(lane.chat_fn(payload), timeout=lane.timeout_s)
                    dt = max(1e-6, time.perf_counter() - lt0)
                    content = _extract_content(resp)
                    p_tok, c_tok, t_tok = _extract_usage(resp, fallback_content=content)
                    cost = _estimate_cost_usd(
                        p_tok, c_tok, lane.cost_per_1m_prompt_usd, lane.cost_per_1m_completion_usd
                    )
                    if budget_usd is not None:
                        async with spend_lock:
                            spent_usd += cost
                    return FanoutTaskResult(
                        task_id=task_id,
                        ok=bool(content),
                        content=content,
                        wall_sec=dt,
                        prompt_tokens=p_tok,
                        completion_tokens=c_tok,
                        total_tokens=t_tok,
                        estimated_cost_usd=cost,
                        error="" if content else "empty_response",
                    )
                except Exception as exc:
                    dt = max(1e-6, time.perf_counter() - lt0)
                    return FanoutTaskResult(
                        task_id=task_id,
                        ok=False,
                        wall_sec=dt,
                        error=f"{type(exc).__name__}: {str(exc)[:220]}",
                    )

        results = list(await asyncio.gather(*(_worker(tid, msgs) for tid, msgs in items)))
        wall_sec = max(1e-6, time.perf_counter() - t0)

        usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        ok_comp_tokens = 0
        latencies: list[float] = []
        serial_wall_s = 0.0
        total_cost = 0.0
        succeeded = 0

        for r in results:
            _add_usage(usage, r.prompt_tokens, r.completion_tokens, r.total_tokens)
            total_cost += r.estimated_cost_usd
            serial_wall_s += r.wall_sec
            if r.wall_sec > 0:
                latencies.append(r.wall_sec)
            if r.ok:
                succeeded += 1
                ok_comp_tokens += r.completion_tokens

        return FanoutBatchResult(
            total_tasks=len(items),
            succeeded=succeeded,
            failed=len(items) - succeeded,
            concurrency=conc,
            wall_sec=wall_sec,
            serial_wall_s=serial_wall_s,
            speedup=(serial_wall_s / wall_sec) if wall_sec > 0 else 1.0,
            p50_latency_s=_percentile(latencies, 50.0),
            p95_latency_s=_percentile(latencies, 95.0),
            effective_tps=ok_comp_tokens / wall_sec,
            raw_aggregate_tps=usage["completion_tokens"] / wall_sec,
            estimated_cost_usd=total_cost,
            budget_stopped=budget_stopped,
            usage=usage,
            results=results,
        )


# ---------------------------------------------------------------------------
# 3. HybridEdgeCloudRouter
# ---------------------------------------------------------------------------


_DEEP_ESCALATION_RE = re.compile(
    r"(?:\b(?:architecture|distributed|consensus|raft|paxos|compiler|interpreter|proof|theorem|olympiad|"
    r"formal\s+verification|refactor|multi[- ]file|webgl|three\.js|canvas|dashboard|strategy|roadmap|"
    r"unit\s+economics|migrate|kubernetes|lock[- ]free|security\s+audit|benchmark)\b|"
    r"<<<<<<<\s*SEARCH|diff\s+--git)",
    re.I,
)

_TRIVIAL_EDGE_RE = re.compile(
    r"^(?:hi|hello|hey|hola|buenas|thanks|gracias|ok|ping|status|"
    r"(?:what\s+is|define|summarize|translate|format|extract|convert|explain\s+briefly|"
    r"qu[eé]\s+es|resume|traduce|explica\s+brevemente|one[- ]liner|bash\s+command|regex\s+for)\b)",
    re.I,
)


@dataclass(frozen=True)
class EdgeCloudDecision:
    """Routing decision emitted by HybridEdgeCloudRouter."""

    target: str  # "local_edge" | "cloud_single" | "cloud_race" | "cloud_fanout"
    endpoint_url: str
    model: str
    reason: str
    estimated_ttft_ms: float
    escalated_from_edge: bool = False
    recommended_concurrency: int = 1

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "endpoint_url": self.endpoint_url,
            "model": self.model,
            "reason": self.reason,
            "estimated_ttft_ms": round(self.estimated_ttft_ms, 1),
            "escalated_from_edge": self.escalated_from_edge,
            "recommended_concurrency": self.recommended_concurrency,
        }


class HybridEdgeCloudRouter:
    """Policy router pairing a <150ms local edge node with remote cloud endpoints.

    - Routes 1-token JEV/semantic gates and routine Tier-0 turns to `local_edge_url`
      (cutting perceived TTFT from ~2-8s remote RTT down to ~30-150ms).
    - Escalates deep reasoning, complex code, multimodal turns, and multi-file
      scaffolds to remote cloud endpoints (`cloud_single`, `cloud_race`, `cloud_fanout`).
    - Automatically fails open to cloud if local edge errors or violates its TTFT SLA.
    """

    def __init__(
        self,
        *,
        local_edge_url: str = "",
        local_edge_model: str = "edge-fast",
        cloud_url: str = "",
        cloud_models: dict[str, str] | None = None,
        edge_ttft_budget_ms: float = 150.0,
        cloud_nominal_ttft_ms: float = 2400.0,
        edge_max_prompt_chars: int = 1200,
        edge_max_tokens_cap: int = 512,
        jev_fast_max_diff: float = 1.98,
        health_cooldown_s: float = 20.0,
    ) -> None:
        self.local_edge_url = str(local_edge_url or "").strip()
        self.local_edge_model = str(local_edge_model or "edge-fast").strip()
        self.cloud_url = str(cloud_url or "").strip()
        self.cloud_models: dict[str, str] = dict(cloud_models or {})
        if "primary" not in self.cloud_models:
            self.cloud_models["primary"] = self.cloud_models.get("fast", "cloud-primary")
        if "fast" not in self.cloud_models:
            self.cloud_models["fast"] = self.cloud_models["primary"]
        self.edge_ttft_budget_ms = max(10.0, float(edge_ttft_budget_ms))
        self.cloud_nominal_ttft_ms = max(100.0, float(cloud_nominal_ttft_ms))
        self.edge_max_prompt_chars = max(120, int(edge_max_prompt_chars))
        self.edge_max_tokens_cap = max(32, int(edge_max_tokens_cap))
        self.jev_fast_max_diff = float(jev_fast_max_diff)
        self.health_cooldown_s = max(1.0, float(health_cooldown_s))

        self._edge_unhealthy_until: float = 0.0
        self._edge_consecutive_failures: int = 0
        self._edge_ewma_ttft_ms: float = 45.0
        self._edge_samples: int = 0
        self._routed_edge: int = 0
        self._routed_cloud: int = 0
        self._ttft_saved_ms_est: float = 0.0

    def is_edge_healthy(self, *, now_ts: float | None = None) -> bool:
        if not self.local_edge_url:
            return False
        now = time.monotonic() if now_ts is None else float(now_ts)
        if now < self._edge_unhealthy_until:
            return False
        if self._edge_samples >= 3 and self._edge_ewma_ttft_ms > (self.edge_ttft_budget_ms * 2.0):
            return False
        return True

    def record_edge_success(self, ttft_ms: float) -> None:
        val = max(1.0, float(ttft_ms))
        self._edge_consecutive_failures = 0
        self._edge_unhealthy_until = 0.0
        if self._edge_samples == 0:
            self._edge_ewma_ttft_ms = val
        else:
            self._edge_ewma_ttft_ms = 0.7 * self._edge_ewma_ttft_ms + 0.3 * val
        self._edge_samples += 1

    def record_edge_failure(self, *, now_ts: float | None = None) -> None:
        now = time.monotonic() if now_ts is None else float(now_ts)
        self._edge_consecutive_failures += 1
        backoff = min(self.health_cooldown_s * (2 ** min(3, self._edge_consecutive_failures - 1)), 120.0)
        self._edge_unhealthy_until = now + backoff

    def _cloud_model(self, slot: str = "primary") -> str:
        return self.cloud_models.get(slot) or self.cloud_models.get("primary") or "cloud-primary"

    def decide(
        self,
        prompt: str,
        *,
        is_1tok_gate: bool = False,
        jev_e_diff: float | None = None,
        max_tokens: int | None = None,
        has_images: bool = False,
        has_tools: bool = False,
        expected_files: int = 1,
        verifiable: bool = False,
        force_tier: str | None = None,
        now_ts: float | None = None,
    ) -> EdgeCloudDecision:
        """Deterministically choose between local edge (<150ms TTFT) and remote cloud escalation."""
        txt = (prompt or "").strip()
        edge_ok = self.is_edge_healthy(now_ts=now_ts)
        forced = str(force_tier or "").strip().lower()

        # 1. Explicit user/caller override
        if forced in ("edge", "local", "local_edge"):
            if edge_ok:
                self._routed_edge += 1
                self._ttft_saved_ms_est += max(0.0, self.cloud_nominal_ttft_ms - self._edge_ewma_ttft_ms)
                return EdgeCloudDecision(
                    target="local_edge",
                    endpoint_url=self.local_edge_url,
                    model=self.local_edge_model,
                    reason="forced_edge",
                    estimated_ttft_ms=self._edge_ewma_ttft_ms,
                )
            self._routed_cloud += 1
            return EdgeCloudDecision(
                target="cloud_single",
                endpoint_url=self.cloud_url,
                model=self._cloud_model("fast"),
                reason="forced_edge_unavailable_fallback_cloud",
                estimated_ttft_ms=self.cloud_nominal_ttft_ms,
                escalated_from_edge=True,
            )

        if forced in ("cloud", "cloud_single", "cloud_race", "cloud_fanout"):
            self._routed_cloud += 1
            tgt = "cloud_single" if forced == "cloud" else forced
            return EdgeCloudDecision(
                target=tgt,
                endpoint_url=self.cloud_url,
                model=self._cloud_model("primary"),
                reason=f"forced_{tgt}",
                estimated_ttft_ms=self.cloud_nominal_ttft_ms,
                recommended_concurrency=max(1, expected_files) if tgt == "cloud_fanout" else (3 if tgt == "cloud_race" else 1),
            )

        # 2. 1-token JEV / semantic gate -> ALWAYS prefer local edge (<50ms) when healthy
        if is_1tok_gate:
            if edge_ok:
                self._routed_edge += 1
                est_ms = min(self._edge_ewma_ttft_ms, 50.0)
                self._ttft_saved_ms_est += max(0.0, self.cloud_nominal_ttft_ms - est_ms)
                return EdgeCloudDecision(
                    target="local_edge",
                    endpoint_url=self.local_edge_url,
                    model=self.local_edge_model,
                    reason="jev_1tok_edge_fastpath",
                    estimated_ttft_ms=est_ms,
                )
            self._routed_cloud += 1
            return EdgeCloudDecision(
                target="cloud_single",
                endpoint_url=self.cloud_url,
                model=self._cloud_model("fast"),
                reason="jev_1tok_edge_unavailable_cloud_fallback",
                estimated_ttft_ms=self.cloud_nominal_ttft_ms,
                escalated_from_edge=True,
            )

        # 3. Hard cloud escalation triggers
        if expected_files >= 3:
            self._routed_cloud += 1
            return EdgeCloudDecision(
                target="cloud_fanout",
                endpoint_url=self.cloud_url,
                model=self._cloud_model("primary"),
                reason=f"multifile_fanout:{expected_files}",
                estimated_ttft_ms=self.cloud_nominal_ttft_ms,
                recommended_concurrency=min(16, expected_files),
            )

        if has_images:
            self._routed_cloud += 1
            return EdgeCloudDecision(
                target="cloud_single",
                endpoint_url=self.cloud_url,
                model=self._cloud_model("primary"),
                reason="multimodal_cloud",
                estimated_ttft_ms=self.cloud_nominal_ttft_ms,
            )

        deep_cue = bool(_DEEP_ESCALATION_RE.search(txt))
        too_long = len(txt) > self.edge_max_prompt_chars
        large_output = max_tokens is not None and int(max_tokens) > self.edge_max_tokens_cap
        high_diff = jev_e_diff is not None and float(jev_e_diff) > self.jev_fast_max_diff

        if high_diff or deep_cue or too_long or large_output or has_tools:
            self._routed_cloud += 1
            use_race = bool(verifiable or (jev_e_diff is not None and float(jev_e_diff) >= 2.6))
            tgt = "cloud_race" if use_race else "cloud_single"
            reasons = []
            if high_diff:
                reasons.append(f"jev_diff:{jev_e_diff:.2f}")
            if deep_cue:
                reasons.append("deep_cue")
            if too_long:
                reasons.append("long_prompt")
            if large_output:
                reasons.append("large_max_tokens")
            if has_tools:
                reasons.append("tool_turn")
            return EdgeCloudDecision(
                target=tgt,
                endpoint_url=self.cloud_url,
                model=self._cloud_model("primary"),
                reason="cloud_escalate:" + "+".join(reasons),
                estimated_ttft_ms=self.cloud_nominal_ttft_ms,
                recommended_concurrency=3 if tgt == "cloud_race" else 1,
            )

        # 4. Tier-0 / routine turn -> route to local edge if healthy
        trivial_match = (
            (jev_e_diff is not None and float(jev_e_diff) <= self.jev_fast_max_diff)
            or bool(_TRIVIAL_EDGE_RE.search(txt))
            or len(txt) <= 240
        )
        if trivial_match and edge_ok:
            self._routed_edge += 1
            self._ttft_saved_ms_est += max(0.0, self.cloud_nominal_ttft_ms - self._edge_ewma_ttft_ms)
            return EdgeCloudDecision(
                target="local_edge",
                endpoint_url=self.local_edge_url,
                model=self.local_edge_model,
                reason="tier0_edge_fastpath",
                estimated_ttft_ms=self._edge_ewma_ttft_ms,
            )

        self._routed_cloud += 1
        return EdgeCloudDecision(
            target="cloud_single",
            endpoint_url=self.cloud_url,
            model=self._cloud_model("fast" if trivial_match else "primary"),
            reason="edge_unavailable_fallback_cloud" if trivial_match else "default_cloud_primary",
            estimated_ttft_ms=self.cloud_nominal_ttft_ms,
            escalated_from_edge=bool(trivial_match and not edge_ok),
        )

    def to_metrics_dict(self) -> dict[str, Any]:
        total = self._routed_edge + self._routed_cloud
        return {
            "edge_healthy": self.is_edge_healthy(),
            "edge_ewma_ttft_ms": round(self._edge_ewma_ttft_ms, 1),
            "edge_samples": self._edge_samples,
            "edge_consecutive_failures": self._edge_consecutive_failures,
            "routed_edge": self._routed_edge,
            "routed_cloud": self._routed_cloud,
            "edge_hit_rate": round(self._routed_edge / total, 4) if total else 0.0,
            "estimated_ttft_saved_ms": round(self._ttft_saved_ms_est, 1),
        }


__all__ = [
    "ChatFn",
    "EdgeCloudDecision",
    "FanoutBatchResult",
    "FanoutTaskResult",
    "HybridEdgeCloudRouter",
    "LaneOutcome",
    "ModelLaneSpec",
    "OverlappedForgeResult",
    "OverlappedPipelineExecutor",
    "OverlappedSolveResult",
    "RaceResult",
    "SpeculativeMultiFamilyRacer",
    "VerifierFn",
    "make_openai_chat_fn",
]
