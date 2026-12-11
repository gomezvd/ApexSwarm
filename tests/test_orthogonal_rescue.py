"""Unit tests for bounded 1-call orthogonal reasoning rescue in SimVerifyLoop."""

from __future__ import annotations

import inspect
import sys
from pathlib import Path

_SCRIPTS_DIR = str(Path(__file__).resolve().parents[1] / "scripts")
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

import apex_swarm  # noqa: E402


def test_orthogonal_rescue_skips_round1_normal_repair() -> None:
    """Round 1 non-pivot repair must NOT trigger orthogonal rescue."""
    route = apex_swarm.resolve_orthogonal_rescue_route(
        round_idx=1,
        rep_prompt="Fix minor boundary condition in round 1.",
        rescue_used=0,
        rescue_model="kimi-k3",
        rescue_url="http://127.0.0.1:18958/v1/chat/completions",
    )
    assert route is None


def test_orthogonal_rescue_triggers_once_on_round2_pivot_and_caps_at_one() -> None:
    """Round 2 pivot invokes kimi-k3 with strict direct-primary flag; Round 3 is capped."""
    route_r2 = apex_swarm.resolve_orthogonal_rescue_route(
        round_idx=2,
        rep_prompt="STRUCTURAL MECHANISM PIVOT: rethink hidden regime detector.",
        rescue_used=0,
        rescue_model="kimi-k3",
        rescue_url="http://127.0.0.1:18958/v1/chat/completions",
        fallback_endpoint="http://127.0.0.1:18940/v1/chat/completions",
        max_tokens=16384,
        timeout_s=180.0,
    )
    assert route_r2 is not None
    assert route_r2["model_override"] == "kimi-k3"
    assert route_r2["endpoint_override"] == "http://127.0.0.1:18958/v1/chat/completions"
    assert route_r2["effort"] == "high"
    assert route_r2["extra_req"] == {"x_apex_direct_primary": True}
    assert route_r2["max_tokens"] == 16384
    assert route_r2["timeout_s"] == 180.0

    # Strictly bounded 1-call cap: once rescue_used == 1, subsequent pivots return None
    route_r3 = apex_swarm.resolve_orthogonal_rescue_route(
        round_idx=3,
        rep_prompt="STRUCTURAL MECHANISM PIVOT: second attempt.",
        rescue_used=1,
        rescue_model="kimi-k3",
        rescue_url="http://127.0.0.1:18958/v1/chat/completions",
    )
    assert route_r3 is None


def test_orthogonal_rescue_disabled_when_model_empty_and_non_kimi_effort() -> None:
    """Empty rescue model never triggers; non-Kimi orthogonal models use medium effort & no Kimi header."""
    assert (
        apex_swarm.resolve_orthogonal_rescue_route(
            round_idx=2,
            rep_prompt="STRUCTURAL MECHANISM PIVOT",
            rescue_used=0,
            rescue_model="",
        )
        is None
    )
    gemma_route = apex_swarm.resolve_orthogonal_rescue_route(
        round_idx=2,
        rep_prompt="STRUCTURAL MECHANISM PIVOT",
        rescue_used=0,
        rescue_model="gemma-4-31b-it",
        fallback_endpoint="http://127.0.0.1:18975/v1/chat/completions",
    )
    assert gemma_route is not None
    assert gemma_route["model_override"] == "gemma-4-31b-it"
    assert gemma_route["endpoint_override"] == "http://127.0.0.1:18975/v1/chat/completions"
    assert gemma_route["effort"] == "medium"
    assert gemma_route["extra_req"] is None


def test_swarm_ask_accepts_endpoint_override() -> None:
    """Swarm.ask exposes endpoint_override alongside model_override."""
    sig = inspect.signature(apex_swarm.Swarm.ask)
    assert "endpoint_override" in sig.parameters
    assert "model_override" in sig.parameters


def test_orthogonal_rescue_supports_cheap_glm53_flash() -> None:
    """Cheap GLM-5.3-Flash-2 (21x cheaper than Kimi K3) gets direct-primary routing & medium effort."""
    route = apex_swarm.resolve_orthogonal_rescue_route(
        round_idx=2,
        rep_prompt="STRUCTURAL MECHANISM PIVOT: Byzantine n=7 consensus.",
        rescue_used=0,
        rescue_model="glm-5-3-flash-2",
        fallback_endpoint="http://127.0.0.1:18944/v1/chat/completions",
    )
    assert route is not None
    assert route["model_override"] == "glm-5-3-flash-2"
    assert route["effort"] == "medium"
    assert route["extra_req"] == {"x_apex_direct_primary": True}


def test_cheap_orthogonal_ddw_lanes_zero_overhead_on_general() -> None:
    """Normal coding/chat tasks (`general`) trigger ZERO extra cheap triad lanes."""
    cfg = apex_swarm.resolve_cheap_orthogonal_ddw_lanes(
        archetype_value="general",
        primary_model="muse-spark-open-816b-a42b-nvfp4",
        specialist_model="beam-1-0-501b-a23b-nvfp4-v2",
        fast_model="deepseek-v4-1-flash-1017",
        has_parallel_specialist=True,
    )
    assert cfg["active"] is False
    assert cfg["specialist_effort"] is None
    assert cfg["extra_lanes"] == []


def test_cheap_orthogonal_ddw_lanes_activates_triad_on_hardcore_archetypes() -> None:
    """Blind-oracle archetypes activate Beam medium + DS4.1-Flash medium + GLM-5.3-Flash-2."""
    ctrl = apex_swarm.resolve_cheap_orthogonal_ddw_lanes(
        archetype_value="closed_loop_controller",
        primary_model="muse-spark-open-816b-a42b-nvfp4",
        specialist_model="beam-1-0-501b-a23b-nvfp4-v2",
        fast_model="deepseek-v4-1-flash-1017",
        has_parallel_specialist=True,
    )
    assert ctrl["active"] is True
    assert ctrl["specialist_effort"] == "medium"
    models = [x["model"] for x in ctrl["extra_lanes"]]
    assert "deepseek-v4-1-flash-1017" in models
    assert "glm-5-3-flash-2" in models
    assert all(x["extra_req"].get("x_apex_direct_primary") is True and 0.15 <= x["extra_req"].get("temperature", 0) <= 0.35 and x.get("direct") is True for x in ctrl["extra_lanes"])
    assert ctrl["specialist_samples"] == 3

    bft = apex_swarm.resolve_cheap_orthogonal_ddw_lanes(
        archetype_value="distributed_protocol",
        primary_model="muse-spark-open-816b-a42b-nvfp4",
        specialist_model="beam-1-0-501b-a23b-nvfp4-v2",
        fast_model="deepseek-v4-1-flash-1017",
        has_parallel_specialist=True,
    )
    assert bft["active"] is True
    assert bft["specialist_effort"] == "medium"
    # On distributed BFT, GLM-5.3-Flash-2 (9.10 on HC7!) is injected without redundant DS4.1 timeout lane
    assert [x["model"] for x in bft["extra_lanes"]] == ["glm-5-3-flash-2", "glm-5-3-flash-2"]
    assert bft["specialist_samples"] == 1


def test_sim_verify_v2_adversarial_multiworld_prompt() -> None:
    """SimVerify v2 prompt requires adversarial multi-world stress matrix & worst-2 quartile scoring."""
    from inkling_lab import sim_verify

    p_ctrl = sim_verify.build_simulator_prompt("adaptive controller with tipping point", sim_verify.PromptArchetype.CLOSED_LOOP_CONTROLLER, 0)
    assert "Adversarial Multi-World" in p_ctrl
    assert "worst-2" in p_ctrl.lower() or "sorted(world_scores)[:2]" in p_ctrl

    p_bft = sim_verify.build_simulator_prompt("byzantine n=7 quorum view_change", sim_verify.PromptArchetype.DISTRIBUTED_PROTOCOL, 0)
    assert "double leader crash" in p_bft.lower()
    assert "equivocation" in p_bft.lower()


def test_blind_unknown_dynamics_guard() -> None:
    """Blind unknown-physics prompts engage anti-synthetic-overfit guard; BFT protocols do NOT."""
    from inkling_lab import sim_verify

    assert sim_verify.is_blind_unknown_dynamics(
        "Design an online controller for a blind tipping point with unknown parameters and non-stationary drift."
    ) is True
    assert sim_verify.is_blind_unknown_dynamics(
        "Implement a Byzantine fault-tolerant consensus protocol with n=7, f=2, quorum view_change, and leader equivocation."
    ) is False
