"""Unit tests for Phase 2 Multi-Family Idea Crossover (A (+) B > max(A, B))."""
from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import apex_v4_arena
from inkling_lab import creative_evolve as ce


def test_normalize_family_tag_groups_all_cloud_and_local_families() -> None:
    assert apex_v4_arena.normalize_family_tag("beam-1-0-501b-a23b-nvfp4-v2#0") == "beam"
    assert apex_v4_arena.normalize_family_tag("beam-1-0-501b-a23b-nvfp4-v2#2") == "beam"
    assert apex_v4_arena.normalize_family_tag("muse-spark-open-816b-a42b-nvfp4") == "muse"
    assert apex_v4_arena.normalize_family_tag("deepseek-v4-1-flash-1017") == "deepseek"
    assert apex_v4_arena.normalize_family_tag("glm-5-3-flash-2") == "glm"
    assert apex_v4_arena.normalize_family_tag("thinkingmachines/Inkling-2-Mini") == "inkling"
    assert apex_v4_arena.normalize_family_tag("qwen38-27b-q4g64-dflash2") == "qwen"


def test_select_complementary_crossover_partner_picks_orthogonal_family_with_max_world_gain() -> None:
    # Candidate 0 (beam): strong overall [0.9, 0.9, 0.2, 0.85, 0.9]
    # Candidate 1 (beam#1): SAME family -> MUST be skipped even if strong on world 2!
    # Candidate 2 (muse): weak everywhere [0.5, 0.5, 0.25, 0.5, 0.5]
    # Candidate 3 (deepseek): orthogonal family, shines on world 2 [0.6, 0.6, 0.95, 0.7, 0.6] -> comp_gain=0.75!
    pair = apex_v4_arena.select_complementary_crossover_partner(
        chosen_idx=0,
        viable_indices=[0, 1, 2, 3],
        origin_models=[
            "beam-1-0-501b#0",
            "beam-1-0-501b#1",
            "muse-spark-open-816b",
            "deepseek-v4-1-flash-1017",
        ],
        cand_world_vectors=[
            [0.90, 0.90, 0.20, 0.85, 0.90],
            [0.85, 0.85, 0.99, 0.85, 0.85],
            [0.50, 0.50, 0.25, 0.50, 0.50],
            [0.60, 0.60, 0.95, 0.70, 0.60],
        ],
        unit_vecs=[(True, True), (True, True), (True, True), (True, True)],
    )
    assert pair is not None
    assert pair["partner_idx"] == 3
    assert pair["spine_family"] == "beam"
    assert pair["partner_family"] == "deepseek"
    assert pair["comp_gain"] == 0.75
    assert pair["weak_worlds"] == [2]


def test_select_complementary_partner_returns_none_when_spine_dominates_every_world() -> None:
    pair = apex_v4_arena.select_complementary_crossover_partner(
        chosen_idx=0,
        viable_indices=[0, 1],
        origin_models=["beam-1-0-501b#0", "glm-5-3-flash-2"],
        cand_world_vectors=[
            [0.95, 0.92, 0.90, 0.94, 0.91],
            [0.80, 0.85, 0.88, 0.70, 0.82],
        ],
        unit_vecs=[(True, True), (True, True)],
        min_comp_gain=0.08,
    )
    assert pair is None


def test_should_promote_crossover_child_strictly_monotonic() -> None:
    va = [0.90, 0.90, 0.20, 0.85, 0.90]
    vb = [0.60, 0.60, 0.95, 0.70, 0.60]

    # Case 1: True synergy A (+) B > max(A, B) with zero tail regression -> PROMOTE!
    ok, reason, _ = apex_v4_arena.should_promote_crossover_child(
        child_syntax_ok=True,
        child_unsafe=False,
        child_unit_passes=3,
        parent_a_unit_passes=3,
        child_worlds=[0.90, 0.90, 0.88, 0.85, 0.90],
        parent_a_worlds=va,
        parent_b_worlds=vb,
    )
    assert ok is True
    assert reason.startswith("promote:strict_superior")

    # Case 2: Equal or slightly worse than parent A -> REJECT (zero regression!)
    ok2, reason2, _ = apex_v4_arena.should_promote_crossover_child(
        child_syntax_ok=True,
        child_unsafe=False,
        child_unit_passes=3,
        parent_a_unit_passes=3,
        child_worlds=[0.90, 0.90, 0.21, 0.85, 0.90],
        parent_a_worlds=va,
        parent_b_worlds=vb,
    )
    assert ok2 is False
    assert "cvar_not_superior" in reason2

    # Case 3: Unit test regression -> REJECT!
    ok3, reason3, _ = apex_v4_arena.should_promote_crossover_child(
        child_syntax_ok=True,
        child_unsafe=False,
        child_unit_passes=2,
        parent_a_unit_passes=3,
        child_worlds=[0.99, 0.99, 0.99, 0.99, 0.99],
        parent_a_worlds=va,
        parent_b_worlds=vb,
    )
    assert ok3 is False
    assert "unit_regression" in reason3

    # Case 4: Tail collapse (destroys worst world) -> REJECT!
    ok4, reason4, _ = apex_v4_arena.should_promote_crossover_child(
        child_syntax_ok=True,
        child_unsafe=False,
        child_unit_passes=3,
        parent_a_unit_passes=3,
        child_worlds=[0.99, 0.99, 0.99, 0.99, 0.05],
        parent_a_worlds=[0.70, 0.70, 0.70, 0.70, 0.70],
        parent_b_worlds=[0.60, 0.60, 0.60, 0.60, 0.60],
    )
    assert ok4 is False
    assert "tail_drop" in reason4 or "cvar_not_superior" in reason4


def test_map_elites_archive_prefers_distinct_model_family_for_crossover() -> None:
    arch = ce.MAPElitesArchive()
    arch.insert(
        ce.EliteCandidate(
            cand_id="A", generation=0, content="spine", axis_name="AX_A",
            fitness=0.90, simplicity_bin=True, novelty_bin=False, model_family="muse",
        )
    )
    # Same family at max Manhattan distance (2)
    arch.insert(
        ce.EliteCandidate(
            cand_id="D_same_fam", generation=0, content="same", axis_name="AX_D",
            fitness=0.88, simplicity_bin=False, novelty_bin=True, model_family="muse",
        )
    )
    # Distinct family at Manhattan distance (1) -> should be prioritized for cross-family recombination!
    arch.insert(
        ce.EliteCandidate(
            cand_id="B_orth_fam", generation=0, content="orth", axis_name="AX_B",
            fitness=0.82, simplicity_bin=True, novelty_bin=True, model_family="beam",
        )
    )
    spine, partner = arch.select_crossover_pair()
    assert spine.cand_id == "A"
    assert partner.cand_id == "B_orth_fam"
