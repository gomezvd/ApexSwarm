"""Unit + real-screenshot Metal MPS tests for Phase 3 SigLIP Visual Reward Model & Visual Backtracking."""
from __future__ import annotations

import glob
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab import visual_reward_model as vrm
from inkling_lab import visual_taste_refiner as vtr


def test_vrm_calibration_and_weak_composition_thresholds() -> None:
    # Empirically calibrated mapping: v5.6 (~0.015) -> ~35 (weak), inkling_small (~0.028) -> ~51 (weak),
    # v5.7.2 (~0.045) -> ~71 (strong), Gold Bar (~0.049) -> ~75 (strong)
    s_v56 = vrm.calibrate_ui_craft_margin_to_100(0.0147)
    s_ink = vrm.calibrate_ui_craft_margin_to_100(0.0286)
    s_572 = vrm.calibrate_ui_craft_margin_to_100(0.0455)
    s_gold = vrm.calibrate_ui_craft_margin_to_100(0.0489)
    assert s_v56 < s_ink < s_572 < s_gold
    assert vrm.is_weak_composition_score(s_v56) is True
    assert vrm.is_weak_composition_score(s_ink) is True
    assert vrm.is_weak_composition_score(s_572) is False
    assert vrm.is_weak_composition_score(s_gold) is False


def test_vrm_env_kill_switch_disables_cleanly(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("APEX_VISUAL_REWARD_MODEL", "0")
    assert vrm.is_visual_reward_model_enabled() is False
    res = vrm.score_screenshot_bytes(b"fake")
    assert res.available is False


def test_visual_taste_audit_rank_key_and_backtracking_prompt() -> None:
    weak = vtr.VisualTasteAudit(
        ok=True, craft_index_100=88.0, ao_score=8.0, js_error_count=0,
        canvas_is_dead=False, visual_reward_100=41.0, weak_composition_vrm=True,
    )
    strong = vtr.VisualTasteAudit(
        ok=True, craft_index_100=88.0, ao_score=8.0, js_error_count=0,
        canvas_is_dead=False, visual_reward_100=78.0, weak_composition_vrm=False,
    )
    assert weak.is_ship_ready is False
    assert strong.is_ship_ready is True
    assert strong.rank_key() > weak.rank_key()

    msgs = vtr.build_refinement_prompt(
        "Create a Braun Dieter Rams synthesizer",
        "<!DOCTYPE html><html><body><div>sparse</div></body></html>",
        weak,
        1,
        visual_backtrack_mode=True,
    )
    assert "VISUAL BACKTRACKING" in msgs[0]["content"]
    assert "41.0/100" in msgs[1]["content"]


def test_siglip_vrm_real_screenshots_pairwise_accuracy() -> None:
    base = REPO_ROOT / "benchmarks"
    g_gold = sorted(glob.glob(str(base / "taste_gold_bar_5htmls/H*_init.png")))
    g_572 = sorted(glob.glob(str(base / "five_htmls_cloud_v572/H*_init.png")))
    g_56 = sorted(glob.glob(str(base / "five_htmls_cloud_v56/H*_init.png")))
    if not (len(g_gold) == 5 and len(g_572) == 5 and len(g_56) == 5):
        pytest.skip("Real benchmark screenshots not present locally")

    sc_gold = [vrm.score_screenshot_path(p) for p in g_gold]
    sc_572 = [vrm.score_screenshot_path(p) for p in g_572]
    sc_56 = [vrm.score_screenshot_path(p) for p in g_56]
    if not all(x.available for x in sc_gold + sc_572 + sc_56):
        pytest.skip("SigLIP model not cached/available offline")

    assert sum(1 for a, b in zip(sc_gold, sc_56) if a.visual_reward_100 > b.visual_reward_100) == 5
    assert sum(1 for a, b in zip(sc_572, sc_56) if a.visual_reward_100 > b.visual_reward_100) == 5
