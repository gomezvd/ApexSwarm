"""Unit tests for ApexSwarm/scripts/apex_verify_guards.py (Block 1)."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import apex_verify_guards as avg


def test_probe_sandbox_packages_and_guidance():
    avail, missing = avg.probe_sandbox_packages(force_refresh=True)
    assert isinstance(avail, list)
    assert isinstance(missing, list)
    assert set(avail).isdisjoint(set(missing))
    assert set(avail) | set(missing) == set(avg.SCIENTIFIC_PACKAGES)

    guidance = avg.get_sandbox_package_guidance(force_refresh=True)
    assert "Available Python packages:" in guidance
    if missing:
        assert "NOT installed (do NOT import):" in guidance
        for pkg in missing:
            assert pkg in guidance


def test_extract_int_bounds_english_and_spanish():
    assert avg.extract_int_bounds("Find the remainder when N is divided by 1000.") == (0, 999)
    assert avg.extract_int_bounds("Compute the answer modulo 998244353.") == (0, 998244352)
    assert avg.extract_int_bounds("Find an integer between 10 and 250.") == (10, 250)
    assert avg.extract_int_bounds("Given 1 <= k <= 50, find k.") == (1, 50)
    assert avg.extract_int_bounds("Encuentra el resto al dividir S entre 1000.") == (0, 999)
    assert avg.extract_int_bounds("Encuentra un entero entre 5 y 20.") == (5, 20)
    assert avg.extract_int_bounds("What is the capital of France?") is None


def test_check_answer_format_gate_rejects_bad_values():
    aime_prob = "Find the remainder when the number of valid sequences is divided by 1000."
    assert avg.check_answer_format_gate(aime_prob, 42) == ""
    assert avg.check_answer_format_gate(aime_prob, "0") == ""
    assert avg.check_answer_format_gate(aime_prob, 999) == ""
    assert "outside the required range [0, 999]" in avg.check_answer_format_gate(aime_prob, 1000)
    assert "outside the required range [0, 999]" in avg.check_answer_format_gate(aime_prob, -1)
    assert "expected an exact integer" in avg.check_answer_format_gate(aime_prob, "3.14")
    assert "non-finite" in avg.check_answer_format_gate(aime_prob, float("nan"))
    assert "non-finite" in avg.check_answer_format_gate(aime_prob, float("inf"))
    assert "placeholder" in avg.check_answer_format_gate(aime_prob, "...")
    assert "multi-number stdout dump" in avg.check_answer_format_gate(aime_prob, "7 0.44239 12")
    assert "rambling prose" in avg.check_answer_format_gate(aime_prob, "word " * 40)


def test_check_answer_format_gate_structured_json_and_fractions():
    prob_frac = "Find the probability as a simplified fraction p/q."
    assert avg.check_answer_format_gate(prob_frac, "3/7") == ""
    assert avg.check_answer_format_gate("Output space-separated integers.", "1 2 3") == ""

    # Structured dict answers used by ApexSwarm JSON mode
    aime_prob = "Find the remainder when N is divided by 1000."
    assert avg.check_answer_format_gate(aime_prob, {"answer": 256}) == ""
    assert "outside the required range" in avg.check_answer_format_gate(aime_prob, {"answer": 1500})
    assert avg.check_answer_format_gate(aime_prob, {"status": "ok", "count": 5}) == ""
    assert "non-finite" in avg.check_answer_format_gate(aime_prob, {"x": math.nan})
    assert "placeholder" in avg.check_answer_format_gate(aime_prob, {"x": "TODO"})
    assert "empty JSON object" in avg.check_answer_format_gate(aime_prob, {})


def test_build_mpmath_numeric_prompt():
    p = avg.build_mpmath_numeric_prompt("Find the minimum of f(x) = x^4 - 3x + 1.", schema_hint='{"answer": 0}')
    assert "mp.dps = 50" in p
    assert "Available Python packages:" in p
    assert "OUTPUT SCHEMA:" in p
    assert "x^4 - 3x + 1" in p


def test_wilson_ci_and_mcnemar_exact():
    lo0, hi0 = avg.wilson_ci_95(0, 30)
    assert lo0 == 0.0 and 0.0 < hi0 < 0.2
    lo1, hi1 = avg.wilson_ci_95(30, 30)
    assert hi1 == 1.0 and 0.85 < lo1 < 1.0
    assert avg.wilson_ci_95(0, 0) == (0.0, 0.0)

    # Known exact McNemar values: +11/-0 -> 2 / 2^11 = 0.0009765625
    assert abs(avg.mcnemar_exact_p(11, 0) - (2 / 2048)) < 1e-12
    # +3/-0 -> 2 / 8 = 0.25
    assert abs(avg.mcnemar_exact_p(3, 0) - 0.25) < 1e-12
    # +1/-1 -> 1.0
    assert avg.mcnemar_exact_p(1, 1) == 1.0
    assert avg.mcnemar_exact_p(0, 0) == 1.0


def test_evaluate_promotion_gate_accept_and_reject():
    base = {f"p{i}": (i < 15) for i in range(30)}
    # +3/-0: accepted (zero regressions + positive net gain)
    cand_good = dict(base)
    cand_good["p15"] = cand_good["p16"] = cand_good["p17"] = True
    dec_good = avg.evaluate_promotion_gate(base_primary=base, cand_primary=cand_good)
    assert dec_good.accepted is True
    assert dec_good.primary.n01_fixed == 3
    assert dec_good.primary.n10_broken == 0

    # +1/-1: rejected (net gain 0 + regression not significant)
    cand_flat = dict(base)
    cand_flat["p15"] = True
    cand_flat["p0"] = False
    dec_flat = avg.evaluate_promotion_gate(base_primary=base, cand_primary=cand_flat)
    assert dec_flat.accepted is False
    assert any("net gain" in r for r in dec_flat.reasons)

    # +2/-1: rejected because p=1.0 > 0.05 with 1 regression
    cand_noisy = dict(base)
    cand_noisy["p15"] = cand_noisy["p16"] = True
    cand_noisy["p0"] = False
    dec_noisy = avg.evaluate_promotion_gate(base_primary=base, cand_primary=cand_noisy)
    assert dec_noisy.accepted is False
    assert any("not statistically significant" in r for r in dec_noisy.reasons)

    # Secondary regression blocks promotion even if primary improved
    sec_base = {"s1": True, "s2": True}
    sec_cand = {"s1": True, "s2": False}
    dec_sec = avg.evaluate_promotion_gate(
        base_primary=base,
        cand_primary=cand_good,
        base_secondary=sec_base,
        cand_secondary=sec_cand,
    )
    assert dec_sec.accepted is False
    assert any("secondary" in r for r in dec_sec.reasons)


def test_load_outcomes_json_and_cli(tmp_path: Path):
    base_p = tmp_path / "base.json"
    cand_p = tmp_path / "cand.json"
    base_p.write_text(json.dumps({"results": [{"id": f"t{i}", "passed": i < 5} for i in range(10)]}), encoding="utf-8")
    cand_p.write_text(json.dumps({"results": [{"id": f"t{i}", "passed": i < 8} for i in range(10)]}), encoding="utf-8")

    assert avg.main(["--base", str(base_p), "--cand", str(cand_p), "--json"]) == 0
    assert avg.main(["--base", str(cand_p), "--cand", str(base_p), "--json"]) == 1
