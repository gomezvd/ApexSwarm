"""Comprehensive unit tests for scripts/apex_longctx_swarm.py."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys

import pytest

_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS = _ROOT / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

import apex_longctx_swarm as lc


# ---------------------------------------------------------------------------
# Synthetic 100% Domain-Independent Multi-File Test Fixture (5-Hop Audit)
# ---------------------------------------------------------------------------

def _make_filler_module(name: str, count: int = 35) -> str:
    lines = [f'# === FILE: {name} ===', f'"""Utility archive module {name}."""']
    for i in range(count):
        lines.append(
            f"def archive_helper_{i:02d}(x: int, scale: int = {i + 2}) -> int:\n"
            f"    acc = (x * scale) + {i * 7 + 3}\n"
            f"    return acc ^ ((x + {i}) & 0xFF)\n"
        )
    return "\n".join(lines)


def _build_synthetic_5hop_repo_prompt(*, filler_modules: int = 6, funcs_per_filler: int = 35) -> str:
    """Build a realistic ~45K-70K char multi-file Python audit prompt with a 5-hop chain & red herrings."""
    instructions = (
        "Audit the multi-module Python shipping & customs codebase below. "
        "Ignore red-herring modules whose live implementation already matches the reference.\n"
        "There are TWO live bugs in TWO different files:\n"
        "- Bug 1: a live tariff calculator divides by the wrong scale factor and skips the tier tariff ceiling enforced in `quote_preview.py`.\n"
        "- Bug 2: a live delay surcharge function uses the wrong boundary operator against the inclusive grace threshold in `delay_spec.py`.\n\n"
        "Evaluate the exact corrected values for:\n"
        "`cargo_value_cents=4_000_000`, `tier='enterprise'`, `region='APAC_SEA'`, `year=2026`, `delay_minutes=45`,\n"
        "where `corrected_net_cents = cargo_value_cents - corrected_tariff_cents - corrected_delay_cents`.\n"
        "Return ONLY valid JSON:\n"
        '{"bug1_file": "...", "bug1_function": "...", "bug2_file": "...", "bug2_function": "...", '
        '"effective_permille_bps": int, "corrected_tariff_cents": int, '
        '"corrected_delay_cents": int, "corrected_net_cents": int}'
    )

    parts: list[str] = [instructions]

    # Filler modules before
    for fi in range(filler_modules // 2):
        parts.append(_make_filler_module(f"telemetry_dump_{fi:02d}.py", count=funcs_per_filler))

    # Hop 1: Base tariff rates
    parts.append(
        "# === FILE: base_rates.py ===\n"
        "BASE_RATE_TABLE = {'standard': 2500, 'enterprise': 1200}\n\n"
        "def get_base_permille_bps(tier: str) -> int:\n"
        "    return BASE_RATE_TABLE[tier]\n"
    )

    # Hop 2: Regional multipliers
    parts.append(
        "# === FILE: region_factors.py ===\n"
        "REGION_FACTORS = {('APAC_SEA', 2026): (5, 4), ('NA_WEST', 2026): (1, 1)}\n\n"
        "def get_region_factor(region: str, year: int) -> tuple[int, int]:\n"
        "    return REGION_FACTORS[(region, year)]\n"
    )

    # Hop 3: Effective rate combiner (imports Hop 1 + Hop 2)
    parts.append(
        "# === FILE: rate_resolver.py ===\n"
        "from base_rates import get_base_permille_bps\n"
        "from region_factors import get_region_factor\n\n"
        "def resolve_effective_permille_bps(tier: str, region: str, year: int) -> int:\n"
        "    base = get_base_permille_bps(tier)\n"
        "    num, den = get_region_factor(region, year)\n"
        "    return (base * num) // den\n"
    )

    # Hop 4: Tariff cap table
    parts.append(
        "# === FILE: cap_rules.py ===\n"
        "TIER_TARIFF_CAP_CENTS = {'standard': 20_000, 'enterprise': 5_000}\n\n"
        "def get_tariff_cap_cents(tier: str) -> int:\n"
        "    return TIER_TARIFF_CAP_CENTS[tier]\n"
    )

    # Delay spec (inclusive grace boundary!)
    parts.append(
        "# === FILE: delay_spec.py ===\n"
        "GRACE_MINUTES = 45\n"
        "DELAY_FLAT_CENTS = 1800\n\n"
        "def get_delay_spec(tier: str) -> tuple[int, int]:\n"
        "    # Delay <= GRACE_MINUTES (inclusive) incurs 0 surcharge.\n"
        "    return (GRACE_MINUTES, DELAY_FLAT_CENTS)\n"
    )

    # Reference preview module (correct!)
    parts.append(
        "# === FILE: quote_preview.py ===\n"
        "from rate_resolver import resolve_effective_permille_bps\n"
        "from cap_rules import get_tariff_cap_cents\n"
        "from delay_spec import get_delay_spec\n\n"
        "def preview_shipment_charges(cargo_value_cents: int, tier: str, region: str, year: int, delay_minutes: int) -> tuple[int, int]:\n"
        "    eff = resolve_effective_permille_bps(tier, region, year)\n"
        "    raw_tariff = (cargo_value_cents * eff) // 1_000_000\n"
        "    tariff = min(raw_tariff, get_tariff_cap_cents(tier))\n"
        "    grace, flat = get_delay_spec(tier)\n"
        "    delay_fee = flat if delay_minutes > grace else 0\n"
        "    return (tariff, delay_fee)\n"
    )

    # Red-herring module (looks scary with comments, actually completely correct!)
    parts.append(
        "# === FILE: customs_red_herring.py ===\n"
        "from cap_rules import get_tariff_cap_cents\n\n"
        "def audit_customs_rebate(cargo_value_cents: int, tier: str) -> int:\n"
        "    # Legacy rebate estimator (correct, not part of live tariff bug)\n"
        "    cap = get_tariff_cap_cents(tier)\n"
        "    return min(cap, cargo_value_cents // 1000)\n"
    )

    # Hop 5A: LIVE BUG 1 (divides by 100_000 instead of 1_000_000 AND omits cap!)
    bug1_lines = [
        "# === FILE: live_tariff_engine.py ===",
        "from rate_resolver import resolve_effective_permille_bps",
        "from cap_rules import get_tariff_cap_cents",
        "",
        "def compute_live_tariff_cents(cargo_value_cents: int, tier: str, region: str, year: int) -> int:",
        "    eff = resolve_effective_permille_bps(tier, region, year)",
        "    _ = get_tariff_cap_cents(tier)",
        "    return (cargo_value_cents * eff) // 100_000",
        "",
    ]
    for k in range(18):
        bug1_lines.append(f"def tariff_pad_helper_{k:02d}(v: int) -> int:\n    return v + {k}\n")
    parts.append("\n".join(bug1_lines))

    # Hop 5B: LIVE BUG 2 (uses >= instead of > against inclusive GRACE_MINUTES!)
    parts.append(
        "# === FILE: live_delay_charger.py ===\n"
        "from delay_spec import get_delay_spec\n\n"
        "def compute_live_delay_cents(tier: str, delay_minutes: int) -> int:\n"
        "    grace, flat = get_delay_spec(tier)\n"
        "    return flat if delay_minutes >= grace else 0\n"
    )

    # Filler modules after
    for fi in range(filler_modules // 2, filler_modules):
        parts.append(_make_filler_module(f"batch_archive_{fi:02d}.py", count=funcs_per_filler))

    return "\n\n".join(parts)


# Expected ground truth for synthetic 5-hop fixture:
# base('enterprise')=1200, region('APAC_SEA', 2026)=(5,4) -> eff = 1200*5//4 = 1500
# raw_tariff = (4_000_000 * 1500) // 1_000_000 = 6000; cap('enterprise')=5000 -> corrected_tariff_cents = 5000
# delay_minutes=45 == grace=45 (inclusive) -> corrected_delay_cents = 0
# corrected_net_cents = 4_000_000 - 5000 - 0 = 3_995_000
_TRUE_5HOP_ANSWER = {
    "bug1_file": "live_tariff_engine.py",
    "bug1_function": "compute_live_tariff_cents",
    "bug2_file": "live_delay_charger.py",
    "bug2_function": "compute_live_delay_cents",
    "effective_permille_bps": 1500,
    "corrected_tariff_cents": 5000,
    "corrected_delay_cents": 0,
    "corrected_net_cents": 3_995_000,
}


# ---------------------------------------------------------------------------
# 1. Segment Parsing & Import/Call Dependency Graph Indexing
# ---------------------------------------------------------------------------

def test_parse_multi_file_and_build_dependency_graph():
    prompt = _build_synthetic_5hop_repo_prompt(filler_modules=4, funcs_per_filler=12)
    segs = lc.parse_context_segments(prompt)
    non_pre = [s for s in segs if s.kind != "preamble"]
    seg_ids = {s.seg_id for s in non_pre}

    assert "base_rates.py" in seg_ids
    assert "rate_resolver.py" in seg_ids
    assert "live_tariff_engine.py" in seg_ids
    assert "live_delay_charger.py" in seg_ids
    assert len(non_pre) == 13  # 4 fillers + 9 repo modules

    idx = lc.build_context_index(prompt, segs)
    # Multi-hop import edges resolved deterministically
    assert "base_rates.py" in idx.adjacency_out["rate_resolver.py"]
    assert "region_factors.py" in idx.adjacency_out["rate_resolver.py"]
    assert "rate_resolver.py" in idx.adjacency_out["live_tariff_engine.py"]
    assert "cap_rules.py" in idx.adjacency_out["live_tariff_engine.py"]
    assert "delay_spec.py" in idx.adjacency_out["live_delay_charger.py"]
    # Reverse incoming edges resolve callers/consumers from spec modules
    assert "live_delay_charger.py" in idx.adjacency_in["delay_spec.py"]
    assert "quote_preview.py" in idx.adjacency_in["delay_spec.py"]

    # Constants & definitions indexed accurately
    assert "compute_live_tariff_cents" in idx.symbol_to_segments
    assert idx.symbol_to_segments["compute_live_tariff_cents"] == ["live_tariff_engine.py"]
    assert ("delay_spec.py", "45") in idx.constant_to_values["GRACE_MINUTES"]

    # Pure isolated filler modules flagged as boilerplate; live modules with padding helpers NOT flagged
    assert idx.segment_by_id["telemetry_dump_00.py"].is_likely_boilerplate is True
    assert idx.segment_by_id["live_tariff_engine.py"].is_likely_boilerplate is False
    assert len(idx.segment_by_id["live_tariff_engine.py"].boilerplate_defs) == 18


def test_parse_alternate_segment_formats():
    # Format A: `--- path ---` headers + trailing question epilogue
    dash_prompt = (
        "--- auth.py ---\n"
        "TOKEN_TTL = 300\n"
        "def verify_token(age: int) -> bool:\n"
        "    return age <= TOKEN_TTL\n\n"
        "--- gateway.py ---\n"
        "from auth import verify_token\n"
        "def allow_request(age: int) -> bool:\n"
        "    return verify_token(age)\n\n"
        "Question: What is TOKEN_TTL in auth.py?\n"
    )
    idx_dash = lc.build_context_index(dash_prompt)
    assert {s.seg_id for s in idx_dash.segments} == {"auth.py", "gateway.py"}
    assert "auth.py" in idx_dash.adjacency_out["gateway.py"]
    assert "TOKEN_TTL" in idx_dash.task_instructions

    # Format B: Markdown sections
    md_prompt = (
        "Audit the spec below.\n\n"
        "## Section 1: Rate Limits\n"
        "MAX_RPS = 120\n\n"
        "## Section 2: Retry Policy\n"
        "MAX_RETRIES = 3\n\n"
        "## Section 3: Error Codes\n"
        "ERR_THROTTLED = 429\n"
    )
    segs_md = lc.parse_context_segments(md_prompt)
    assert len([s for s in segs_md if s.kind == "section"]) == 3

    # Format C: XML <file path="..."> tags
    xml_prompt = (
        "Inspect these modules:\n"
        '<file path="src/calc.py">\n'
        "SCALE = 100\n"
        "def f(x): return x * SCALE\n"
        "</file>\n"
        '<file path="src/main.py">\n'
        "from calc import f\n"
        "def run(): return f(5)\n"
        "</file>\n"
    )
    idx_xml = lc.build_context_index(xml_prompt)
    assert "src/calc.py" in idx_xml.segment_by_id
    assert "src/calc.py" in idx_xml.adjacency_out["src/main.py"]


# ---------------------------------------------------------------------------
# 2. Classification, Conservative Token Estimation & Zero-Loss Input Guard
# ---------------------------------------------------------------------------

def test_token_estimation_and_long_context_detection():
    repo_prompt = _build_synthetic_5hop_repo_prompt(filler_modules=6, funcs_per_filler=35)
    # Code-heavy text must use conservative ~2.2 chars/tok (never underestimating by 25%)
    est_tok = lc.estimate_prompt_tokens(repo_prompt)
    assert est_tok >= int(len(repo_prompt) / 2.3)

    prof = lc.detect_long_context_audit(repo_prompt, contract="Return JSON only.")
    assert prof.is_long_context is True
    assert prof.is_structured_audit is True
    assert prof.context_kind == "multi_file_code"
    assert prof.has_executable_code is True
    assert prof.has_quantitative_rules is True
    assert prof.requires_json_output is True
    assert prof.disable_shallow_fast_hit is True
    assert prof.protect_active_input_from_compaction is True

    short_prof = lc.detect_long_context_audit("What is 2 + 2?")
    assert short_prof.is_long_context is False
    assert short_prof.is_structured_audit is False
    assert short_prof.context_kind == "short"


def test_zero_loss_active_input_compaction_guard():
    big_doc = _build_synthetic_5hop_repo_prompt(filler_modules=2, funcs_per_filler=10)
    # Single-turn messages: NOTHING is eligible for lossy compaction!
    single_turn = [
        {"role": "system", "content": "Return JSON."},
        {"role": "user", "content": big_doc},
    ]
    assert lc.filter_compactable_history_indices(single_turn) == []

    # Multi-turn history: ONLY older messages strictly before active user request are compactable
    multi_turn = [
        {"role": "system", "content": "You are a helpful auditor."},
        {"role": "user", "content": "Old turn 1 question"},
        {"role": "assistant", "content": "Old turn 1 verbose answer"},
        {"role": "tool", "content": "Old tool dump " + ("x" * 4000)},
        {"role": "user", "content": big_doc},
    ]
    compactable = lc.filter_compactable_history_indices(multi_turn, keep_recent_non_system=2)
    assert 4 not in compactable  # Active user message NEVER compactable
    assert 0 not in compactable  # System message NEVER compactable
    assert set(compactable) == {1, 2}

    # Guard automatically restores active user document if a compactor accidentally truncated it
    mutated = [
        {"role": "system", "content": "Return JSON."},
        {"role": "user", "content": big_doc[:1500] + " ... [compacted] ..."},
    ]
    guarded = lc.guard_messages_no_lossy_active_compaction(single_turn, mutated)
    assert guarded[-1]["content"] == big_doc


# ---------------------------------------------------------------------------
# 3. KV-Safe Lane Budgeting
# ---------------------------------------------------------------------------

def test_kv_safe_lane_budgeting_tiers():
    # Small prompt -> full lanes, no prefix warm required, no specialist slicing
    b_small = lc.compute_kv_safe_lane_budget(
        prompt_tokens=600, max_context=65536, requested_lanes=8, specialist_max_context=24576
    )
    assert b_small.safe_parallel_lanes == 8
    assert b_small.warm_prefix_first is False
    assert b_small.use_sliced_specialist is False
    assert b_small.use_sliced_primary is False

    # 28K prompt on 65K ctx -> warm prefix + capped parallel lanes + sliced specialist!
    b_28k = lc.compute_kv_safe_lane_budget(
        prompt_tokens=28000, max_context=65536, requested_lanes=8, specialist_max_context=24576
    )
    assert b_28k.warm_prefix_first is True
    assert b_28k.safe_parallel_lanes <= 2
    assert b_28k.min_reasoning_effort == "medium"
    assert b_28k.use_sliced_specialist is True
    assert b_28k.use_sliced_primary is False
    assert b_28k.specialist_slice_max_chars <= int(24576 * 2.15)
    assert b_28k.plan_lanes == 0

    # 36K prompt on 32K ctx (48GB hardware) -> serialized primary + clean-room primary slice fallback!
    b_32k_ovf = lc.compute_kv_safe_lane_budget(
        prompt_tokens=36000, max_context=32768, requested_lanes=8, specialist_max_context=24576
    )
    assert b_32k_ovf.warm_prefix_first is True
    assert b_32k_ovf.safe_parallel_lanes == 1
    assert b_32k_ovf.use_sliced_primary is True
    assert b_32k_ovf.primary_slice_max_chars > 6000

    # Explicit KV pool budget enforces tighter concurrency cap
    b_pool = lc.compute_kv_safe_lane_budget(
        prompt_tokens=10000,
        max_context=65536,
        requested_lanes=8,
        kv_pool_budget_tokens=22000,
    )
    assert b_pool.safe_parallel_lanes <= 2


# ---------------------------------------------------------------------------
# 4. Specialist Relevance Slicing with Multi-Hop Neighbor Expansion
# ---------------------------------------------------------------------------

def test_specialist_slicing_retains_5hop_chain_within_budget():
    prompt = _build_synthetic_5hop_repo_prompt(filler_modules=8, funcs_per_filler=45)
    assert len(prompt) > 45000

    idx = lc.build_context_index(prompt)
    max_chars = 16000
    # Wave-1 candidate mentions red herring AND live_tariff_engine.py
    wave1_hint = json.dumps({
        "bug1_file": "customs_red_herring.py",
        "bug1_function": "audit_customs_rebate",
        "bug2_file": "live_delay_charger.py",
        "bug2_function": "compute_live_delay_cents",
    })
    sl = lc.slice_relevant_segments_for_specialist(
        idx,
        question=idx.task_instructions,
        candidate_texts=[wave1_hint],
        max_chars=max_chars,
        max_hops=2,
    )

    assert sl.sliced_chars <= max_chars
    assert len(sl.sliced_prompt) <= max_chars
    # Critical 5-hop files MUST ALL be retained verbatim!
    for critical_file in (
        "base_rates.py",
        "region_factors.py",
        "rate_resolver.py",
        "cap_rules.py",
        "delay_spec.py",
        "quote_preview.py",
        "live_tariff_engine.py",
        "live_delay_charger.py",
    ):
        assert critical_file in sl.included_segments, f"Missing critical hop: {critical_file}"

    # Pure boilerplate fillers must be omitted!
    assert any(f.startswith("telemetry_dump_") for f in sl.omitted_segments)
    assert any(f.startswith("batch_archive_") for f in sl.omitted_segments)
    # Full task instructions preserved intact
    assert "corrected_net_cents = cargo_value_cents - corrected_tariff_cents - corrected_delay_cents" in sl.sliced_prompt


# ---------------------------------------------------------------------------
# 5. Deterministic Evidence Grounding & Red-Herring Hallucination Penalty
# ---------------------------------------------------------------------------

def test_evidence_grounding_penalizes_hallucinations_and_math_drift():
    prompt = _build_synthetic_5hop_repo_prompt(filler_modules=2, funcs_per_filler=10)
    idx = lc.build_context_index(prompt)

    grounded_json = json.dumps(_TRUE_5HOP_ANSWER)
    rep_good = lc.verify_candidate_claims_against_context(
        grounded_json, idx, candidate_id="good", source_family="specialist"
    )
    assert rep_good.critical_issue_count == 0
    assert rep_good.grounding_score >= 0.90
    assert len(rep_good.verified_colocations) == 2
    assert len(rep_good.arithmetic_checks_passed) == 1

    # Candidate A: fluent hallucinated file + wrong function + broken mental math (`4M - 5K = 3.5M`)
    hallucinated_json = json.dumps({
        "bug1_file": "phantom_tariff_service.py",
        "bug1_function": "nonexistent_fee_calc",
        "bug2_file": "live_delay_charger.py",
        "bug2_function": "compute_live_tariff_cents",  # wrong file-symbol pairing!
        "effective_permille_bps": 1500,
        "corrected_tariff_cents": 5000,
        "corrected_delay_cents": 0,
        "corrected_net_cents": 3_500_000,  # violates 4_000_000 - 5000 - 0 = 3_995_000!
    })
    rep_bad = lc.verify_candidate_claims_against_context(
        hallucinated_json, idx, candidate_id="bad", source_family="primary"
    )
    assert "phantom_tariff_service.py" in rep_bad.hallucinated_files
    assert "nonexistent_fee_calc" in rep_bad.hallucinated_symbols
    assert ("live_delay_charger.py", "compute_live_tariff_cents") in rep_bad.file_symbol_mismatches
    assert len(rep_bad.arithmetic_checks_failed) == 1
    assert rep_bad.critical_issue_count >= 4
    assert rep_bad.grounding_score < 0.30

    # Even if 2 ungrounded lanes repeat the hallucinated answer, ranking MUST pick the 1 grounded answer!
    ranking = lc.rank_long_context_candidates(
        [
            lc.CandidateEntry("p0", hallucinated_json, source_family="primary"),
            lc.CandidateEntry("p1", hallucinated_json, source_family="primary"),
            lc.CandidateEntry("s0", grounded_json, source_family="specialist"),
        ],
        idx,
    )
    assert ranking.winner is not None
    assert ranking.winner.representative.candidate_id == "s0"
    assert ranking.has_conflict is True
    assert "bug1_file" in ranking.disagreed_fields
    assert "corrected_net_cents" in ranking.disagreed_fields


def test_prose_constant_mismatch_detection():
    prompt = _build_synthetic_5hop_repo_prompt(filler_modules=2, funcs_per_filler=8)
    idx = lc.build_context_index(prompt)
    prose_bad = (
        "In `delay_spec.py`, `GRACE_MINUTES = 999` and `compute_live_delay_cents` is inside `cap_rules.py`."
    )
    rep = lc.verify_candidate_claims_against_context(prose_bad, idx, candidate_id="prose_bad")
    assert len(rep.constant_mismatches) == 1
    assert ("cap_rules.py", "compute_live_delay_cents") in rep.file_symbol_mismatches
    assert rep.grounding_score < 0.50


# ---------------------------------------------------------------------------
# 6. Sandboxed Verification Python REPL Probe (Real Sandbox Execution!)
# ---------------------------------------------------------------------------

def test_sandbox_verification_probe_executes_5hop_modules():
    prompt = _build_synthetic_5hop_repo_prompt(filler_modules=4, funcs_per_filler=12)
    idx = lc.build_context_index(prompt)
    probe = lc.run_context_verification_probe(
        idx,
        extra_script=(
            "import json, quote_preview, live_tariff_engine, live_delay_charger, rate_resolver\n"
            "eff = rate_resolver.resolve_effective_permille_bps('enterprise', 'APAC_SEA', 2026)\n"
            "ref_t, ref_d = quote_preview.preview_shipment_charges(4_000_000, 'enterprise', 'APAC_SEA', 2026, 45)\n"
            "live_t = live_tariff_engine.compute_live_tariff_cents(4_000_000, 'enterprise', 'APAC_SEA', 2026)\n"
            "live_d = live_delay_charger.compute_live_delay_cents('enterprise', 45)\n"
            "print(json.dumps({'eff': eff, 'ref_t': ref_t, 'ref_d': ref_d, 'live_t': live_t, 'live_d': live_d}))\n"
        ),
    )
    assert probe.ok is True
    assert len(probe.loaded_modules) >= 8
    assert probe.failed_modules == {}
    # Automatic signature-matched live calls observe exact runtime values!
    by_fn = {(c["file"], c["function"]): c["result"] for c in probe.observed_calls}
    assert by_fn[("rate_resolver.py", "resolve_effective_permille_bps")] == 1500
    assert by_fn[("live_tariff_engine.py", "compute_live_tariff_cents")] == 60000
    assert by_fn[("live_delay_charger.py", "compute_live_delay_cents")] == 1800
    assert probe.custom_json == {
        "eff": 1500,
        "ref_t": 5000,
        "ref_d": 0,
        "live_t": 60000,
        "live_d": 1800,
    }


# ---------------------------------------------------------------------------
# 7. Anti-Red-Herring Synthesis Prompt Builder
# ---------------------------------------------------------------------------

def test_evidence_grounded_synthesis_prompt_preserves_verbatim_context():
    prompt = _build_synthetic_5hop_repo_prompt(filler_modules=6, funcs_per_filler=35)
    idx = lc.build_context_index(prompt)
    cand_red = json.dumps({
        "bug1_file": "customs_red_herring.py",
        "bug1_function": "audit_customs_rebate",
        "bug2_file": "live_delay_charger.py",
        "bug2_function": "compute_live_delay_cents",
        "effective_permille_bps": 1500,
        "corrected_tariff_cents": 60000,
        "corrected_delay_cents": 1800,
        "corrected_net_cents": 3_938_200,
    })
    cand_true = json.dumps(_TRUE_5HOP_ANSWER)
    probe = lc.run_context_verification_probe(idx)
    bundle = lc.build_evidence_grounded_synthesis_prompt(
        idx,
        [
            lc.CandidateEntry("p0", cand_red, source_family="primary"),
            lc.CandidateEntry("s0", cand_true, source_family="specialist"),
        ],
        sandbox_probe=probe,
        max_chars=30000,
        require_json=True,
    )
    assert "[ANTI-RED-HERRING DISAGREEMENT CHECKLIST]" in bundle.user
    assert "bug1_file" in bundle.disagreed_fields
    assert "live_tariff_engine.py" in bundle.included_segments
    assert "customs_red_herring.py" in bundle.included_segments
    assert "Sandbox-Verified Live Module Execution" in bundle.user
    assert len(bundle.user) <= 30000


# ---------------------------------------------------------------------------
# 8. End-to-End Mock Multi-Lane Audit (Primary Red Herring vs Grounded Cross-Family)
# ---------------------------------------------------------------------------

def test_e2e_mock_multilane_audit_picks_grounded_5hop_winner():
    prompt = _build_synthetic_5hop_repo_prompt(filler_modules=8, funcs_per_filler=40)
    red_herring_json = json.dumps({
        "bug1_file": "customs_red_herring.py",
        "bug1_function": "audit_customs_rebate",
        "bug2_file": "live_delay_charger.py",
        "bug2_function": "compute_live_delay_cents",
        "effective_permille_bps": 1500,
        "corrected_tariff_cents": 60000,
        "corrected_delay_cents": 1800,
        "corrected_net_cents": 3_938_200,
    })
    true_json = json.dumps(_TRUE_5HOP_ANSWER)

    warm_calls = 0
    in_flight = 0
    max_in_flight = 0
    seen_efforts: list[str] = []
    specialist_prompts: list[str] = []

    async def mock_warm() -> bool:
        nonlocal warm_calls
        warm_calls += 1
        return True

    async def mock_primary(p_txt: str, lane_idx: int, angle: str, min_effort: str) -> str:
        nonlocal in_flight, max_in_flight
        in_flight += 1
        max_in_flight = max(max_in_flight, in_flight)
        seen_efforts.append(min_effort)
        await asyncio.sleep(0.01)
        in_flight -= 1
        # Lane 0 falls for the red herring; Lane 1 traces the true 5-hop chain!
        return red_herring_json if lane_idx == 0 else true_json

    async def mock_specialist(sliced_prompt: str, angle: str) -> str:
        specialist_prompts.append(sliced_prompt)
        # Verify specialist actually received a focused slice containing both live bug files + sandbox truth!
        assert "live_tariff_engine.py" in sliced_prompt
        assert "live_delay_charger.py" in sliced_prompt
        assert "quote_preview.py" in sliced_prompt
        assert "compute_live_tariff_cents" in sliced_prompt
        return true_json

    synth_called = False

    async def mock_synth(sys_p: str, usr_p: str) -> str:
        nonlocal synth_called
        synth_called = True
        return true_json

    res = asyncio.run(
        lc.run_long_context_audit_swarm(
            prompt,
            contract="Return ONLY valid JSON.",
            primary_fn=mock_primary,
            specialist_fn=mock_specialist,
            synth_fn=mock_synth,
            warm_prefix_fn=mock_warm,
            primary_max_context=65536,
            specialist_max_context=16384,
            requested_lanes=8,
        )
    )

    assert warm_calls == 1
    assert max_in_flight <= res.budget.safe_parallel_lanes <= 3
    assert all(e == "medium" for e in seen_efforts)
    assert len(specialist_prompts) == 1
    assert len(specialist_prompts[0]) <= res.budget.specialist_slice_max_chars
    assert res.sandbox_probe is not None and res.sandbox_probe.ok is True
    # Lane 1 + Sliced Specialist achieved grounded cross-family consensus -> instant winner 100%!
    assert json.loads(res.final_answer) == _TRUE_5HOP_ANSWER
    assert res.ranking.winner is not None
    assert sorted(res.ranking.winner.families) == ["primary", "specialist"]
    assert synth_called is False


def test_e2e_correlated_primary_red_herring_rescued_by_specialist_and_synth():
    """Even when BOTH primary lanes fall for the SAME red herring, dissenting specialist triggers grounded resolution."""
    prompt = _build_synthetic_5hop_repo_prompt(filler_modules=4, funcs_per_filler=15)
    red_herring_json = json.dumps({
        "bug1_file": "customs_red_herring.py",
        "bug1_function": "audit_customs_rebate",
        "bug2_file": "live_delay_charger.py",
        "bug2_function": "compute_live_delay_cents",
        "effective_permille_bps": 1500,
        "corrected_tariff_cents": 60000,
        "corrected_delay_cents": 1800,
        "corrected_net_cents": 3_938_200,
    })
    true_json = json.dumps(_TRUE_5HOP_ANSWER)

    async def mock_primary(p_txt: str, lane_idx: int, angle: str, min_effort: str) -> str:
        return red_herring_json

    async def mock_specialist(sliced_prompt: str, angle: str) -> str:
        return true_json

    synth_seen: list[str] = []

    async def mock_synth(sys_p: str, usr_p: str) -> str:
        synth_seen.append(usr_p)
        # Synthesizer receives verbatim slice + sandbox runtime proof showing live_tariff_engine=60000 vs preview=5000
        assert "ANTI-RED-HERRING DISAGREEMENT CHECKLIST" in usr_p
        assert "live_tariff_engine.py::compute_live_tariff_cents" in usr_p
        return true_json

    res = asyncio.run(
        lc.run_long_context_audit_swarm(
            prompt,
            contract="Return ONLY valid JSON.",
            primary_fn=mock_primary,
            specialist_fn=mock_specialist,
            synth_fn=mock_synth,
            primary_max_context=65536,
            specialist_max_context=24576,
            requested_lanes=4,
        )
    )

    assert len(synth_seen) == 1
    assert res.used_synthesis is True
    assert res.monotonic_fallback is False
    assert json.loads(res.final_answer) == _TRUE_5HOP_ANSWER


def test_e2e_monotonic_grounding_guard_blocks_hallucinated_synthesis():
    """If synthesizer introduces a hallucinated file or math error, monotonic guard falls back to grounded winner."""
    prompt = _build_synthetic_5hop_repo_prompt(filler_modules=2, funcs_per_filler=10)
    true_json = json.dumps(_TRUE_5HOP_ANSWER)
    alt_json = json.dumps({**_TRUE_5HOP_ANSWER, "corrected_tariff_cents": 6000, "corrected_net_cents": 3_994_000})
    broken_synth_json = json.dumps({
        **_TRUE_5HOP_ANSWER,
        "bug1_file": "invented_file.py",
        "corrected_net_cents": 12345,  # violates equation!
    })

    async def mock_primary(p_txt: str, lane_idx: int, angle: str, min_effort: str) -> str:
        return true_json if lane_idx == 0 else alt_json

    async def mock_synth(sys_p: str, usr_p: str) -> str:
        return broken_synth_json

    res = asyncio.run(
        lc.run_long_context_audit_swarm(
            prompt,
            contract="Return ONLY valid JSON.",
            primary_fn=mock_primary,
            specialist_fn=None,
            synth_fn=mock_synth,
            primary_max_context=65536,
            requested_lanes=2,
        )
    )

    assert res.monotonic_fallback is True
    assert json.loads(res.final_answer)["bug1_file"] == "live_tariff_engine.py"


def test_e2e_primary_context_overflow_uses_clean_room_slice():
    """When raw prompt exceeds primary_max_context (e.g. 32K/48GB hardware), primary lanes get a clean verbatim slice."""
    prompt = _build_synthetic_5hop_repo_prompt(filler_modules=8, funcs_per_filler=45)
    assert lc.estimate_prompt_tokens(prompt) > 20000
    true_json = json.dumps(_TRUE_5HOP_ANSWER)
    received_primary_prompts: list[str] = []

    async def mock_primary(p_txt: str, lane_idx: int, angle: str, min_effort: str) -> str:
        received_primary_prompts.append(p_txt)
        return true_json

    res = asyncio.run(
        lc.run_long_context_audit_swarm(
            prompt,
            contract="Return ONLY valid JSON.",
            primary_fn=mock_primary,
            specialist_fn=None,
            synth_fn=None,
            primary_max_context=16384,  # Raw prompt overflows this!
            requested_lanes=4,
        )
    )

    assert res.budget.use_sliced_primary is True
    assert len(received_primary_prompts) >= 1
    assert len(received_primary_prompts[0]) <= res.budget.primary_slice_max_chars
    assert "live_tariff_engine.py" in received_primary_prompts[0]
    assert json.loads(res.final_answer) == _TRUE_5HOP_ANSWER


# ---------------------------------------------------------------------------
# 9. Additional Edge-Case Tests (Nested Packages, Logs, Mixed Formats, Trimming)
# ---------------------------------------------------------------------------

def test_sandbox_probe_nested_package_imports():
    prompt = (
        "Audit nested package modules for `units=12`, `tier='pro'`.\n\n"
        "# === FILE: billing/core/rates.py ===\n"
        "UNIT_PRICE = {'pro': 250, 'free': 0}\n"
        "def unit_cost(tier: str) -> int:\n"
        "    return UNIT_PRICE[tier]\n\n"
        "# === FILE: billing/runner.py ===\n"
        "from billing.core.rates import unit_cost\n"
        "def total_charge(units: int, tier: str) -> int:\n"
        "    return units * unit_cost(tier)\n"
    )
    idx = lc.build_context_index(prompt)
    assert "billing/core/rates.py" in idx.adjacency_out["billing/runner.py"]
    probe = lc.run_context_verification_probe(idx)
    assert probe.ok is True
    assert probe.failed_modules == {}
    by_fn = {(c["file"], c["function"]): c["result"] for c in probe.observed_calls}
    assert by_fn[("billing/core/rates.py", "unit_cost")] == 250
    assert by_fn[("billing/runner.py", "total_charge")] == 3000


def test_structured_log_needle_slicing_with_hyphenated_trace_id():
    lines = [
        "Investigate why request `TRACE-8841` failed with `ERR-5032` in the production log dump below.\n"
    ]
    for i in range(450):
        if i == 220:
            lines.append("2026-12-07T10:15:22Z ERROR svc=checkout trace=TRACE-8841 code=ERR-5032 msg='upstream quota exceeded'")
        elif i == 221:
            lines.append("2026-12-07T10:15:23Z WARN  svc=checkout trace=TRACE-8841 retry=3 fallback=aborted")
        else:
            lines.append(f"2026-12-07T10:{i // 60:02d}:{i % 60:02d}Z INFO  svc=health req=REQ-{i:04d} status=200 latency_ms=14")
    log_prompt = "\n".join(lines)
    prof = lc.detect_long_context_audit(log_prompt)
    assert prof.is_long_context is True
    assert prof.context_kind == "structured_log"

    sl = lc.slice_relevant_segments_for_specialist(log_prompt, max_chars=8000)
    assert sl.sliced_chars <= 8000
    assert "TRACE-8841" in sl.sliced_prompt
    assert "ERR-5032" in sl.sliced_prompt
    assert "upstream quota exceeded" in sl.sliced_prompt


def test_mixed_yaml_markdown_and_python_cross_references():
    prompt = (
        "Cross-check `limits.yaml` and `policy.md` against `enforcer.py`.\n\n"
        "# === FILE: limits.yaml ===\n"
        "MAX_BURST_TOKENS: 400\n"
        "REFILL_PER_SEC: 25\n\n"
        "# === FILE: policy.md ===\n"
        "The burst limit in `limits.yaml` (`MAX_BURST_TOKENS`) must be enforced inclusively in `enforcer.py`.\n\n"
        "# === FILE: enforcer.py ===\n"
        "MAX_BURST_TOKENS = 400\n"
        "def allow_burst(n: int) -> bool:\n"
        "    return n < MAX_BURST_TOKENS\n"
    )
    idx = lc.build_context_index(prompt)
    assert {"limits.yaml", "policy.md", "enforcer.py"} == {s.seg_id for s in idx.segments}
    assert "limits.yaml" in idx.adjacency_out["policy.md"]
    assert "enforcer.py" in idx.adjacency_out["policy.md"]
    assert ("limits.yaml", "400") in idx.constant_to_values["MAX_BURST_TOKENS"]


def test_ast_boilerplate_trimming_preserves_live_function_under_tight_budget():
    lines = [
        "Find the bug in `compute_net` inside `big_service.py`.\n",
        "# === FILE: big_service.py ===",
        "TAX_BPS = 750",
        "def compute_net(gross: int) -> int:",
        "    return gross - (gross * TAX_BPS) // 1000",
    ]
    for i in range(60):
        lines.append(
            f"def pad_metric_{i:02d}(x: int) -> int:\n"
            f"    val = (x + {i}) * 3\n"
            f"    return val % {i + 7}\n"
        )
    lines.append("# === FILE: other.py ===\ndef noop():\n    return 0\n")
    prompt = "\n".join(lines)
    idx = lc.build_context_index(prompt)
    sl = lc.slice_relevant_segments_for_specialist(idx, max_chars=2500, include_index_map=False)
    assert sl.sliced_chars <= 2500
    assert "big_service.py" in sl.included_segments
    assert "big_service.py" in sl.trimmed_segments
    assert "def compute_net(gross: int) -> int:" in sl.sliced_prompt
    assert "TAX_BPS = 750" in sl.sliced_prompt


def test_env_toggle_longctx_swarm(monkeypatch):
    monkeypatch.delenv("APEX_LONGCTX_SWARM", raising=False)
    assert lc.is_longctx_swarm_enabled() is True
    monkeypatch.setenv("APEX_LONGCTX_SWARM", "0")
    assert lc.is_longctx_swarm_enabled() is False
    monkeypatch.setenv("APEX_LONGCTX_SWARM", "1")
    assert lc.is_longctx_swarm_enabled() is True
