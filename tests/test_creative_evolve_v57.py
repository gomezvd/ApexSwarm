"""Comprehensive tests for ApexForge v5.7 (Phase 2):
- Feature flag & enum/dataclass backward compatibility
- Axis D Assumption Inversion & Cross-Domain Isomorphism + PROSE_CREATIVE / VISUAL_DESIGN bets
- 2D MAP-Elites Quality-Diversity Archive (coords, strict insert, max-Hamming cross-niche selection)
- Falsificationist Executable Red-Team (real execution, witnesses, graceful no-op, AST & timeout guards)
- Anti-Goodhart Length-Disentangled Double-Blind Pairwise Compare
- Multi-generation run_creative_evolution_v57 (<=2 cap, strict monotonic ratchet, aesthetic_oracle fallback)
- End-to-end bench_apexforge_v57_ab.py (--dry-run, Kill-Gates, anonymized blind eval export, PersonalTasteOracle ingestion)
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import sys
import time
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab import creative_evolve as ce


# ---------------------------------------------------------------------------
# 1. Feature Flag, Enums & Dataclass Backward Compatibility
# ---------------------------------------------------------------------------


def test_v57_feature_flag_default_off_and_dataclasses_backward_compatible(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("APEX_FORGE_V57", raising=False)
    assert ce.is_apexforge_v57_enabled() is False

    for truthy in ("1", "true", "TRUE", "yes", "on"):
        monkeypatch.setenv("APEX_FORGE_V57", truthy)
        assert ce.is_apexforge_v57_enabled() is True

    for falsy in ("0", "false", "no", "off", ""):
        monkeypatch.setenv("APEX_FORGE_V57", falsy)
        assert ce.is_apexforge_v57_enabled() is False

    # CreationMode extends cleanly without altering existing values or offline detection
    assert ce.CreationMode.PROSE_CREATIVE.value == "prose_creative"
    assert ce.CreationMode.VISUAL_DESIGN.value == "visual_design"
    assert ce.CreationMode.ARCHITECTURE_DESIGN.value == "architecture_design"
    assert ce.CreationMode.STRATEGY_ECONOMIC.value == "strategy_economic"
    assert ce.CreationMode.NONE.value == "none"
    assert ce.detect_open_ended_creation("What is the CAP theorem?") == ce.CreationMode.NONE

    # Existing positional constructor signatures stay 100% compatible
    ledger = ce.MechanismLedger("A", "reason", ["m1"], ["f1"], ["s1"])
    assert ledger.executable_attacks == []
    assert ledger.aesthetic_notes == []

    res = ce.CreativeEvolutionResult(
        mode=ce.CreationMode.ARCHITECTURE_DESIGN,
        final_content="ok",
        promoted_gen1=True,
        ratchet_verdict="PROMOTE_GEN1",
        gen0_bets=[],
        gen1_content="ok",
        ledger=ledger,
        oracle_evidence="",
        wall_sec=0.1,
        stage_timings={},
        usage={},
    )
    assert res.generations_run == 1
    assert res.archive_summary == {}
    assert res.aesthetic_scores == {}


# ---------------------------------------------------------------------------
# 2. Axis D (Assumption Inversion) + Prose & Visual Modes
# ---------------------------------------------------------------------------


def test_get_orthogonal_bets_backward_compat_and_axis_d_inversion() -> None:
    for mode in (
        ce.CreationMode.ARCHITECTURE_DESIGN,
        ce.CreationMode.STRATEGY_ECONOMIC,
        ce.CreationMode.PROSE_CREATIVE,
        ce.CreationMode.VISUAL_DESIGN,
    ):
        bets_v56 = ce.get_orthogonal_bets(mode)
        assert [b.bet_id for b in bets_v56] == ["A", "B", "C"]

        bets_v57 = ce.get_orthogonal_bets(mode, include_inversion_axis=True)
        assert [b.bet_id for b in bets_v57] == ["A", "B", "C", "D"]
        assert bets_v57[:3] == bets_v56

        bet_d = bets_v57[3]
        assert bet_d.axis_name == "ASSUMPTION_INVERSION_ISOMORPHISM"
        assert bet_d.family_slot == "primary"
        low_mandate = bet_d.mandate.lower()
        assert "3-5 hidden assumptions" in low_mandate
        assert "negate 2" in low_mandate
        assert "transplant" in low_mandate

    # Verify crisp domain-specific orthogonal bets for PROSE_CREATIVE and VISUAL_DESIGN
    prose_axes = [b.axis_name for b in ce.get_orthogonal_bets(ce.CreationMode.PROSE_CREATIVE)]
    assert prose_axes == [
        "VOICE_SUBTEXT_MINIMALISM",
        "STRUCTURAL_SURPRISAL_NARRATIVE_ARCH",
        "SENSORY_ANTI_SLOP_PRECISION",
    ]
    visual_axes = [b.axis_name for b in ce.get_orthogonal_bets(ce.CreationMode.VISUAL_DESIGN)]
    assert visual_axes == [
        "EDITORIAL_HIGH_CONTRAST_CLARITY",
        "TACTILE_CRAFT_DEPTH",
        "FUNCTIONAL_DATA_DENSITY",
    ]


# ---------------------------------------------------------------------------
# 3. 2D MAP-Elites Quality-Diversity Archive
# ---------------------------------------------------------------------------


def test_map_elites_behavioral_coords_strict_insert_and_cross_niche_selection() -> None:
    lean_conv = (
        "Single-writer regional ledger using Postgres shards, synchronous Raft consensus, "
        "standard load balancers, and periodic backup snapshots."
    )
    deep_conv = (
        "# Architecture Overview\n## Regional Shards\n1. Postgres partitioned cluster.\n"
        "2. Synchronous Raft consensus with quorum failover.\n3. Standard load balancers and backup snapshots.\n"
        "| Shard | TPS | Latency |\n|---|---|---|\n| S1 | 1000 | 40ms |\n"
        + ("Postgres shards Raft consensus failover load balancers backup snapshots monitoring alerts. " * 25)
    )
    divergent_inv = (
        "Inverted Vickrey auction liquidity clearing via Model Predictive Control (MPC) loops "
        "and LDPC erasure-coded cryptographic spot-check proofs across thermodynamic annealing strata."
    )

    # Simplicity bin: lean -> 0, deep -> 1
    sb_lean, nb_dup = ce.MAPElitesArchive.compute_behavioral_coords(lean_conv, [deep_conv])
    sb_deep, _ = ce.MAPElitesArchive.compute_behavioral_coords(deep_conv, [lean_conv])
    assert sb_lean == 0
    assert sb_deep == 1

    # Novelty bin: identical/conventional -> 0, cross-domain divergent -> 1
    _, nb_exact = ce.MAPElitesArchive.compute_behavioral_coords(lean_conv, [lean_conv])
    _, nb_div = ce.MAPElitesArchive.compute_behavioral_coords(divergent_inv, [lean_conv, deep_conv])
    assert nb_exact == 0
    assert nb_div == 1
    assert isinstance(nb_dup, int) and nb_dup in (0, 1)

    # Strict monotonic cell replacement + max-Hamming cross-niche selection
    arch = ce.MAPElitesArchive()
    assert arch.best() is None

    e00_weak = ce.EliteCandidate("c00_w", 0, "weak", "A", fitness=6.0, simplicity_bin=0, novelty_bin=0)
    e00_strong = ce.EliteCandidate("c00_s", 0, "strong", "A", fitness=9.1, simplicity_bin=0, novelty_bin=0)
    e00_tie = ce.EliteCandidate("c00_t", 1, "tie", "A", fitness=9.1, simplicity_bin=0, novelty_bin=0)
    e01 = ce.EliteCandidate("c01", 0, "adj1", "C", fitness=8.8, simplicity_bin=0, novelty_bin=1)
    e10 = ce.EliteCandidate("c10", 0, "adj2", "B", fitness=8.5, simplicity_bin=1, novelty_bin=0)
    e11 = ce.EliteCandidate("c11", 0, "diag", "D", fitness=7.9, simplicity_bin=1, novelty_bin=1)

    assert arch.insert(e00_weak) is True
    assert arch.insert(e00_strong) is True
    assert arch.insert(e00_tie) is False  # strictly higher fitness required!
    assert arch.cells[(0, 0)].cand_id == "c00_s"

    # Insert adjacent cells first -> max Hamming distance is 1, picks highest fitness among distance-1 cells (e01)
    arch.insert(e01)
    arch.insert(e10)
    spine1, partner1 = arch.select_crossover_pair()
    assert spine1.cand_id == "c00_s"
    assert partner1.cand_id == "c01"

    # Now occupy opposite diagonal niche (1,1) -> Hamming distance 2 strictly preferred over distance 1!
    arch.insert(e11)
    spine2, partner2 = arch.select_crossover_pair()
    assert spine2.cand_id == "c00_s"
    assert partner2.cand_id == "c11"

    summ = arch.summary()
    assert summ["coverage"] == "4/4"
    assert summ["filled_cells"] == 4
    assert summ["best_id"] == "c00_s"
    assert summ["best_fitness"] == 9.1
    assert set(summ["cells"].keys()) == {"0,0", "0,1", "1,0", "1,1"}


# ---------------------------------------------------------------------------
# 4. Falsificationist Executable Red-Team
# ---------------------------------------------------------------------------


def test_falsificationist_redteam_exec_witnesses_ast_guard_and_timeout() -> None:
    elites = [
        ce.EliteCandidate("gen0_B", 0, "64 Raft shards at 50k TPS, $160k/mo", "B", 8.2, 1, 0),
        ce.EliteCandidate("gen0_D", 0, "MPC escrow buckets with 90s WAL", "D", 7.8, 0, 1),
    ]

    # Case 1: sandbox_exec=None -> zero LLM calls, graceful no-op
    llm_calls = 0

    async def _counting_chat(pl: dict[str, Any]) -> dict[str, Any]:
        nonlocal llm_calls
        llm_calls += 1
        return {"choices": [{"message": {"content": "```python\nprint('WITNESS: overflow')\n```"}}]}

    usage: dict[str, int] = {}
    ev0, w0 = asyncio.run(
        ce._run_falsificationist_redteam_exec(
            "Design payment ledger",
            ce.CreationMode.ARCHITECTURE_DESIGN,
            elites,
            _counting_chat,
            "fast-m",
            None,
            usage,
        )
    )
    assert ev0 == "" and w0 == [] and llm_calls == 0

    # Case 2: Valid Python falsification script -> real execution captures WITNESS lines
    async def _valid_falsify_chat(pl: dict[str, Any]) -> dict[str, Any]:
        code = (
            "```python\n"
            "hot_tps = (50000 / 32) * 3.0\n"
            "print(f'WITNESS: Zipf hot shard hits {hot_tps:.0f} TPS exceeding 2000 TPS cap')\n"
            "print('WITNESS: 90s WAL burst needs 14.4 GB NVMe headroom')\n"
            "```"
        )
        return {"choices": [{"message": {"content": code}}], "usage": {"total_tokens": 55}}

    def _safe_exec(code: str) -> dict[str, Any]:
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            exec(compile(code, "<test>", "exec"), {}, {})  # noqa: S102
        return {"ok": True, "returncode": 0, "stdout": buf.getvalue(), "stderr": ""}

    ev1, w1 = asyncio.run(
        ce._run_falsificationist_redteam_exec(
            "Design payment ledger",
            ce.CreationMode.ARCHITECTURE_DESIGN,
            elites,
            _valid_falsify_chat,
            "fast-m",
            _safe_exec,
            usage,
        )
    )
    assert "Falsificationist Executable Red-Team stdout" in ev1
    assert len(w1) == 2
    assert any("Zipf hot shard" in w for w in w1)
    assert any("14.4 GB" in w for w in w1)

    # Case 3: SyntaxError in synthesized script -> ast.parse blocks execution cleanly
    exec_invoked = False

    async def _bad_syntax_chat(pl: dict[str, Any]) -> dict[str, Any]:
        return {"choices": [{"message": {"content": "```python\ndef broken(:\n  pass\n```"}}]}

    def _should_not_run(code: str) -> dict[str, Any]:
        nonlocal exec_invoked
        exec_invoked = True
        return {"ok": True, "stdout": "nope"}

    ev2, w2 = asyncio.run(
        ce._run_falsificationist_redteam_exec(
            "Design payment ledger",
            ce.CreationMode.ARCHITECTURE_DESIGN,
            elites,
            _bad_syntax_chat,
            "fast-m",
            _should_not_run,
            usage,
        )
    )
    assert ev2 == "" and w2 == [] and exec_invoked is False

    # Case 4: Timeout bound prevents hanging sandbox
    def _slow_sandbox(code: str) -> dict[str, Any]:
        time.sleep(1.0)
        return {"ok": True, "stdout": "WITNESS: too late"}

    ev3, w3 = asyncio.run(
        ce._run_falsificationist_redteam_exec(
            "Design payment ledger",
            ce.CreationMode.ARCHITECTURE_DESIGN,
            elites,
            _valid_falsify_chat,
            "fast-m",
            _slow_sandbox,
            usage,
            exec_timeout_s=0.1,
        )
    )
    assert ev3 == "" and w3 == []


# ---------------------------------------------------------------------------
# 5. Anti-Goodhart Length-Disentangled blind_pairwise_compare
# ---------------------------------------------------------------------------


def test_blind_pairwise_compare_length_disentanglement_penalizes_verbosity_bloat() -> None:
    concise = "Escrow buckets settle 50,000 TPS at 84 ms p99 with $136,000/mo budget and 90 s WAL safety."
    bloated = concise + (" Furthermore, this architectural perspective ensures thoughtful alignment across teams." * 10)
    assert len(bloated) / len(concise) > 2.0

    seen_prompts: list[str] = []

    async def _mild_verbosity_biased_judge(pl: dict[str, Any]) -> dict[str, Any]:
        u = pl["messages"][-1]["content"]
        seen_prompts.append(u)
        part_a = u.split("=== CANDIDATE A ===")[1].split("=== CANDIDATE B ===")[0]
        part_b = u.split("=== CANDIDATE B ===")[1].split("Score BOTH")[0]
        # Mild verbosity bias: gives +0.4 higher raw score to whichever is longer
        if len(part_a) > len(part_b):
            res = {"winner": "A", "score_a": 8.4, "score_b": 8.0, "reason": "slightly longer"}
        else:
            res = {"winner": "B", "score_a": 8.0, "score_b": 8.4, "reason": "slightly longer"}
        return {"choices": [{"message": {"content": json.dumps(res)}}]}

    # Without length_disentangle (v5.6 compat): bloated X wins
    v_off, d_off = asyncio.run(
        ce.blind_pairwise_compare(
            "Design payment ledger",
            bloated,
            concise,
            judge_chat=_mild_verbosity_biased_judge,
            judge_model="judge-m",
            length_disentangle=False,
        )
    )
    assert v_off == "X"
    assert "length_disentangled" not in d_off

    # With length_disentangle=True (v5.7): anti-verbosity rubric injected + bloat penalty flips verdict to concise Y!
    seen_prompts.clear()
    v_on, d_on = asyncio.run(
        ce.blind_pairwise_compare(
            "Design payment ledger",
            bloated,
            concise,
            judge_chat=_mild_verbosity_biased_judge,
            judge_model="judge-m",
            length_disentangle=True,
            max_length_ratio=1.25,
        )
    )
    assert any("ANTI-VERBOSITY" in p for p in seen_prompts)
    assert d_on["length_disentangled"] is True
    assert d_on["length_penalty_x"] > 1.0
    assert d_on["avg_score_x"] < d_on["avg_score_y"]
    assert v_on == "Y"


# ---------------------------------------------------------------------------
# 6 & 7. Multi-Generation v5.7 Pipeline, <=2 Cap, Strict Monotonic Ratchet
# ---------------------------------------------------------------------------


def test_run_creative_evolution_v56_default_and_v57_multi_gen_strict_ratchet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("APEX_FORGE_V57", raising=False)
    prompt = (
        "Design a multi-region active-active distributed payment ledger sustaining 50,000 TPS, "
        "p99 < 120 ms, zero double-spend under 90 s EU/US partition, GDPR residency, <$180,000/mo."
    )

    gen_counter = {"crossover": 0}
    mode_scenario = {"gen1_good": True, "gen2_good": True}

    async def _fast_chat(pl: dict[str, Any]) -> dict[str, Any]:
        sys_t = pl["messages"][0]["content"].lower()
        if "falsification" in sys_t:
            return {
                "choices": [
                    {
                        "message": {
                            "content": "```python\nprint('WITNESS: Zipf 3x skew exceeds 2000 TPS/shard')\n```"
                        }
                    }
                ],
                "usage": {"total_tokens": 40},
            }
        if "quantitative verification" in sys_t:
            return {
                "choices": [{"message": {"content": "```python\nprint('ORACLE_SHARDS=64')\n```"}}],
                "usage": {"total_tokens": 35},
            }
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "BET_A LEAN: 32 single-writer regional shards at 50,000 TPS, 95 ms p99, "
                            "$148,000/mo cost cap, 90 s WAL."
                        )
                    }
                }
            ],
            "usage": {"total_tokens": 100},
        }

    async def _spec_chat(pl: dict[str, Any]) -> dict[str, Any]:
        sys_t = pl["messages"][0]["content"].lower()
        usr_t = pl["messages"][-1]["content"]
        if "strict, impartial double-blind technical judge" in sys_t:
            pa = usr_t.split("=== CANDIDATE A ===")[1].split("=== CANDIDATE B ===")[0]
            pb = usr_t.split("=== CANDIDATE B ===")[1].split("Score BOTH")[0]

            def _rank(t: str) -> float:
                if "GEN2_CHAMPION" in t:
                    return 9.6
                if "GEN1_CHAMPION" in t:
                    return 8.9
                if "REGRESSED_SLOP" in t:
                    return 3.5
                return 7.2

            sa, sb = _rank(pa), _rank(pb)
            w = "A" if sa > sb + 0.3 else ("B" if sb > sa + 0.3 else "TIE")
            return {
                "choices": [{"message": {"content": json.dumps({"winner": w, "score_a": sa, "score_b": sb, "reason": "ok"})}}],
                "usage": {"total_tokens": 40},
            }
        if "output only strict, concise json" in sys_t:
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "best_spine": "B",
                                    "spine_reason": "strongest invariants",
                                    "stolen_mechanisms": ["MPC corridor control from D"],
                                    "mandatory_fixes": ["Handle 3x Zipf hot-key skew"],
                                    "slop_to_ban": ["holistic approach"],
                                }
                            )
                        }
                    }
                ],
                "usage": {"total_tokens": 60},
            }
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "# BET_B SYSTEMS SPINE\n## Formal Quorum State Machine\n"
                            "| Metric | Value |\n|---|---|\n| TPS | 50,000 |\n| p99 | 105 ms |\n| Cost | $158,000/mo |\n"
                            "64 Raft groups with epoch-fenced 90 s WAL and deterministic failover recovery math. " * 4
                        )
                    }
                }
            ],
            "usage": {"total_tokens": 130},
        }

    async def _prim_chat(pl: dict[str, Any]) -> dict[str, Any]:
        sys_t = pl["messages"][0]["content"]
        if "MECHANISM-LEVEL GENETIC CROSSOVER" in sys_t:
            gen_counter["crossover"] += 1
            g = gen_counter["crossover"]
            if g == 1:
                txt = (
                    "GEN1_CHAMPION: Raft spine + MPC liquidity escrow + Zipf shard split, 50,000 TPS, 88 ms p99, $139,000/mo, 90 s WAL. " * 3
                    if mode_scenario["gen1_good"]
                    else "REGRESSED_SLOP: In today's fast-paced world, a generic holistic approach with no numbers. " * 2
                )
            else:
                txt = (
                    "GEN2_CHAMPION: Raft spine + MPC + LDPC 2.4% spot audit + 3x Zipf split, 50,000 TPS, 82 ms p99, $134,000/mo, 90 s WAL. " * 3
                    if mode_scenario["gen2_good"]
                    else "REGRESSED_SLOP: Generic filler without mechanisms. " * 2
                )
            return {"choices": [{"message": {"content": txt}}], "usage": {"total_tokens": 160}}
        if "AXIS D" in sys_t:
            return {
                "choices": [
                    {
                        "message": {
                            "content": (
                                "BET_D INVERSION: Negated global lockstep ordering; transplanted Model Predictive Control (MPC) "
                                "and Vickrey reserve auctions + LDPC erasure proofs, 50,000 TPS, 102 ms p99, $134,500/mo."
                            )
                        }
                    }
                ],
                "usage": {"total_tokens": 120},
            }
        return {
            "choices": [
                {
                    "message": {
                        "content": (
                            "BET_C CONTRARIAN: Local corridor escrow reservation quotas with monotonic epoch fencing "
                            "settling 99.4% of postings in 18 ms p99 under 90 s partition at $141,000/mo."
                        )
                    }
                }
            ],
            "usage": {"total_tokens": 115},
        }

    def _safe_exec(code: str) -> dict[str, Any]:
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            exec(compile(code, "<test>", "exec"), {}, {})  # noqa: S102
        return {"ok": True, "returncode": 0, "stdout": buf.getvalue(), "stderr": ""}

    # 1. Default v5.6 untouched when APEX_FORGE_V57 unset
    gen_counter["crossover"] = 0
    res_v56 = asyncio.run(
        ce.run_creative_evolution(
            prompt,
            primary_chat=_prim_chat,
            primary_model="prim-m",
            fast_chat=_fast_chat,
            fast_model="fast-m",
            specialist_chat=_spec_chat,
            specialist_model="spec-m",
            sandbox_exec=_safe_exec,
            serialize_families=False,
        )
    )
    assert len(res_v56.gen0_bets) == 3
    assert res_v56.generations_run == 1
    assert res_v56.archive_summary == {}
    assert "GEN1_CHAMPION" in res_v56.final_content

    # 2. v5.7 with max_generations=5 -> strictly capped to <=2, 4 bets incl. Axis D, executable witnesses captured, Gen 2 promoted
    gen_counter["crossover"] = 0
    mode_scenario.update({"gen1_good": True, "gen2_good": True})
    res_v57 = asyncio.run(
        ce.run_creative_evolution(
            prompt,
            primary_chat=_prim_chat,
            primary_model="prim-m",
            fast_chat=_fast_chat,
            fast_model="fast-m",
            specialist_chat=_spec_chat,
            specialist_model="spec-m",
            sandbox_exec=_safe_exec,
            serialize_families=False,
            use_v57=True,
            enable_aesthetic_oracle=False,
            max_generations=5,
        )
    )
    assert len(res_v57.gen0_bets) == 4
    assert res_v57.gen0_bets[3].bet_id == "D"
    assert res_v57.generations_run == 2  # hard anti-Goodhart cap <= 2!
    assert res_v57.promoted_gen1 is True
    assert "GEN2_CHAMPION" in res_v57.final_content
    assert "PROMOTE_GEN2" in res_v57.ratchet_verdict
    assert res_v57.archive_summary["filled_cells"] >= 2
    assert any("Zipf 3x skew" in w for w in res_v57.ledger.executable_attacks)

    # 3. Strict Monotonic Ratchet: Gen 1 wins, Gen 2 regresses -> MUST keep Gen 1 champion!
    gen_counter["crossover"] = 0
    mode_scenario.update({"gen1_good": True, "gen2_good": False})
    res_keep_g1 = asyncio.run(
        ce.run_creative_evolution(
            prompt,
            primary_chat=_prim_chat,
            primary_model="prim-m",
            fast_chat=_fast_chat,
            fast_model="fast-m",
            specialist_chat=_spec_chat,
            specialist_model="spec-m",
            sandbox_exec=_safe_exec,
            serialize_families=True,
            use_v57=True,
            enable_aesthetic_oracle=False,
            max_generations=2,
        )
    )
    assert res_keep_g1.promoted_gen1 is True
    assert "GEN1_CHAMPION" in res_keep_g1.final_content
    assert "KEEP_ELITE_gen1" in res_keep_g1.ratchet_verdict

    # 4. Strict Monotonic Ratchet: BOTH Gen 1 & Gen 2 regress -> MUST keep best Gen-0 elite, NEVER empty!
    gen_counter["crossover"] = 0
    mode_scenario.update({"gen1_good": False, "gen2_good": False})
    res_keep_g0 = asyncio.run(
        ce.run_creative_evolution(
            prompt,
            primary_chat=_prim_chat,
            primary_model="prim-m",
            fast_chat=_fast_chat,
            fast_model="fast-m",
            specialist_chat=_spec_chat,
            specialist_model="spec-m",
            sandbox_exec=None,
            serialize_families=True,
            use_v57=True,
            enable_aesthetic_oracle=False,
            max_generations=2,
        )
    )
    assert res_keep_g0.promoted_gen1 is False
    assert "REGRESSED_SLOP" not in res_keep_g0.final_content
    assert len(res_keep_g0.final_content.strip()) >= 80


# ---------------------------------------------------------------------------
# 8. Aesthetic Oracle Lazy Integration & Graceful Fallback
# ---------------------------------------------------------------------------


def test_score_candidate_v57_aesthetic_oracle_and_graceful_fallback(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import inkling_lab

    sample_prose = (
        "Every October Marta weighs her scarred brass lead line. Four kilograms on waxed hemp. "
        "Forty meters of alkali clay recede past Pier Three while salt crust cracks beneath her boots."
    )

    # Graceful fallback when aesthetic_oracle raises / is unavailable
    monkeypatch.delattr(inkling_lab, "aesthetic_oracle", raising=False)
    monkeypatch.setitem(sys.modules, "inkling_lab.aesthetic_oracle", None)
    fit_fb, aes_fb, notes_fb, slop_fb = asyncio.run(
        ce._score_candidate_v57(sample_prose, ce.CreationMode.PROSE_CREATIVE, "Write essay", enable_aesthetic_oracle=True)
    )
    assert 0.0 < fit_fb <= 10.0
    assert aes_fb is None
    assert slop_fb == []

    # With a mock aesthetic_oracle module returning AestheticReport-like object
    class _MockReport:
        overall_score = 9.4
        diagnostics = ["Tighten closing cadence"]
        slop_hits = ["rich tapestry"]
        hard_fails: list[str] = []

    class _MockAO:
        @staticmethod
        def score_artifact(content: str, **kwargs: Any) -> _MockReport:
            return _MockReport()

    mock_ao = _MockAO()
    monkeypatch.setitem(sys.modules, "inkling_lab.aesthetic_oracle", mock_ao)
    monkeypatch.setattr(inkling_lab, "aesthetic_oracle", mock_ao, raising=False)
    fit_ao, aes_ao, notes_ao, slop_ao = asyncio.run(
        ce._score_candidate_v57(sample_prose, ce.CreationMode.PROSE_CREATIVE, "Write essay", enable_aesthetic_oracle=True)
    )
    assert aes_ao == 9.4
    assert "Tighten closing cadence" in notes_ao
    assert "rich tapestry" in slop_ao
    assert fit_ao > fit_fb  # boosted by high aesthetic score


def test_v57_prose_and_visual_modes_end_to_end_and_cli_vote_ingestion(tmp_path: Path) -> None:
    from scripts import bench_apexforge_v57_ab as bench

    prim, fast, spec, _ = bench.build_dry_run_chats()
    sbx = bench.make_dry_run_sandbox()

    for task_key, expected_mode in (("C5", ce.CreationMode.VISUAL_DESIGN), ("C7", ce.CreationMode.PROSE_CREATIVE)):
        t = bench.TASK_BY_KEY[task_key]
        res = asyncio.run(
            ce.run_creative_evolution(
                t.prompt,
                primary_chat=prim,
                primary_model="mock-primary-inkling",
                fast_chat=fast,
                fast_model="mock-fast-qwen",
                specialist_chat=spec,
                specialist_model="mock-spec-gemma",
                mode=expected_mode,
                sandbox_exec=sbx,
                serialize_families=False,
                use_v57=True,
                enable_aesthetic_oracle=True,
                max_generations=2,
            )
        )
        assert res.mode == expected_mode
        assert len(res.gen0_bets) == 4
        assert res.generations_run == 2
        assert len(res.final_content.strip()) > 100
        assert res.archive_summary["filled_cells"] >= 1
        assert isinstance(res.aesthetic_scores, dict)

    # Verify CLI --dry-run + --export-blind-eval + --ingest-blind-votes end-to-end via main()
    bdir = tmp_path / "cli_blind"
    rc1 = bench.main(["--dry-run", "--tasks", "C1,C5,C7", "--export-blind-eval", str(bdir)])
    assert rc1 == 0
    key_data = json.loads((bdir / "blind_key.json").read_text(encoding="utf-8"))
    votes = {
        "votes": [
            {"pair_id": p["pair_id"], "winner": "1" if p["option_1_arm"] == "arm2_v57_aesthetic4l" else "2"}
            for p in key_data["pairs"]
        ]
    }
    vpath = bdir / "votes.json"
    vpath.write_text(json.dumps(votes), encoding="utf-8")
    rc2 = bench.main(["--ingest-blind-votes", str(vpath)])
    assert rc2 == 0
    assert (bdir / "personal_taste_oracle.json").exists()


# ---------------------------------------------------------------------------
# 9. A/B Benchmark Script: --dry-run, Kill-Gates, Blind Eval & Vote Ingestion
# ---------------------------------------------------------------------------


def test_bench_v57_ab_dry_run_export_blind_eval_and_ingest_votes(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parent.parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))
    from scripts import bench_apexforge_v57_ab as bench

    # Cross-family enforcement check
    with pytest.raises(ValueError, match="Cross-family judge policy violated"):
        bench.validate_cross_family_judge("qwen3-32b", "qwen3.8-27b", allow_same_family=False)
    ok_cross, note_cross = bench.validate_cross_family_judge("inkling-2-mini", "qwen3.8-27b")
    assert ok_cross is True and "inkling_vs_qwen" in note_cross

    # Full 3-arm x 8-task --dry-run with blind export & structured JSON output
    blind_dir = tmp_path / "blind_eval"
    out_json = tmp_path / "ab_report.json"
    args = bench.build_arg_parser().parse_args(
        [
            "--dry-run",
            "--arms",
            "arm0_v56,arm1_v57_mapelites,arm2_v57_aesthetic4l",
            "--tasks",
            "C1,C2,C3,C4,C5,C6,C7,C8",
            "--export-blind-eval",
            str(blind_dir),
            "--output",
            str(out_json),
        ]
    )
    res = asyncio.run(bench.run_ab_benchmark(args))

    assert out_json.exists()
    assert len(res["tasks"]) == 8
    assert res["cross_family_judge_verified"] is True

    # Verify all 4 Kill-Gates exist and pass for both v5.7 arms
    for arm in ("arm1_v57_mapelites", "arm2_v57_aesthetic4l"):
        kg = res["kill_gates"][arm]
        assert kg["gate1_length_ratio"]["value"] <= 1.25
        assert kg["gate1_length_ratio"]["passed"] is True
        assert kg["gate2_blind_win_rate"]["passed"] is True
        assert kg["gate3_anti_slop_reduction"]["passed"] is True
        assert kg["gate4_latency_ratio"]["passed"] is True
        assert kg["all_passed"] is True

    # Verify blind_human_eval.md is strictly anonymized (ZERO arm/version leakage!)
    md_path = blind_dir / "blind_human_eval.md"
    key_path = blind_dir / "blind_key.json"
    assert md_path.exists() and key_path.exists()
    md_txt = md_path.read_text(encoding="utf-8")
    assert "### Option 1" in md_txt and "### Option 2" in md_txt
    for forbidden in ("arm0_v56", "arm1_v57", "arm2_v57", "mapelites", "aesthetic4l", "v5.6", "v5.7"):
        assert forbidden not in md_txt.lower(), f"Blind eval leaked arm identifier: {forbidden}"

    # Simulate Victor's blind votes always preferring arm2_v57_aesthetic4l, then ingest & update PersonalTasteOracle!
    key_data = json.loads(key_path.read_text(encoding="utf-8"))
    votes_list = []
    for pair in key_data["pairs"]:
        choice = "1" if pair["option_1_arm"] == "arm2_v57_aesthetic4l" else "2"
        votes_list.append({"pair_id": pair["pair_id"], "winner": choice, "notes": "sharper craft, zero slop"})
    votes_path = blind_dir / "victor_votes.json"
    votes_path.write_text(json.dumps({"votes": votes_list}, indent=2), encoding="utf-8")

    taste_path = blind_dir / "victor_taste.json"
    ingest_res = bench.ingest_blind_votes(votes_path, key_path=key_path, taste_profile_path=taste_path)
    assert ingest_res["votes_processed"] == 8
    assert ingest_res["non_tie_pairs_ingested"] == 8
    assert ingest_res["unblinded_arm_wins"]["arm2_v57_aesthetic4l"] == 8
    assert ingest_res["unblinded_arm_wins"]["arm0_v56"] == 0
    assert isinstance(ingest_res["lambda_u"], dict) and len(ingest_res["lambda_u"]) > 0
    assert taste_path.exists()


def test_apexforge_v57_domain_auto_routing_c1_through_c8_and_spanish(monkeypatch: pytest.MonkeyPatch) -> None:
    """Phase 1: Auto-route creative/ideation/editorial (C5-C8 + ES) to v5.7+aesthetic, keeping pure systems (C1-C3) on fast v5.6."""
    monkeypatch.delenv("APEX_FORGE_V57", raising=False)
    monkeypatch.delenv("APEX_FORGE_V57_AUTO", raising=False)

    c1_sys = (
        "Design a production-ready multi-region instant payment and double-entry ledger architecture with "
        "1) 5000 TPS sustained, 2) p99 < 80ms across 3 regions, 3) zero double-spend under network partition."
    )
    c2_turn = (
        "You are CTO of a 40-person European B2B SaaS company ($6.0M ARR, 78% gross margin, $4.5M cash runway, "
        "18 months remaining). Propose a concrete turnaround strategy with 1) monthly P&L, 2) kill-criteria, 3) pricing tiers."
    )
    c7_prose = (
        "Write a ~850-word literary non-fiction essay / narrative sketch titled 'The Last Cartographer of Dry Harbors' "
        "about a retired hydrographer mapping shrinking coastal basins. Use sensory precision, subtext, and zero AI-slop clichés."
    )
    c8_contrarian = (
        "Invent a contrarian, SLA-backed 'Sovereign Edge Inference Clearing Protocol & Economic Model' that pools "
        "4,000 idle European workstation GPUs with 1) unit economics < $0.20/1M tok, 2) kill-criteria, 3) competitive moat."
    )
    es_creative = (
        "Escribe un ensayo literario y manifiesto creativo de 700 palabras sobre la arquitectura silenciosa de los talleres "
        "de relojería industrial, con ritmo narrativo sobrio, detalle sensorial y cero clichés."
    )
    es_contrarian = (
        "Inventa una estrategia contrarian y modelo de negocio de cambio de paradigma para crear una nueva categoría "
        "de plataformas industriales autónomas en Europa con 1) economía unitaria a 12 meses y 2) criterios de parada."
    )

    # Pure systems & routine turnaround stay on lean v5.6
    assert ce.should_use_apexforge_v57(c1_sys, ce.CreationMode.ARCHITECTURE_DESIGN) == (False, False, "auto_v56_fast:architecture_design")
    assert ce.should_use_apexforge_v57(c2_turn, ce.CreationMode.STRATEGY_ECONOMIC) == (False, False, "auto_v56_fast:strategy_economic")

    # Prose, visual design, and contrarian ideation auto-activate v5.7 + 4-Lens Aesthetic Oracle
    assert ce.is_prose_creative_prompt(c7_prose) is True
    assert ce.detect_open_ended_creation(c7_prose) == ce.CreationMode.PROSE_CREATIVE
    assert ce.should_use_apexforge_v57(c7_prose, ce.CreationMode.PROSE_CREATIVE) == (True, True, "auto_v57:prose_creative")
    assert ce.should_use_apexforge_v57("Craft a Swiss archival monograph layout", ce.CreationMode.VISUAL_DESIGN) == (True, True, "auto_v57:visual_design")
    assert ce.has_imaginative_ideation_mandate(c8_contrarian) is True
    assert ce.should_use_apexforge_v57(c8_contrarian, ce.CreationMode.STRATEGY_ECONOMIC) == (True, True, "auto_v57:imaginative_strategy")

    # Spanish equivalents
    assert ce.is_prose_creative_prompt(es_creative) is True
    assert ce.detect_open_ended_creation(es_creative) == ce.CreationMode.PROSE_CREATIVE
    assert ce.has_imaginative_ideation_mandate(es_contrarian) is True
    assert ce.should_use_apexforge_v57(es_contrarian, ce.CreationMode.STRATEGY_ECONOMIC) == (True, True, "auto_v57:imaginative_strategy")

    # Global kill-switch APEX_FORGE_V57=0 overrides auto-routing cleanly
    monkeypatch.setenv("APEX_FORGE_V57", "0")
    assert ce.should_use_apexforge_v57(c7_prose, ce.CreationMode.PROSE_CREATIVE) == (False, False, "env_off")
    assert ce.should_use_apexforge_v57(c8_contrarian, ce.CreationMode.STRATEGY_ECONOMIC) == (False, False, "env_off")


def test_creative_gate_never_false_triggers_on_casual_code_or_html5(monkeypatch: pytest.MonkeyPatch) -> None:
    """Everyday questions, explanations, code tasks, and HTML5 Canvas apps MUST skip in Stage-0."""
    monkeypatch.delenv("APEX_FORGE_V57", raising=False)
    negatives = [
        "Explica brevemente qué es un ensayo literario y dame 3 ejemplos cortos.",
        "Fix this bug in my Python script that parses literary essays and outputs JSON.",
        "Write a single-file HTML5 Canvas interactive acoustic wave simulator with WebGL shaders and audio.",
        "Summarize the contrarian strategy in 3 bullet points.",
        "Hola, ¿cómo estás?",
    ]

    async def _run() -> None:
        for p_neg in negatives:
            mode, reason = await ce.evaluate_creative_evolve_gate(p_neg)
            assert mode == ce.CreationMode.NONE, f"False trigger on {p_neg!r}: {mode} ({reason})"

        c7_prose = (
            "Write a ~850-word literary non-fiction essay / narrative sketch titled 'The Last Cartographer of Dry Harbors' "
            "about a retired hydrographer mapping shrinking coastal basins. Use sensory precision, subtext, and zero AI-slop clichés."
        )
        mode_c7, reason_c7 = await ce.evaluate_creative_evolve_gate(c7_prose)
        assert mode_c7 == ce.CreationMode.PROSE_CREATIVE
        assert reason_c7 == "creative_gate:prose_v57"

    asyncio.run(_run())
