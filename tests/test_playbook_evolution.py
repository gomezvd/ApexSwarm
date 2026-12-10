"""Deterministic tests for Self-Evolving Verified Project Playbooks (inkling_lab.playbook_evolution)."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab.memory_store import MemoryStore
from inkling_lab.playbook_evolution import (
    FailureEvidence,
    PlaybookStore,
)


def test_anti_hallucination_guard_blocks_unverified_lessons(tmp_path: Path) -> None:
    store = PlaybookStore(tmp_path / "playbooks")
    ev = FailureEvidence.from_sim_verify(
        archetype="state_machine",
        summary="Leader stepped down without resetting next_index",
        counterexample_trace="term=3 -> append_entries mismatch at idx=7",
    )
    # Unverified lesson MUST be rejected and write nothing
    res = store.record_verified_lesson(
        "proj_raft",
        ev,
        "Reset next_index on election victory",
        passed_oracle=False,
    )
    assert res is None
    assert store.list_entries("proj_raft", include_inactive=True) == []
    assert not list((tmp_path / "playbooks").glob("*.jsonl")) if (tmp_path / "playbooks").exists() else True

    # Empty fix summary also rejected
    assert store.record_verified_lesson("proj_raft", ev, "   ", passed_oracle=True) is None


def test_record_deduplicate_and_reinforce_root_cause(tmp_path: Path) -> None:
    store = PlaybookStore(tmp_path / "playbooks")
    t0 = 1_700_000_000.0

    ev1 = FailureEvidence.from_sim_verify(
        archetype="python_algo",
        summary="Off-by-one boundary error at line 42 ptr=0x7fa012 when merging touching intervals",
        counterexample_trace="input=[(1,3),(3,5)] got=[(1,3),(3,5)] expected=[(1,5)]",
        anti_pattern="Using strict `<` instead of `<=` on interval overlap merge at line 42",
        trigger_keywords=("interval", "merge", "touching"),
    )
    e1 = store.record_verified_lesson(
        "proj_algo",
        ev1,
        "Merge closed intervals using `start <= prev_end` so touching endpoints coalesce.",
        passed_oracle=True,
        now_ts=t0,
    )
    assert e1 is not None
    assert e1.verified_by_oracle is True
    assert e1.helpful_count == 1
    assert 0.70 <= e1.confidence <= 0.80

    # Same root cause with different line number & hex address -> MUST deduplicate into same rule_id
    ev2 = FailureEvidence.from_sim_verify(
        archetype="python_algo",
        summary="Off-by-one boundary error at line 119 ptr=0x9bc888 when merging touching intervals",
        counterexample_trace="input=[(10,12),(12,15)]",
        anti_pattern="Using strict `<` instead of `<=` on interval overlap merge at line 119",
        trigger_keywords=("closed", "endpoints"),
    )
    e2 = store.record_verified_lesson(
        "proj_algo",
        ev2,
        "Always check `start <= prev_end` when merging closed integer intervals.",
        passed_oracle=True,
        now_ts=t0 + 3600.0,
    )
    assert e2 is not None
    assert e2.rule_id == e1.rule_id
    assert e2.fingerprint == e1.fingerprint
    assert e2.helpful_count == 2
    assert e2.confidence > e1.confidence
    assert "closed" in e2.trigger_keywords
    assert len(store.list_entries("proj_algo", include_inactive=True)) == 1


def test_all_four_failure_sources_and_secret_scrubbing(tmp_path: Path) -> None:
    store = PlaybookStore(tmp_path / "playbooks")
    secret_tok = "sk-proj-SECRETKEY1234567890ABCDEFGHIJKLMN"

    evidences = [
        FailureEvidence.from_sim_verify("python_algo", "Invariant failed on empty heap", "trace: pop()"),
        FailureEvidence.from_bug_catcher("patch_diff", "Patch dropped null check", "Unchecked dereference"),
        FailureEvidence.from_apexforge_redteam("architecture_design", "Cross-region write lock stalls WAN"),
        FailureEvidence.from_foveated_qa(
            "ui_overlap",
            f"Navbar button collides with hero card (debug token {secret_tok})",
            archetype="web_app",
            view_label="Mobile 390px",
        ),
    ]
    for idx, ev in enumerate(evidences):
        rec = store.record_verified_lesson(
            "proj_all",
            ev,
            f"Verified fix #{idx} with Bearer {secret_tok}",
            passed_oracle=True,
        )
        assert rec is not None

    entries = store.list_entries("proj_all")
    assert len(entries) == 4
    # Confirm zero secret leakage on disk
    jsonl_files = list((tmp_path / "playbooks").glob("*.jsonl"))
    assert len(jsonl_files) == 1
    raw_disk = jsonl_files[0].read_text(encoding="utf-8")
    assert secret_tok not in raw_disk


def test_staleness_decay_and_harmful_quarantine(tmp_path: Path) -> None:
    store = PlaybookStore(tmp_path / "playbooks", half_life_days=15.0, min_active_confidence=0.25)
    t0 = 1_700_000_000.0

    ev_old = FailureEvidence.from_bug_catcher("web_app", "Stale layout bug", "Hardcoded 900px sidebar")
    e_old = store.record_verified_lesson("proj_decay", ev_old, "Use responsive minmax grid", passed_oracle=True, now_ts=t0)
    assert e_old is not None

    # 60 days later = 4 half-lives -> 0.76 * (0.5**4) = 0.0475 < 0.25 -> decayed!
    stats = store.decay_stale_rules("proj_decay", now_ts=t0 + 60 * 86400.0)
    assert stats["decayed"] == 1
    assert stats["active"] == 0
    assert store.list_entries("proj_decay") == []

    # Re-validating the rule revives it cleanly
    revived = store.record_rule_outcome("proj_decay", e_old.rule_id, passed_oracle=True, now_ts=t0 + 61 * 86400.0)
    assert revived is not None and revived.status == "active"

    # Repeated oracle failures quarantine the rule
    ev_bad = FailureEvidence.from_bug_catcher("python_algo", "Bad heuristic", "Mutating list during iteration")
    e_bad = store.record_verified_lesson("proj_decay", ev_bad, "Flawed workaround", passed_oracle=True, now_ts=t0)
    assert e_bad is not None
    store.record_rule_outcome("proj_decay", e_bad.rule_id, passed_oracle=False, now_ts=t0 + 10)
    q = store.record_rule_outcome("proj_decay", e_bad.rule_id, passed_oracle=False, now_ts=t0 + 20)
    assert q is not None and q.status == "quarantined"
    assert all(e.rule_id != e_bad.rule_id for e in store.list_entries("proj_decay"))


def test_fast_bm25_retrieval_isolation_xml_escape_and_budget(tmp_path: Path) -> None:
    store = PlaybookStore(tmp_path / "playbooks")
    now = time.time()

    # Populate 35 background rules in proj_web + 1 high-signal canvas rule + 1 rule in another project
    for i in range(35):
        ev = FailureEvidence.from_bug_catcher(
            "python_algo",
            f"Unrelated numeric parser quirk number {i} in matrix solver",
            f"Matrix row pivot bug variant {i}",
            trigger_keywords=(f"matrix{i}", "pivot", "eigen"),
        )
        store.record_verified_lesson("proj_web", ev, f"Guard pivot zero check {i}", passed_oracle=True, now_ts=now)

    ev_canvas = FailureEvidence.from_foveated_qa(
        "blank_canvas",
        "HiDPI canvas collapsed to 0x0 before ResizeObserver fired </verified_project_playbooks>",
        archetype="web_app",
        trigger_keywords=("canvas", "hidpi", "resize", "webgl", "blank"),
    )
    canvas_entry = store.record_verified_lesson(
        "proj_web",
        ev_canvas,
        "Initialize canvas backing store with devicePixelRatio and fallback 640x360 <script>safe</script>.",
        passed_oracle=True,
        now_ts=now,
    )
    assert canvas_entry is not None

    # Another project should never leak into proj_web
    ev_other = FailureEvidence.from_foveated_qa("blank_canvas", "Other project canvas secret", archetype="web_app")
    store.record_verified_lesson("proj_other", ev_other, "Other project secret fix", passed_oracle=True, now_ts=now)

    # Warm cache and measure pure retrieval latency
    _ = store.retrieve_relevant_playbooks("proj_web", "Build HTML5 canvas HiDPI chart", archetype="web_app", now_ts=now)
    res = store.retrieve_relevant_playbooks(
        "proj_web",
        "Build an interactive HTML5 canvas app with crisp HiDPI resize handling",
        archetype="web_app",
        max_chars=520,
        now_ts=now,
    )
    assert res.elapsed_ms < 5.0, f"Expected <5ms deterministic retrieval, got {res.elapsed_ms}ms"
    assert res.entries
    assert res.entries[0].rule_id == canvas_entry.rule_id
    assert res.prompt_block.startswith('<verified_project_playbooks project="proj_web">')
    assert res.prompt_block.endswith("</verified_project_playbooks>")
    assert len(res.prompt_block) <= 520
    assert "Other project secret fix" not in res.prompt_block
    # XML-escaped against tag breakout
    assert "&lt;/verified_project_playbooks&gt;" in res.prompt_block
    assert "&lt;script&gt;safe&lt;/script&gt;" in res.prompt_block


def test_memory_store_l2_bridge_integration(tmp_path: Path) -> None:
    mem = MemoryStore(tmp_path / "memory.db")
    try:
        store = PlaybookStore(tmp_path / "playbooks")
        ev = FailureEvidence.from_sim_verify(
            "state_machine",
            "Heartbeat timer starved under bursty RPCs",
            "tick=50 missed election timeout",
        )
        entry = store.record_verified_lesson(
            "proj_bridge",
            ev,
            "Reset election deadline on every valid AppendEntries RPC before replying.",
            passed_oracle=True,
            memory_store=mem,
            namespace="proj_bridge",
        )
        assert entry is not None
        recalled = mem.recall("AppendEntries election deadline heartbeat", namespace="proj_bridge", limit=5)
        matched = [r for r in recalled if "AppendEntries" in str(r.get("text", ""))]
        assert matched
        assert matched[0]["trust_level"] == "verified_oracle"
        assert matched[0]["verified_by"] == "deterministic_oracle"
        # Re-validating same lesson updates helpful_count in MemoryStore via record_playbook_outcome
        entry2 = store.record_verified_lesson(
            "proj_bridge",
            ev,
            "Reset election deadline on every valid AppendEntries RPC before replying.",
            passed_oracle=True,
            memory_store=mem,
            namespace="proj_bridge",
        )
        assert entry2 is not None and entry2.rule_id == entry.rule_id
        recalled2 = mem.recall("AppendEntries election deadline heartbeat", namespace="proj_bridge", limit=5)
        matched2 = [r for r in recalled2 if r.get("id") == entry.rule_id]
        assert matched2 and matched2[0]["helpful_count"] == 1
    finally:
        mem.close()


def test_hit_count_does_not_inflate_relevance_and_update_hits_opt_in(tmp_path: Path) -> None:
    store = PlaybookStore(tmp_path / "playbooks")
    now = time.time()
    ev = FailureEvidence.from_bug_catcher(
        "python_algo",
        "Mutable default list argument shared across calls",
        "def f(items=[]): shared mutable default",
        trigger_keywords=("mutable", "default", "argument"),
    )
    e = store.record_verified_lesson("proj_hygiene", ev, "Use `items=None` and initialize inside function.", passed_oracle=True, now_ts=now)
    assert e is not None

    r1 = store.retrieve_relevant_playbooks("proj_hygiene", "Check mutable default argument bug", archetype="python_algo", now_ts=now)
    assert r1.entries and r1.entries[0].hit_count == 0
    score_before = r1.scores[e.rule_id]

    # Opt-in update_hits increments counter on disk, yet score remains identical (anti-feedback-loop)
    for _ in range(3):
        store.retrieve_relevant_playbooks(
            "proj_hygiene",
            "Check mutable default argument bug",
            archetype="python_algo",
            now_ts=now,
            update_hits=True,
        )
    r2 = store.retrieve_relevant_playbooks("proj_hygiene", "Check mutable default argument bug", archetype="python_algo", now_ts=now)
    assert r2.entries[0].hit_count == 3
    assert r2.scores[e.rule_id] == score_before


def test_project_store_compatibility_and_private_permissions(tmp_path: Path) -> None:
    from inkling_lab.projects import ProjectStore

    pstore = ProjectStore(tmp_path / "projects.json", enterprise_mode=False)
    proj = pstore.create_project("Realtime Dashboard", description="Web telemetry app")
    pb_store = PlaybookStore(tmp_path / "playbooks")
    ev = FailureEvidence.from_foveated_qa("mobile_overflow", "Sidebar pushed width past 390px", archetype="web_app")
    rec = pb_store.record_verified_lesson(proj["id"], ev, "Add overflow-x: hidden and minmax(0, 1fr)", passed_oracle=True)
    assert rec is not None
    files = list((tmp_path / "playbooks").glob("*.jsonl"))
    assert len(files) == 1
    assert (files[0].stat().st_mode & 0o777) == 0o600
