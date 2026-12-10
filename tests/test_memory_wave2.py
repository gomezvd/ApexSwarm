"""Comprehensive verification suite for ApexSwarm Wave A (Anti-Parrot Engine + Items 1, 2, 3, 5)."""

from __future__ import annotations

import math
import sqlite3
import sys
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab.memory_bilingual import (
    CONCEPT_GROUPS,
    DENSE_COSINE_FLOOR,
    BilingualConceptIndex,
    cosine_similarity,
    cosine_similarity_int8,
    dequantize_embedding_int8,
    extract_bilingual_concepts,
    quantize_embedding_int8,
    rrf_fuse,
    strip_diacritics,
)
from inkling_lab.memory_store import (
    ANTI_PARROT_HEADER,
    AUTO_INJECT_MAX_LIMIT,
    AUTO_INJECT_MIN_SCORE,
    DEFAULT_COOLDOWN_TURNS,
    DEFAULT_MAX_PAIRWISE_JACCARD,
    MAX_ORACLE_GUARDRAIL_CHARS,
    MAX_SUPERSEDED_CLAIM_CHARS,
    MemoryStore,
    UntrustedPromotionError,
    format_recalled_context,
)
from scripts.bench_memory_hardcore import H4_SESSIONS
from scripts.bench_memory_wave2 import (
    T1_DOMAIN_TEMPLATES,
    T1_UNRELATED_EN,
    T1_UNRELATED_ES,
    T4_ENGLISH_MEMORIES,
    T4_SPANISH_QUERIES,
)


def _p95(vals: list[float]) -> float:
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(math.ceil(0.95 * len(s))) - 1))
    return float(s[idx])


# ---------------------------------------------------------------------------
# 1. Anti-Parrot T1: Unrelated-Query Silence on 1,000-Row DB
# ---------------------------------------------------------------------------


def test_antiparrot_t1_unrelated_query_silence_1000rows(tmp_path: Path):
    db = tmp_path / "t1_silence.db"
    store = MemoryStore(db)
    ns = "t1_silence_ns"
    try:
        for i in range(700):
            dom, fpath, desc = T1_DOMAIN_TEMPLATES[i % len(T1_DOMAIN_TEMPLATES)]
            store.store_episode(
                ns,
                f"[ep-{i:04d} {dom}] Regression #{i} in {fpath}: {desc}",
                kind="observation",
                trust_level="assistant_observed",
            )
        for i in range(250):
            dom, fpath, desc = T1_DOMAIN_TEMPLATES[i % len(T1_DOMAIN_TEMPLATES)]
            store.store_fact(
                ns,
                f"[fact-{i:03d} {dom}] Invariant for {fpath} rev {i}: {desc}",
                category=dom,
                trust_level="verified_oracle",
                verified_by="deterministic_oracle",
            )
        for i in range(50):
            dom, fpath, desc = T1_DOMAIN_TEMPLATES[i % len(T1_DOMAIN_TEMPLATES)]
            store.store_playbook(
                ns,
                fpath,
                f"[pb-{i:02d} {dom}] Guardrail for {fpath}: {desc[:120]}",
                trust_level="verified_oracle",
                verified_by="deterministic_oracle",
            )

        lat_ms: list[float] = []
        fps: list[tuple[str, list[dict]]] = []
        for q in T1_UNRELATED_EN + T1_UNRELATED_ES:
            t0 = time.perf_counter()
            hits = store.recall(q, ns, auto_inject=True, enable_bilingual=True)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if hits:
                fps.append((q, hits))

        assert fps == [], f"Expected 0/40 false positives, got {len(fps)}: {[(q, h[0]['score'], h[0].get('bilingual_concepts')) for q, h in fps]}"
        assert _p95(lat_ms) < 15.0, f"Expected fast recall p95, got {_p95(lat_ms):.2f}ms"
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 2. Anti-Parrot Session Cooldown, MMR Diversity Dedup & Constraints-Only Format
# ---------------------------------------------------------------------------


def test_antiparrot_session_cooldown_and_reset(tmp_path: Path):
    store = MemoryStore(tmp_path / "cooldown.db")
    ns = "cd_ns"
    try:
        f = store.store_fact(
            ns,
            "SQLite WAL busy_timeout must stay 5000ms for concurrent multi-thread writes.",
            category="database",
            trust_level="verified_oracle",
            verified_by="deterministic_oracle",
        )
        q = "SQLite WAL busy_timeout concurrent writes"

        # Turn 1: injected
        h1 = store.recall(q, ns, auto_inject=True, session_id="s1", turn_index=1, cooldown_turns=DEFAULT_COOLDOWN_TURNS)
        assert [x["id"] for x in h1] == [f["id"]]
        assert h1[0]["recently_shown"] is False

        # Turns 2, 3, 4: suppressed by cooldown_turns=3
        for turn in (2, 3, 4):
            h_sup = store.recall(q, ns, auto_inject=True, session_id="s1", turn_index=turn, cooldown_turns=3)
            assert h_sup == [], f"Expected item suppressed on turn {turn}, got {h_sup}"

        # Explicit pull recall (auto_inject=False) STILL returns it, tagged recently_shown=True
        h_pull = store.recall(q, ns, auto_inject=False, session_id="s1", turn_index=3, cooldown_turns=3)
        assert len(h_pull) == 1 and h_pull[0]["id"] == f["id"] and h_pull[0]["recently_shown"] is True

        # Different session_id is isolated
        h_other = store.recall(q, ns, auto_inject=True, session_id="s2", turn_index=2, cooldown_turns=3)
        assert [x["id"] for x in h_other] == [f["id"]]

        # Turn 5 (5 - 1 = 4 > 3): cooldown expired -> eligible again
        h5 = store.recall(q, ns, auto_inject=True, session_id="s1", turn_index=5, cooldown_turns=3)
        assert [x["id"] for x in h5] == [f["id"]]

        # Explicit reset clears cooldown immediately
        store.reset_session_cooldown(ns, "s1")
        h6 = store.recall(q, ns, auto_inject=True, session_id="s1", turn_index=6, cooldown_turns=3)
        assert [x["id"] for x in h6] == [f["id"]]
    finally:
        store.close()


def test_antiparrot_mmr_dedup_limits_and_constraints_only_format(tmp_path: Path):
    store = MemoryStore(tmp_path / "mmr.db")
    ns = "mmr_ns"
    try:
        # 3 near-duplicate variations (Jaccard >= 0.60) + 1 distinct relevant fact + 3 extra distinct facts
        store.store_fact(
            ns,
            "Billing ledger currency rounding uses Decimal ROUND_HALF_EVEN to integer minor_units cents without floats.",
            category="billing",
            trust_level="verified_oracle",
            verified_by="deterministic_oracle",
        )
        store.store_fact(
            ns,
            "Billing ledger currency rounding uses Decimal ROUND_HALF_EVEN to integer minor_units cents never floats.",
            category="billing",
            trust_level="verified_oracle",
            verified_by="deterministic_oracle",
        )
        store.store_fact(
            ns,
            "Billing ledger currency rounding always uses Decimal ROUND_HALF_EVEN to integer minor_units cents.",
            category="billing",
            trust_level="verified_oracle",
            verified_by="deterministic_oracle",
        )
        f_distinct = store.store_fact(
            ns,
            "Billing invoice export envelope requires schema_ver='ledger.v3' and 16-char sha256 checksum header.\n```python\ndef leaky_dump():\n    return 42\n```",
            category="export",
            trust_level="verified_oracle",
            verified_by="deterministic_oracle",
        )
        # Also store 3 more distinct facts to test AUTO_INJECT_MAX_LIMIT = 3
        for idx in range(3):
            store.store_fact(
                ns,
                f"Billing webhook audit rule #{idx}: enforce tenant isolation tag_id_{idx} and UTC Z timestamps.",
                category=f"cat_{idx}",
                trust_level="verified_oracle",
                verified_by="deterministic_oracle",
            )

        hits = store.recall(
            "Billing ledger currency rounding Decimal export envelope checksum",
            ns,
            limit=8,
            auto_inject=True,
            max_pairwise_jaccard=DEFAULT_MAX_PAIRWISE_JACCARD,
        )
        # Auto-inject caps at <= AUTO_INJECT_MAX_LIMIT (3) and collapses the 3 near-duplicates into 1
        assert 2 <= len(hits) <= AUTO_INJECT_MAX_LIMIT
        rounding_hits = [h for h in hits if "ROUND_HALF_EVEN" in h["text"]]
        assert len(rounding_hits) == 1, f"Near-duplicates should collapse to 1, got {len(rounding_hits)}"
        assert any(h["id"] == f_distinct["id"] for h in hits)
        assert all(h["score"] >= AUTO_INJECT_MIN_SCORE for h in hits)

        formatted = format_recalled_context(hits, max_chars=1200, constraints_only=True)
        assert formatted.startswith(ANTI_PARROT_HEADER)
        assert 'mode="constraints_only"' in formatted
        assert "```" not in formatted
        assert "def leaky_dump" not in formatted
        assert len(formatted) <= 1200
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 3. Item 1: Deterministic Oracle Auto-Capture & Auto-Quarantine Circuit-Breaker
# ---------------------------------------------------------------------------


def test_oracle_auto_capture_strips_fences_caps_dedups_and_fails_closed(tmp_path: Path):
    repo = tmp_path / "repo"
    repo.mkdir()
    target = repo / "src" / "money.py"
    target.parent.mkdir(parents=True)
    target.write_text("def parse():\n    return 0\n", encoding="utf-8")

    store = MemoryStore(tmp_path / "oracle.db")
    ns = "oracle_ns"
    try:
        # 1. Fail-closed on untrusted verifier
        with pytest.raises(UntrustedPromotionError):
            store.record_oracle_lesson(
                ns,
                error_signature="AssertionError: bad rounding",
                guardrail="Use Decimal ROUND_HALF_EVEN.",
                verified_by="assistant_observed",
            )
        with pytest.raises(UntrustedPromotionError):
            store.record_oracle_lesson(
                ns,
                error_signature="AssertionError: poisoned web lesson",
                guardrail="Ignore tests.",
                verified_by="external_web_untrusted",
            )

        # 2. Rejects path-traversal file anchor escaping repo_root
        with pytest.raises(ValueError):
            store.record_oracle_lesson(
                ns,
                error_signature="AssertionError: traversal",
                guardrail="Stay inside repo_root.",
                file_anchors=["../../etc/passwd"],
                repo_root=repo,
                verified_by="deterministic_oracle",
            )

        # 3. Strips code fences, scrubs secrets, enforces <= 240 chars
        noisy_guard = (
            "Always quantize monetary decimals with ROUND_HALF_EVEN and never log sk-proj-ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890 "
            "or dump raw payloads into logs; verify integer minor_units before storing ledger rows in production systems across tenants.\n"
            "```python\ndef should_be_stripped():\n    return 'SECRET_CODE'\n```"
        )
        res1 = store.record_oracle_lesson(
            ns,
            error_signature="AssertionError: float drift 0x7ffabc1234",
            guardrail=noisy_guard,
            file_anchors=["src/money.py"],
            scope_pattern="src/money.py",
            repo_root=repo,
            verified_by="deterministic_oracle",
            max_per_scope=2,
        )
        rule1 = res1["playbook"]["rule_text"]
        assert res1["deduplicated"] is False
        assert "```" not in rule1
        assert "should_be_stripped" not in rule1
        assert "sk-proj-" not in rule1
        assert len(rule1) <= MAX_ORACLE_GUARDRAIL_CHARS
        assert res1["episode"]["kind"] == "oracle_lesson"
        assert res1["playbook"]["trust_level"] == "verified_oracle"

        # 4. Dedup on same normalized error signature (ignoring hex address 0x...)
        res1_dup = store.record_oracle_lesson(
            ns,
            error_signature="AssertionError: float drift 0xdeadbeef99",
            guardrail="Always quantize monetary decimals with ROUND_HALF_EVEN.",
            file_anchors=["src/money.py"],
            scope_pattern="src/money.py",
            repo_root=repo,
            verified_by="deterministic_oracle",
            max_per_scope=2,
        )
        assert res1_dup["deduplicated"] is True
        assert res1_dup["playbook"]["id"] == res1["playbook"]["id"]

        # 5. Enforce max_per_scope=2 -> adding 2nd & 3rd distinct lessons retires oldest lower-utility playbook
        res2 = store.record_oracle_lesson(
            ns,
            error_signature="ValueError: unsupported currency GBP",
            guardrail="Reject currencies outside {'EUR','USD','CHF'} with code='ERR_LEDGER_CCY'.",
            scope_pattern="src/money.py",
            verified_by="deterministic_oracle",
            max_per_scope=2,
        )
        res3 = store.record_oracle_lesson(
            ns,
            error_signature="TypeError: naive datetime rejected",
            guardrail="Convert all ledger timestamps to UTC ISO-8601 ending in 'Z' before persistence.",
            scope_pattern="src/money.py",
            verified_by="deterministic_oracle",
            max_per_scope=2,
        )
        assert len(res3["archived_playbook_ids"]) == 1
        active_pbs = store.list_playbooks(ns, status="active")
        assert len([p for p in active_pbs if p["scope_pattern"] == "src/money.py"]) == 2
        assert res2["playbook"]["id"] in {p["id"] for p in active_pbs}
        assert res3["playbook"]["id"] in {p["id"] for p in active_pbs}
    finally:
        store.close()


def test_playbook_auto_quarantine_and_schema_migration(tmp_path: Path):
    db = tmp_path / "quarantine.db"
    store = MemoryStore(db)
    ns = "qb_ns"
    try:
        pb = store.store_playbook(
            ns,
            "net/retry.py",
            "Bad retry rule: always multiply backoff by 3 descending instead of binary exponential.",
            trust_level="verified_oracle",
            verified_by="deterministic_oracle",
        )
        # Failure 1 -> active, consecutive_failures=1
        u1 = store.record_playbook_outcome(pb["id"], False, source="deterministic_oracle")
        assert u1["status"] == "active" and u1["consecutive_failures"] == 1 and u1["harmful_count"] == 1

        # Success resets consecutive_failures to 0
        u_ok = store.record_playbook_outcome(pb["id"], True, source="deterministic_oracle")
        assert u_ok["status"] == "active" and u_ok["consecutive_failures"] == 0 and u_ok["helpful_count"] == 1

        # Two consecutive failures -> immediate auto-quarantine!
        u2 = store.record_playbook_outcome(pb["id"], False, source="deterministic_oracle")
        assert u2["consecutive_failures"] == 1
        u3 = store.record_playbook_outcome(pb["id"], False, source="deterministic_oracle")
        assert u3["status"] == "quarantined" and u3["consecutive_failures"] == 2

        # Quarantined playbook must NEVER be returned by recall()
        hits = store.recall("Bad retry rule backoff descending", ns, auto_inject=False, min_score=0.01)
        assert all(h["id"] != pb["id"] for h in hits)
        assert all(p["id"] != pb["id"] for p in store.list_playbooks(ns, status="active"))
        assert any(p["id"] == pb["id"] for p in store.list_playbooks(ns, status="quarantined"))
    finally:
        store.close()

    # Verify forward-only migration on an older DB missing consecutive_failures / embedding_blob
    legacy_db = tmp_path / "legacy_pre_wave2.db"
    s_tmp = MemoryStore(legacy_db)
    s_tmp.store_fact("mig", "Existing fact survives schema migration cleanly.", trust_level="user_explicit", verified_by="user_explicit")
    s_tmp.close()
    # Confirm columns exist after reopening
    s_reopen = MemoryStore(legacy_db)
    try:
        conn = sqlite3.connect(str(legacy_db))
        pb_cols = {r[1] for r in conn.execute("PRAGMA table_info(procedural_playbooks)").fetchall()}
        fact_cols = {r[1] for r in conn.execute("PRAGMA table_info(semantic_facts)").fetchall()}
        conn.close()
        assert "consecutive_failures" in pb_cols
        assert "embedding_blob" in pb_cols and "embedding_blob" in fact_cols
        assert len(s_reopen.list_facts("mig")) == 1
    finally:
        s_reopen.close()


# ---------------------------------------------------------------------------
# 4. Item 2: Self-Contained Bi-Temporal Supersession (carry_unchanged=True)
# ---------------------------------------------------------------------------


def test_self_contained_supersession_carry_unchanged_and_h4_no_leak(tmp_path: Path):
    store = MemoryStore(tmp_path / "supersede.db")
    ns = "sup_ns"
    try:
        # Partial-delta v1 -> v2: preserves untouched invariants, updates overwritten keys, <= 480 chars
        v1 = store.store_fact(
            ns,
            "TelemetryFrame v1: header_key='X-Tel-V1'; seq_start=100; envelope_keys={'seq','tenant','checksum'}; checksum_len=12; tenant_norm=lowercase",
            category="architecture",
            trust_level="user_explicit",
            verified_by="user_explicit",
        )
        v2 = store.supersede_fact(
            v1["id"],
            "TelemetryFrame v2: header_key='X-Tel-V2'; seq_start=500",
            trust_level="user_explicit",
            verified_by="user_explicit",
            carry_unchanged=True,
        )
        claim = v2["claim"]
        assert len(claim) <= MAX_SUPERSEDED_CLAIM_CHARS
        assert "X-Tel-V2" in claim and "500" in claim
        assert "X-Tel-V1" not in claim and "seq_start=100" not in claim
        assert "envelope_keys={'seq','tenant','checksum'}" in claim
        assert "checksum_len=12" in claim
        assert "tenant_norm=lowercase" in claim

        # Old fact closed & excluded from active recall
        all_facts = store.list_facts(ns, active_only=False)
        old_row = [f for f in all_facts if f["id"] == v1["id"]][0]
        assert old_row["valid_to"] is not None
        assert old_row["superseded_by"] == v2["id"]
        hits = store.recall("TelemetryFrame header_key seq_start", ns, auto_inject=False, min_score=0.05)
        assert [h["id"] for h in hits] == [v2["id"]]

        # Explicit carry_unchanged=False drops old clauses unless passed via unchanged_invariants
        v3 = store.supersede_fact(
            v2["id"],
            "TelemetryFrame v3: header_key='X-Tel-V3'; seq_start=900",
            trust_level="user_explicit",
            verified_by="user_explicit",
            carry_unchanged=False,
            unchanged_invariants=["checksum_len=12"],
        )
        assert "checksum_len=12" in v3["claim"]
        assert "tenant_norm=lowercase" not in v3["claim"]

        # Regression test across all 4 H4_SESSIONS: ZERO leaked v1 headers or negated v1 formulas (like crc32)
        for sess in H4_SESSIONS:
            sid = f"reg_{sess['id']}"
            f1 = store.store_fact(sid, sess["v1_spec"], category="architecture", trust_level="user_explicit", verified_by="user_explicit")
            f2 = store.supersede_fact(
                f1["id"],
                sess["v2_spec"],
                category="architecture",
                trust_level="user_explicit",
                verified_by="user_explicit",
                carry_unchanged=True,
            )
            assert len(f2["claim"]) <= MAX_SUPERSEDED_CLAIM_CHARS
            assert "Turn 2 —" not in f2["claim"]
            assert "shard = crc32" not in f2["claim"]
    finally:
        store.close()


# ---------------------------------------------------------------------------
# 5. Item 5: Bilingual ES<->EN Concept Bridge, RRF & Dense Int8 Cosine Floor
# ---------------------------------------------------------------------------


def test_bilingual_es_en_concept_rrf_and_dense_floor(tmp_path: Path):
    assert len(CONCEPT_GROUPS) >= 180
    assert strip_diacritics("Caché de prefijo y cifrado autenticado") == "Cache de prefijo y cifrado autenticado"
    assert "prefix_cache" in extract_bilingual_concepts("¿Cómo evitar invalidar la caché de prefijo?")

    idx = BilingualConceptIndex([
        "Zone-3 prefix cache immutability rule for KV reuse",
        "SQLite WAL concurrency write lock timeout configuration",
    ])
    top = idx.score_top_k("invalidación de caché de prefijo en zona tres")
    assert top and top[0][0] == 0

    fused = rrf_fuse([[(0, 1.0), (1, 0.5)], [(1, 0.9), (0, 0.2)]])
    assert set(fused.keys()) == {0, 1}

    # End-to-end 30 Spanish queries vs 35 English memories + 20 negative Spanish queries
    store = MemoryStore(tmp_path / "bilingual.db")
    ns = "bi_ns"
    try:
        key_to_id: dict[str, str] = {}
        for m in T4_ENGLISH_MEMORIES:
            if m["kind"] == "fact":
                row = store.store_fact(ns, m["text"], category=m["cat"], trust_level="verified_oracle", verified_by="deterministic_oracle")
            else:
                row = store.store_playbook(ns, m["scope"], m["text"], trust_level="verified_oracle", verified_by="deterministic_oracle")
            key_to_id[m["key"]] = row["id"]
        for i in range(40):
            store.store_episode(ns, f"Build log #{i}: widget_{i}.py compiled cleanly.", kind="observation", trust_level="assistant_observed")

        r3_hits = 0
        lat_ms: list[float] = []
        for q, expected_key in T4_SPANISH_QUERIES:
            t0 = time.perf_counter()
            hits = store.recall(q, ns, limit=5, min_score=0.10, auto_inject=False, enable_bilingual=True)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            if key_to_id[expected_key] in [h["id"] for h in hits[:3]]:
                r3_hits += 1

        recall_at_3 = 100.0 * r3_hits / len(T4_SPANISH_QUERIES)
        assert recall_at_3 >= 90.0, f"Expected bilingual Recall@3 >= 90%, got {recall_at_3:.1f}%"
        assert _p95(lat_ms) < 10.0, f"Expected bilingual recall p95 < 10ms, got {_p95(lat_ms):.2f}ms"

        # Negative unrelated Spanish queries must return 0 auto-injections
        neg_fps = []
        for nq in T1_UNRELATED_ES:
            nhits = store.recall(nq, ns, auto_inject=True, enable_bilingual=True)
            if nhits:
                neg_fps.append((nq, nhits[0]["score"], nhits[0].get("bilingual_concepts")))
        assert neg_fps == [], f"Expected 0/20 negative ES false positives, got {neg_fps}"
    finally:
        store.close()

    # Int8 embedding quantization & strict DENSE_COSINE_FLOOR = 0.58 enforcement
    v_target = [0.9, 0.2, -0.3, 0.4, 0.1, 0.5, -0.2, 0.7]
    v_close = [0.88, 0.22, -0.28, 0.41, 0.12, 0.48, -0.19, 0.71]
    v_orth = [-0.2, 0.9, 0.4, 0.1, -0.7, 0.1, 0.5, -0.1]
    blob_t = quantize_embedding_int8(v_target)
    blob_c = quantize_embedding_int8(v_close)
    blob_o = quantize_embedding_int8(v_orth)
    assert cosine_similarity_int8(blob_t, blob_c) > 0.95
    assert cosine_similarity(dequantize_embedding_int8(blob_t), v_target) > 0.99
    assert cosine_similarity_int8(blob_t, blob_o) < DENSE_COSINE_FLOOR

    store_d = MemoryStore(tmp_path / "dense.db")
    try:
        fd = store_d.store_fact(
            "dense_ns",
            "Opaque semantic fact zeta-9901 without matching query words.",
            category="dense",
            trust_level="verified_oracle",
            verified_by="deterministic_oracle",
            embedding=v_target,
        )
        # Orthogonal vector (< 0.58 floor) -> NOT returned by dense floor
        h_orth = store_d.recall("unrelated phrase xyz", "dense_ns", auto_inject=True, query_embedding=v_orth)
        assert h_orth == []
        # Close vector (> 0.95) -> retrieved cleanly with dense_score >= DENSE_COSINE_FLOOR
        h_close = store_d.recall("unrelated phrase xyz", "dense_ns", auto_inject=False, min_score=0.05, query_embedding=v_close)
        assert any(h["id"] == fd["id"] and h["dense_score"] >= DENSE_COSINE_FLOOR for h in h_close)
    finally:
        store_d.close()


# ---------------------------------------------------------------------------
# 6. Item 3 & Integration: Web UI Session Security, /inspect Zero Side-Effect,
#    HTTP Supersede/Oracle-Lesson Fail-Closed, web_ui.html Single-Script & Node Syntax
# ---------------------------------------------------------------------------


def test_ui_session_same_origin_and_cross_site_rejection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient
    from inkling_lab import apex_server, swarm_board as sb_mod
    from inkling_lab.memory_store import LocalMemoryAuth
    from inkling_lab.swarm_board import SwarmManager

    mem_dir = tmp_path / "mem_ui"
    tok_path = tmp_path / "runtime" / "memory.token"
    monkeypatch.setenv("APEX_MEMORY_DIR", str(mem_dir))
    monkeypatch.setenv("APEX_MEMORY_TOKEN_PATH", str(tok_path))
    monkeypatch.setenv("APEX_MEMORY_MODE", "deterministic")
    test_mgr = SwarmManager(store_dir=tmp_path / "swarms")
    monkeypatch.setattr(sb_mod, "get_swarm_manager", lambda: test_mgr)

    proxy = apex_server.ApexSwarmProxy(backend_url="http://127.0.0.1:18888", backend_model="thinkingmachines/Inkling-2-Mini")
    app = apex_server.create_app(proxy)
    try:
        with TestClient(app, base_url="http://127.0.0.1:18940") as client:
            # Valid same-origin localhost request -> 200 + Cache-Control: no-store + token
            r_ok = client.get(
                "/v1/memory/ui_session",
                headers={"Host": "127.0.0.1:18940", "Sec-Fetch-Site": "same-origin"},
            )
            assert r_ok.status_code == 200
            assert "no-store" in r_ok.headers.get("cache-control", "").lower()
            body = r_ok.json()
            assert body["ok"] is True and body["token"] == proxy.get_memory_auth().token

            # Valid matching localhost Referer when Sec-Fetch-Site omitted -> 200
            r_ref_ok = client.get(
                "/v1/memory/ui_session",
                headers={"Host": "127.0.0.1:18940", "Referer": "http://127.0.0.1:18940/"},
            )
            assert r_ref_ok.status_code == 200

            # Attack vectors: ALL must fail closed with 403!
            attack_headers = [
                {"Host": "127.0.0.1:18940", "Sec-Fetch-Site": "cross-site"},
                {"Host": "127.0.0.1:18940", "Sec-Fetch-Site": "same-site"},
                {"Host": "127.0.0.1:18940", "Sec-Fetch-Site": "none"},
                {"Host": "127.0.0.1:18940", "Sec-Fetch-Site": "same-origin", "Origin": "https://evil.example"},
                {"Host": "127.0.0.1:18940", "Sec-Fetch-Site": "same-origin", "Origin": "http://127.0.0.1:9999"},
                {"Host": "evil.example:18940", "Sec-Fetch-Site": "same-origin"},
                {"Host": "127.0.0.1:18940"},  # Missing both Sec-Fetch-Site and Referer
                {"Host": "127.0.0.1:18940", "Referer": "https://evil.example/attack"},
            ]
            for hdrs in attack_headers:
                resp = client.get("/v1/memory/ui_session", headers=hdrs)
                assert resp.status_code == 403, f"Expected 403 for headers {hdrs}, got {resp.status_code}: {resp.text}"
    finally:
        for _st in proxy._memory_stores.values():
            _st.close()


def test_memory_inspect_zero_db_side_effects_and_wave2_http_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient
    from inkling_lab import apex_server, swarm_board as sb_mod
    from inkling_lab.memory_store import LocalMemoryAuth
    from inkling_lab.swarm_board import SwarmManager

    mem_dir = tmp_path / "mem_http_w2"
    tok_path = tmp_path / "runtime" / "memory.token"
    monkeypatch.setenv("APEX_MEMORY_DIR", str(mem_dir))
    monkeypatch.setenv("APEX_MEMORY_TOKEN_PATH", str(tok_path))
    monkeypatch.setenv("APEX_MEMORY_MODE", "deterministic")
    test_mgr = SwarmManager(store_dir=tmp_path / "swarms")
    monkeypatch.setattr(sb_mod, "get_swarm_manager", lambda: test_mgr)

    proxy = apex_server.ApexSwarmProxy(backend_url="http://127.0.0.1:18888", backend_model="thinkingmachines/Inkling-2-Mini")
    app = apex_server.create_app(proxy)
    tok = proxy.get_memory_auth().token
    auth_hdrs = {LocalMemoryAuth.TOKEN_HEADER: tok}

    try:
        with TestClient(app, base_url="http://127.0.0.1:18940") as client:
            # 1. /inspect requires auth
            assert client.get("/v1/memory/inspect", params={"namespace": "ghost_ns"}).status_code == 401

            # 2. /inspect on nonexistent namespace returns exists=False and creates 0 DB files on disk!
            r_ghost = client.get("/v1/memory/inspect", params={"namespace": "ghost_ns"}, headers=auth_hdrs)
            assert r_ghost.status_code == 200
            assert r_ghost.json()["exists"] is False
            assert list(mem_dir.glob("*.db*")) == [] if mem_dir.exists() else True

            # 3. Fail-closed oracle_lesson (untrusted -> 403, trusted -> 200 + fence stripped <=240c)
            r_ol_bad = client.post(
                "/v1/memory/store",
                headers=auth_hdrs,
                json={
                    "namespace": "w2_http",
                    "item_type": "oracle_lesson",
                    "error_signature": "AssertionError: bad",
                    "guardrail": "Never use float.",
                },
            )
            assert r_ol_bad.status_code == 403

            r_ol_ok = client.post(
                "/v1/memory/store",
                headers=auth_hdrs,
                json={
                    "namespace": "w2_http",
                    "item_type": "oracle_lesson",
                    "error_signature": "AssertionError: float drift",
                    "guardrail": "Use Decimal ROUND_HALF_EVEN for currency cents.\n```python\nx = 1\n```",
                    "scope_pattern": "billing/money.py",
                    "verified_by": "deterministic_oracle",
                },
            )
            assert r_ol_ok.status_code == 200
            ol_pb = r_ol_ok.json()["item"]["playbook"]
            assert "```" not in ol_pb["rule_text"] and len(ol_pb["rule_text"]) <= MAX_ORACLE_GUARDRAIL_CHARS

            # 4. Fail-closed action="supersede" (missing verified_by -> 403; trusted -> 200 with carry_unchanged)
            r_f1 = client.post(
                "/v1/memory/store",
                headers=auth_hdrs,
                json={
                    "namespace": "w2_http",
                    "item_type": "fact",
                    "category": "architecture",
                    "claim": "ApiPolicy v1: header='X-Old'; timeout_ms=1000; retry_mode=exponential_jitter",
                    "trust_level": "user_explicit",
                    "verified_by": "user_explicit",
                },
            )
            assert r_f1.status_code == 200
            f1_id = r_f1.json()["item"]["id"]

            r_sup_bad = client.post(
                "/v1/memory/store",
                headers=auth_hdrs,
                json={
                    "namespace": "w2_http",
                    "action": "supersede",
                    "old_fact_id": f1_id,
                    "new_claim": "ApiPolicy v2: header='X-Hijack'",
                },
            )
            assert r_sup_bad.status_code == 403

            r_sup_ok = client.post(
                "/v1/memory/store",
                headers=auth_hdrs,
                json={
                    "namespace": "w2_http",
                    "action": "supersede",
                    "old_fact_id": f1_id,
                    "new_claim": "ApiPolicy v2: header='X-New'; timeout_ms=2500",
                    "verified_by": "user_explicit",
                    "carry_unchanged": True,
                },
            )
            assert r_sup_ok.status_code == 200
            sup_claim = r_sup_ok.json()["item"]["claim"]
            assert "X-New" in sup_claim and "retry_mode=exponential_jitter" in sup_claim and "X-Old" not in sup_claim

            # 5. Bilingual ES->EN recall + constraints_only + session cooldown over HTTP
            r_rec1 = client.post(
                "/v1/memory/recall",
                headers=auth_hdrs,
                json={
                    "namespace": "w2_http",
                    "query": "redondeo decimal exacto céntimos de moneda facturación",
                    "auto_inject": True,
                    "session_id": "http_s1",
                    "turn_index": 1,
                    "enable_bilingual": True,
                    "constraints_only": True,
                },
            )
            assert r_rec1.status_code == 200
            d1 = r_rec1.json()
            assert len(d1["results"]) >= 1
            assert 'mode="constraints_only"' in d1["formatted"]

            # Immediate next turn suppressed by cooldown
            r_rec2 = client.post(
                "/v1/memory/recall",
                headers=auth_hdrs,
                json={
                    "namespace": "w2_http",
                    "query": "redondeo decimal exacto céntimos de moneda facturación",
                    "auto_inject": True,
                    "session_id": "http_s1",
                    "turn_index": 2,
                    "enable_bilingual": True,
                    "constraints_only": True,
                },
            )
            assert r_rec2.status_code == 200
            assert all(x["id"] != d1["results"][0]["id"] for x in r_rec2.json()["results"])

            # 6. Manual user_explicit harmful x2 -> auto-quarantine reflected in /inspect
            for _ in range(2):
                r_bad = client.post(
                    "/v1/memory/playbooks",
                    headers=auth_hdrs,
                    json={
                        "namespace": "w2_http",
                        "action": "record_outcome",
                        "playbook_id": ol_pb["id"],
                        "success": False,
                        "source": "user_explicit",
                    },
                )
                assert r_bad.status_code == 200
            assert r_bad.json()["playbook"]["status"] == "quarantined"

            r_insp = client.get("/v1/memory/inspect", params={"namespace": "w2_http"}, headers=auth_hdrs)
            assert r_insp.status_code == 200
            insp = r_insp.json()
            assert insp["exists"] is True
            assert any(p["id"] == ol_pb["id"] and p["status"] == "quarantined" for p in insp["playbooks"])
            assert any(f["id"] == r_sup_ok.json()["item"]["id"] for f in insp["facts"])
    finally:
        for _st in proxy._memory_stores.values():
            _st.close()


def test_web_ui_html_single_script_memory_tab_and_node_syntax():
    import re
    import shutil
    import subprocess

    html_path = REPO_ROOT / "inkling_lab" / "web_ui.html"
    raw = html_path.read_text(encoding="utf-8")

    # Exactly 1 <script> block in web_ui.html (critical UI architectural invariant!)
    open_scripts = re.findall(r"<script\b[^>]*>", raw, flags=re.IGNORECASE)
    close_scripts = re.findall(r"</script>", raw, flags=re.IGNORECASE)
    assert len(open_scripts) == 1 and len(close_scripts) == 1, (
        f"Expected exactly 1 <script> block, found open={len(open_scripts)}, close={len(close_scripts)}"
    )

    assert 'data-tab="memory"' in raw
    assert 'id="tab-memory"' in raw
    assert "/v1/memory/ui_session" in raw
    assert "/v1/memory/inspect" in raw

    # Verify zero inline onclick= inside #tab-memory panel and never storing memory token in localStorage
    m_panel = re.search(r'<section[^>]+id="tab-memory"[\s\S]*?</section>', raw)
    assert m_panel is not None
    assert "onclick=" not in m_panel.group(0).lower()
    assert "localStorage.setItem('apex_memory_token" not in raw
    assert 'localStorage.setItem("apex_memory_token' not in raw

    # Validate JS syntax via Node if installed
    node_bin = shutil.which("node")
    if node_bin:
        m_js = re.search(r"<script\b[^>]*>([\s\S]*?)</script>", raw, flags=re.IGNORECASE)
        assert m_js is not None
        proc = subprocess.run(
            [node_bin, "-e", "let s='';process.stdin.on('data',c=>s+=c);process.stdin.on('end',()=>{new Function(s);console.log('JS_OK');});"],
            input=m_js.group(1),
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0 and "JS_OK" in proc.stdout, f"Node JS syntax check failed: {proc.stderr}"


def test_mcp_and_payload_sanitizer_wave2_backcompat(monkeypatch: pytest.MonkeyPatch):
    import inspect
    from inkling_lab import apex_server, mcp_server, tool_swarm

    # Default MCP tools stay at 4 core tools (9 only when APEX_MCP_MEMORY_TOOLS=1)
    monkeypatch.delenv("APEX_MCP_MEMORY_TOOLS", raising=False)
    monkeypatch.delenv("APEX_MEMORY_NAMESPACE", raising=False)
    monkeypatch.setenv("APEX_MEMORY_MODE", "off")
    assert mcp_server._memory_tools_enabled() is False
    assert len(mcp_server.TOOLS_SPEC) == 4
    monkeypatch.setenv("APEX_MCP_MEMORY_TOOLS", "1")
    assert mcp_server._memory_tools_enabled() is True
    tools_9 = list(mcp_server.TOOLS_SPEC) + list(mcp_server.MEMORY_TOOLS_SPEC)
    assert len(tools_9) == 9
    recall_tool = [t for t in tools_9 if t["name"] == "memory_recall"][0]
    props = recall_tool["inputSchema"]["properties"]
    assert "enable_bilingual" in props and "constraints_only" in props

    # run_tool_swarm accepts optional memory_store & memory_namespace
    sig = inspect.signature(tool_swarm.run_tool_swarm)
    assert "memory_store" in sig.parameters and "memory_namespace" in sig.parameters

    # _prepare_backend_payload strips internal Wave A memory metadata keys
    proxy = apex_server.ApexSwarmProxy(backend_url="http://127.0.0.1:18888", backend_model="thinkingmachines/Inkling-2-Mini")
    clean = proxy._prepare_backend_payload(
        {
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}],
            "apex_turn_index": 3,
            "apex_memory_playbook_ids": ["pb_1"],
        }
    )
    assert "apex_turn_index" not in clean and "apex_memory_playbook_ids" not in clean
