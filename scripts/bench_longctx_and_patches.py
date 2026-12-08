#!/usr/bin/env python3
"""Anti-Contamination Held-Out Benchmark for Surgical Patching & Long-Context Audits.

Includes 6 brand-new held-out deterministic tasks (zero overlap with v3.1-extreme):
  Surgical Patches (3 tasks):
    - P1_lease_fencing_4bugs_sr       : Single-file SEARCH/REPLACE (4-bug distributed lease/fencing state machine)
    - P2_multifile_rate_quota_sr      : Multi-file 2-module SEARCH/REPLACE with coupled atomic quota invariant
    - P3_unified_diff_cron_matcher    : Standard unified diff (---/+++/@@) 4-bug POSIX cron matcher & next_fire

  Long-Context Multi-Hop Audits (3 tasks, ~24K / ~30K / ~36K tokens):
    - LC1_24k_cloud_egress_audit      : ~24K-token 16-file multi-region cloud egress & credit audit (3 red herrings)
    - LC2_30k_supply_chain_bom_audit  : ~30K-token 18-file recursive BOM scrap + quarterly customs tariff audit (4 red herrings)
    - LC3_36k_incident_config_audit   : ~36K-token 20-segment mixed logs + rollout YAML + gateway services 5-hop audit (3 decoys)

Also supports `--suite pillar_f` or `--suite all` to run official `v3.1-extreme` Pillar F
(`T1_mvcc_tx_5bugs_surgical`, `T2_multi_fx_hold_audit`, `T3_12task_3lock_dag_opt`, `T4_28k_dualbug_5hop`)
through the exact same CLI harness for clean head-to-head A/B comparisons.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import llm_eval_catalog as v2
import llm_eval_catalog_v3 as v3


@dataclasses.dataclass
class BenchTask:
    task_id: str
    category: str  # "patch" | "longctx" | "pillar_f"
    title: str
    weight: float
    system_prompt: str
    user_prompt: str
    grader: Callable[[str], tuple[float, str]]
    max_tokens_think: int = 12288
    max_tokens_no_think: int = 4096


# ============================================================================
# Deterministic Patch Appliers (Single-file SR, Multi-file SR, Unified Diff)
# ============================================================================

_SR_BLOCK_RE = re.compile(
    r"<<<<<<<\s*SEARCH\r?\n(.*?)\r?\n=======\r?\n(.*?)\r?\n>>>>>>>\s*REPLACE",
    re.DOTALL,
)

_FILE_HEADER_RE = re.compile(
    r"(?:^|\n)(?:#\s*===\s*FILE:\s*([^\n=]+?)\s*===|---\s*a/([^\s\n]+)|FILE:\s*([^\s\n]+)|###\s*`?([A-Za-z0-9_./-]+\.py)`?)",
    re.MULTILINE,
)


def apply_single_file_sr(base_source: str, response: str) -> tuple[str, int, int]:
    """Apply exact SEARCH/REPLACE blocks to a single source file (line-based, non-greedy)."""
    out = base_source
    applied = 0
    failed = 0
    lines = response.splitlines()
    i = 0
    while i < len(lines):
        if re.match(r"^<{7}\s*SEARCH\s*$", lines[i]):
            i += 1
            s_lines = []
            while i < len(lines) and not re.match(r"^={7}\s*$", lines[i]):
                s_lines.append(lines[i])
                i += 1
            if i >= len(lines):
                failed += 1
                break
            i += 1
            r_lines = []
            while i < len(lines) and not re.match(r"^>{7}\s*REPLACE\s*$", lines[i]):
                r_lines.append(lines[i])
                i += 1
            if i >= len(lines):
                failed += 1
                break
            i += 1
            search_s = "\n".join(s_lines)
            replace_s = "\n".join(r_lines)
            if not search_s.strip():
                failed += 1
                continue
            if out.count(search_s) == 1:
                out = out.replace(search_s, replace_s, 1)
                applied += 1
            else:
                failed += 1
        else:
            i += 1
    return out, applied, failed


def apply_multifile_sr(
    base_files: dict[str, str], response: str
) -> tuple[dict[str, str], int, int, list[str]]:
    """Apply multi-file SEARCH/REPLACE blocks cleanly across named modules.

    Supports explicit file headers (`# === FILE: name.py ===`, `FILE: name.py`,
    `### name.py`) before blocks, and falls back to unambiguous unique-file
    matching when a block has no explicit header.
    """
    patched = dict(base_files)
    applied = 0
    failed = 0
    notes: list[str] = []

    headers: list[tuple[int, str]] = []
    for m in _FILE_HEADER_RE.finditer(response):
        raw_name = next((g for g in m.groups() if g), "").strip()
        if not raw_name:
            continue
        base_name = os.path.basename(raw_name.strip("`'\" "))
        for known in base_files:
            if known == raw_name or os.path.basename(known) == base_name:
                headers.append((m.start(), known))
                break

    blocks = list(_SR_BLOCK_RE.finditer(response))
    if not blocks:
        return patched, 0, 1, ["No SEARCH/REPLACE blocks found"]

    for bm in blocks:
        search_txt = bm.group(1)
        replace_txt = bm.group(2)
        pos = bm.start()

        target_file: str | None = None
        for hpos, hname in headers:
            if hpos < pos:
                target_file = hname
            else:
                break

        candidates: list[str] = []
        if target_file and search_txt in patched[target_file]:
            candidates = [target_file]
        else:
            matching = [fn for fn, src in patched.items() if search_txt in src]
            if len(matching) == 1:
                candidates = matching
            elif target_file and target_file in matching:
                candidates = [target_file]

        if len(candidates) == 1:
            fn = candidates[0]
            if patched[fn].count(search_txt) == 1:
                patched[fn] = patched[fn].replace(search_txt, replace_txt, 1)
                applied += 1
            else:
                failed += 1
                notes.append(f"Ambiguous SEARCH match in {fn}")
        else:
            failed += 1
            notes.append(f"SEARCH block failed to match uniquely (hint={target_file})")

    return patched, applied, failed, notes


def _strip_diff_fences(text: str) -> str:
    m = re.search(r"```(?:diff|patch)?\r?\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    return m.group(1) if m else text


def apply_unified_diff(base_source: str, response: str) -> tuple[str, int, int, list[str]]:
    """Strict, deterministic unified-diff applier (fuzz=0 with safe line-offset search).

    Parses standard `@@ -old_start,old_count +new_start,new_count @@` hunks.
    Requires exact verbatim match of all context (` `) and removed (`-`) lines.
    """
    diff_text = _strip_diff_fences(response)
    lines = diff_text.splitlines()
    hunks: list[tuple[int, list[str], list[str]]] = []

    hunk_re = re.compile(r"^@@\s+-(\d+)(?:,(\d+))?\s+\+(\d+)(?:,(\d+))?\s+@@")
    i = 0
    while i < len(lines):
        m = hunk_re.match(lines[i])
        if not m:
            i += 1
            continue
        old_start = int(m.group(1))
        i += 1
        old_chunk: list[str] = []
        new_chunk: list[str] = []
        while i < len(lines):
            ln = lines[i]
            if ln.startswith("@@ ") or ln.startswith("--- ") or ln.startswith("+++ ") or ln.startswith("diff --git "):
                break
            if ln.startswith("\\ No newline"):
                i += 1
                continue
            if ln.startswith(" "):
                old_chunk.append(ln[1:])
                new_chunk.append(ln[1:])
            elif ln.startswith("-"):
                old_chunk.append(ln[1:])
            elif ln.startswith("+"):
                new_chunk.append(ln[1:])
            elif ln == "":
                if i + 1 < len(lines) and lines[i + 1][:1] in (" ", "+", "-"):
                    old_chunk.append("")
                    new_chunk.append("")
                else:
                    break
            else:
                break
            i += 1
        if old_chunk or new_chunk:
            hunks.append((old_start, old_chunk, new_chunk))

    if not hunks:
        return base_source, 0, 1, ["No unified diff hunks (@@ ... @@) found"]

    src_lines = base_source.splitlines()
    offset = 0
    applied = 0
    failed = 0
    notes: list[str] = []

    for old_start, old_chunk, new_chunk in hunks:
        n_old = len(old_chunk)
        expected_idx = max(0, old_start - 1 + offset)
        matched_idx: int | None = None

        if n_old == 0:
            matched_idx = min(expected_idx, len(src_lines))
        elif src_lines[expected_idx : expected_idx + n_old] == old_chunk:
            matched_idx = expected_idx
        else:
            found: list[int] = []
            for pos in range(0, len(src_lines) - n_old + 1):
                if src_lines[pos : pos + n_old] == old_chunk:
                    found.append(pos)
            if len(found) == 1:
                matched_idx = found[0]
            elif found:
                near = sorted(found, key=lambda p: abs(p - expected_idx))
                if abs(near[0] - expected_idx) <= 15 and (
                    len(near) == 1 or abs(near[0] - expected_idx) < abs(near[1] - expected_idx)
                ):
                    matched_idx = near[0]

        if matched_idx is None:
            failed += 1
            notes.append(f"Hunk at line {old_start} failed to match verbatim")
            continue

        src_lines[matched_idx : matched_idx + n_old] = new_chunk
        offset += len(new_chunk) - n_old
        applied += 1

    trailing_nl = "\n" if base_source.endswith("\n") else ""
    return "\n".join(src_lines) + trailing_nl, applied, failed, notes


def run_multifile_python_harness(
    files: dict[str, str], harness_code: str, timeout: int = 12
) -> tuple[float, str]:
    """Execute a multi-file Python test harness in an isolated temp directory."""
    with tempfile.TemporaryDirectory(prefix="apex_bench_mf_") as td:
        td_path = Path(td)
        for rel_name, content in files.items():
            fp = td_path / rel_name
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(content, encoding="utf-8")
        runner = td_path / "_run_harness.py"
        runner.write_text("import sys\nsys.path.insert(0, " + repr(str(td_path)) + ")\n" + harness_code, encoding="utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", str(runner)],
                cwd=str(td_path),
                capture_output=True,
                text=True,
                timeout=timeout,
                env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(td_path)},
            )
        except subprocess.TimeoutExpired:
            return 0.0, f"Timeout ({timeout}s)"
        out = (proc.stdout or "").strip()
        err = (proc.stderr or "").strip()
        m = re.search(r"BENCH_SCORE:(\d+)/(\d+)(?:\|(.*))?$", out, re.MULTILINE)
        if m:
            passed, total = int(m.group(1)), int(m.group(2))
            extra = (m.group(3) or "").strip()
            detail = f"{passed}/{total} passed" + (f" | {extra[:160]}" if extra else "")
            return (passed / total if total > 0 else 0.0), detail
        return 0.0, f"Harness error (rc={proc.returncode}): {(err or out)[:200]}"


# ============================================================================
# TASK P1: Single-file SEARCH/REPLACE — 4-bug Distributed Lease & Fencing Store
# ============================================================================

_P1_LEASE_SOURCE = '''from dataclasses import dataclass


class LeaseError(Exception):
    pass


class StaleTokenError(LeaseError):
    pass


@dataclass
class Lease:
    resource: str
    owner: str
    token: int
    granted_at: int
    expires_at: int


class LeaseManager:
    def __init__(self) -> None:
        self.next_token: int = 1
        self.leases: dict[str, Lease] = {}
        self.waiters: dict[str, list[tuple[str, int]]] = {}
        self.high_water: dict[str, int] = {}
        self.storage: dict[tuple[str, str], object] = {}

    def _alloc_token(self) -> int:
        tok = self.next_token
        self.next_token += 1
        return tok

    def _purge_if_expired(self, resource: str, now: int) -> None:
        lease = self.leases.get(resource)
        if lease is not None and now > lease.expires_at:
            del self.leases[resource]

    def current_lease(self, resource: str, now: int) -> Lease | None:
        self._purge_if_expired(resource, now)
        return self.leases.get(resource)

    def acquire(self, resource: str, owner: str, now: int, ttl: int) -> Lease | None:
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        self._purge_if_expired(resource, now)
        if resource in self.leases:
            self.waiters.setdefault(resource, []).append((owner, ttl))
            return None
        tok = self._alloc_token()
        lease = Lease(
            resource=resource,
            owner=owner,
            token=tok,
            granted_at=now,
            expires_at=now + ttl,
        )
        self.leases[resource] = lease
        return lease

    def renew(self, resource: str, owner: str, token: int, now: int, ttl: int) -> Lease:
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        lease = self.leases.get(resource)
        if lease is None or lease.owner != owner:
            raise LeaseError("no active lease for owner")
        lease.expires_at = lease.expires_at + ttl
        return lease

    def release(self, resource: str, owner: str, token: int, now: int) -> Lease | None:
        self._purge_if_expired(resource, now)
        lease = self.leases.get(resource)
        if lease is None or lease.owner != owner or lease.token != token:
            raise LeaseError("cannot release lease")
        del self.leases[resource]
        q = self.waiters.get(resource)
        if q:
            next_owner, next_ttl = q.pop()
            promoted = Lease(
                resource=resource,
                owner=next_owner,
                token=token,
                granted_at=now,
                expires_at=now + next_ttl,
            )
            self.leases[resource] = promoted
            return promoted
        return None

    def write_with_fence(
        self, resource: str, token: int, key: str, value: object, now: int
    ) -> None:
        if token <= 0:
            raise StaleTokenError("invalid token")
        lease = self.leases.get(resource)
        if lease is not None and lease.token != token:
            raise StaleTokenError("lease token mismatch")
        self.high_water[resource] = token
        self.storage[(resource, key)] = value
'''

_P1_HARNESS = '''
def _run_tests():
    passed = 0
    errs = []
    tests = []

    def t1_expiry_boundary():
        lm = LeaseManager()
        l1 = lm.acquire("db-a", "alice", now=10, ttl=5)
        assert l1 is not None and l1.expires_at == 15
        assert lm.current_lease("db-a", now=14) is not None
        assert lm.current_lease("db-a", now=15) is None, "lease must expire at now == expires_at"
        l2 = lm.acquire("db-a", "bob", now=15, ttl=10)
        assert l2 is not None and l2.owner == "bob" and l2.token > l1.token
    tests.append(("expiry_boundary", t1_expiry_boundary))

    def t2_renew_semantics():
        lm = LeaseManager()
        l1 = lm.acquire("db-b", "alice", now=10, ttl=5)
        r = lm.renew("db-b", "alice", l1.token, now=12, ttl=5)
        assert r.expires_at == 17, f"expected expires_at=17 (now+ttl), got {r.expires_at}"
        assert r.token == l1.token
        try:
            lm.renew("db-b", "alice", l1.token + 99, now=13, ttl=5)
            raise AssertionError("stale token renew must raise LeaseError")
        except LeaseError:
            pass
        try:
            lm.renew("db-b", "alice", l1.token, now=17, ttl=5)
            raise AssertionError("expired lease renew must raise LeaseError")
        except LeaseError:
            pass
    tests.append(("renew_semantics", t2_renew_semantics))

    def t3_fifo_waiter_monotonic_token():
        lm = LeaseManager()
        l1 = lm.acquire("db-c", "alice", now=0, ttl=20)
        assert lm.acquire("db-c", "bob", now=1, ttl=10) is None
        assert lm.acquire("db-c", "carol", now=2, ttl=15) is None
        p1 = lm.release("db-c", "alice", l1.token, now=5)
        assert p1 is not None and p1.owner == "bob", f"FIFO violated: got {p1}"
        assert p1.token > l1.token, "promoted waiter must get fresh strictly greater token"
        assert p1.granted_at == 5 and p1.expires_at == 15
        p2 = lm.release("db-c", "bob", p1.token, now=8)
        assert p2 is not None and p2.owner == "carol"
        assert p2.token > p1.token
        assert p2.expires_at == 23
    tests.append(("fifo_waiter_monotonic", t3_fifo_waiter_monotonic_token))

    def t4_fenced_writes():
        lm = LeaseManager()
        la = lm.acquire("db-d", "alice", now=0, ttl=10)
        lm.write_with_fence("db-d", la.token, "k", "v1", now=2)
        lb = lm.acquire("db-d", "bob", now=10, ttl=10)
        assert lb is not None and lb.token > la.token
        try:
            lm.write_with_fence("db-d", la.token, "k", "stale", now=12)
            raise AssertionError("stale token must fail while newer lease active")
        except StaleTokenError:
            pass
        lm.write_with_fence("db-d", lb.token, "k", "v2", now=13)
        lm.release("db-d", "bob", lb.token, now=14)
        try:
            lm.write_with_fence("db-d", la.token, "k", "zombie", now=15)
            raise AssertionError("stale token < high_water must raise StaleTokenError")
        except StaleTokenError:
            pass
        assert lm.high_water["db-d"] == lb.token
        assert lm.storage[("db-d", "k")] == "v2"
        lc = lm.acquire("db-d", "carol", now=20, ttl=5)
        assert lc is not None and lc.token > lb.token
        lm.write_with_fence("db-d", lb.token, "k", "v2b", now=25)
        assert lm.storage[("db-d", "k")] == "v2b"
        assert lm.high_water["db-d"] == lb.token
    tests.append(("fenced_writes", t4_fenced_writes))

    def t5_combined_lifecycle():
        lm = LeaseManager()
        l1 = lm.acquire("res", "w1", now=100, ttl=10)
        lm.acquire("res", "w2", now=102, ttl=8)
        lm.acquire("res", "w3", now=103, ttl=8)
        lm.renew("res", "w1", l1.token, now=105, ttl=10)
        assert lm.current_lease("res", now=114).owner == "w1"
        p = lm.release("res", "w1", l1.token, now=110)
        assert p.owner == "w2" and p.token > l1.token and p.expires_at == 118
        lm.write_with_fence("res", p.token, "x", 42, now=112)
        try:
            lm.write_with_fence("res", l1.token, "x", 99, now=119)
            raise AssertionError("old token should fail after p wrote")
        except StaleTokenError:
            pass
        l4 = lm.acquire("res", "w4", now=118, ttl=5)
        assert l4 is not None and l4.owner == "w4" and l4.token > p.token
    tests.append(("combined_lifecycle", t5_combined_lifecycle))

    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as exc:
            errs.append(f"{name}: {type(exc).__name__}: {exc}")
    print(f"BENCH_SCORE:{passed}/{len(tests)}|{'; '.join(errs)}")

_run_tests()
'''

_P1_REFERENCE_PATCH = '''<<<<<<< SEARCH
    def _purge_if_expired(self, resource: str, now: int) -> None:
        lease = self.leases.get(resource)
        if lease is not None and now > lease.expires_at:
            del self.leases[resource]
=======
    def _purge_if_expired(self, resource: str, now: int) -> None:
        lease = self.leases.get(resource)
        if lease is not None and now >= lease.expires_at:
            del self.leases[resource]
>>>>>>> REPLACE

<<<<<<< SEARCH
    def renew(self, resource: str, owner: str, token: int, now: int, ttl: int) -> Lease:
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        lease = self.leases.get(resource)
        if lease is None or lease.owner != owner:
            raise LeaseError("no active lease for owner")
        lease.expires_at = lease.expires_at + ttl
        return lease
=======
    def renew(self, resource: str, owner: str, token: int, now: int, ttl: int) -> Lease:
        if ttl <= 0:
            raise ValueError("ttl must be positive")
        self._purge_if_expired(resource, now)
        lease = self.leases.get(resource)
        if lease is None or lease.owner != owner or lease.token != token:
            raise LeaseError("no active lease for owner")
        lease.expires_at = now + ttl
        return lease
>>>>>>> REPLACE

<<<<<<< SEARCH
        if q:
            next_owner, next_ttl = q.pop()
            promoted = Lease(
                resource=resource,
                owner=next_owner,
                token=token,
                granted_at=now,
                expires_at=now + next_ttl,
            )
=======
        if q:
            next_owner, next_ttl = q.pop(0)
            promoted = Lease(
                resource=resource,
                owner=next_owner,
                token=self._alloc_token(),
                granted_at=now,
                expires_at=now + next_ttl,
            )
>>>>>>> REPLACE

<<<<<<< SEARCH
    def write_with_fence(
        self, resource: str, token: int, key: str, value: object, now: int
    ) -> None:
        if token <= 0:
            raise StaleTokenError("invalid token")
        lease = self.leases.get(resource)
        if lease is not None and lease.token != token:
            raise StaleTokenError("lease token mismatch")
        self.high_water[resource] = token
        self.storage[(resource, key)] = value
=======
    def write_with_fence(
        self, resource: str, token: int, key: str, value: object, now: int
    ) -> None:
        if token <= 0:
            raise StaleTokenError("invalid token")
        self._purge_if_expired(resource, now)
        if token < self.high_water.get(resource, 0):
            raise StaleTokenError("stale fencing token")
        lease = self.leases.get(resource)
        if lease is not None and lease.token > token:
            raise StaleTokenError("active lease has newer fencing token")
        self.high_water[resource] = max(self.high_water.get(resource, 0), token)
        self.storage[(resource, key)] = value
>>>>>>> REPLACE
'''


def _grade_p1(resp: str) -> tuple[float, str]:
    patched, applied, failed = apply_single_file_sr(_P1_LEASE_SOURCE, resp)
    if applied == 0:
        return 0.0, f"No SEARCH/REPLACE blocks applied (failed={failed})"
    frac, detail = run_multifile_python_harness({"lease_mod.py": patched + "\n" + _P1_HARNESS}, "import lease_mod\n")
    if failed > 0:
        detail += f" [failed_hunks={failed}]"
    return frac, detail


# ============================================================================
# TASK P2: Multi-file 2-module SEARCH/REPLACE with Coupled Atomic Quota Invariant
# ============================================================================

_P2_TOKEN_BUCKET_SOURCE = '''class TokenBucket:
    def __init__(self, capacity: int, refill_rate_per_sec: int, start_ms: int = 0) -> None:
        if capacity <= 0 or refill_rate_per_sec <= 0:
            raise ValueError("capacity and refill_rate_per_sec must be positive")
        self.capacity = int(capacity)
        self.refill_rate_per_sec = int(refill_rate_per_sec)
        self.tokens = int(capacity)
        self.last_ms = int(start_ms)

    def refill(self, now_ms: int) -> None:
        elapsed_ms = now_ms - self.last_ms
        added = (elapsed_ms // 1000) * self.refill_rate_per_sec
        self.tokens = min(self.capacity, self.tokens + added)
        self.last_ms = now_ms

    def consume(self, tokens: int, now_ms: int) -> tuple[bool, int]:
        self.refill(now_ms)
        if tokens <= 0:
            return True, 0
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True, 0
        deficit = tokens - self.tokens
        wait_ms = (deficit * 1000) // self.refill_rate_per_sec
        return False, wait_ms
'''

_P2_TENANT_ROUTER_SOURCE = '''from token_bucket import TokenBucket


class TenantQuotaRouter:
    def __init__(
        self,
        global_capacity: int,
        global_rate_per_sec: int,
        default_tenant_capacity: int,
        default_tenant_rate_per_sec: int,
        start_ms: int = 0,
    ) -> None:
        self.global_bucket = TokenBucket(global_capacity, global_rate_per_sec, start_ms=start_ms)
        self.default_tenant_capacity = default_tenant_capacity
        self.default_tenant_rate_per_sec = default_tenant_rate_per_sec
        self.start_ms = start_ms
        self.tenants: dict[str, TokenBucket] = {}

    def get_tenant_bucket(self, tenant_id: str) -> TokenBucket:
        if tenant_id not in self.tenants:
            self.tenants[tenant_id] = TokenBucket(
                self.default_tenant_capacity,
                self.default_tenant_rate_per_sec,
                start_ms=self.start_ms,
            )
        return self.tenants[tenant_id]

    def admit(self, tenant_id: str, cost: int, now_ms: int) -> tuple[bool, int]:
        tb = self.get_tenant_bucket(tenant_id)
        ok_t, wait_t = tb.consume(cost, now_ms)
        if not ok_t:
            return False, wait_t
        ok_g, wait_g = self.global_bucket.consume(cost, now_ms)
        if not ok_g:
            return False, wait_g
        return True, 0
'''

_P2_BASE_FILES = {
    "token_bucket.py": _P2_TOKEN_BUCKET_SOURCE,
    "tenant_router.py": _P2_TENANT_ROUTER_SOURCE,
}

_P2_HARNESS = '''
from token_bucket import TokenBucket
from tenant_router import TenantQuotaRouter

def _run_tests():
    passed = 0
    errs = []
    tests = []

    def t1_subsecond_fixed_point_refill():
        b = TokenBucket(capacity=5, refill_rate_per_sec=2, start_ms=0)
        assert b.consume(5, now_ms=0) == (True, 0)
        assert b.consume(1, now_ms=250)[0] is False
        assert b.consume(1, now_ms=500) == (True, 0)
        assert b.consume(1, now_ms=750)[0] is False
        assert b.consume(1, now_ms=1000) == (True, 0)
    tests.append(("subsecond_refill", t1_subsecond_fixed_point_refill))

    def t2_backward_clock_skew():
        b = TokenBucket(capacity=10, refill_rate_per_sec=2, start_ms=0)
        assert b.consume(8, now_ms=1000) == (True, 0)
        assert b.consume(1, now_ms=200) == (True, 0)
        assert b.consume(2, now_ms=1500) == (True, 0)
        ok, _ = b.consume(1, now_ms=1500)
        assert ok is False, "backward skew must not have inflated future elapsed time"
    tests.append(("backward_clock_skew", t2_backward_clock_skew))

    def t3_ceil_wait_and_over_capacity():
        b = TokenBucket(capacity=5, refill_rate_per_sec=3, start_ms=0)
        assert b.consume(5, now_ms=0) == (True, 0)
        ok, wait = b.consume(1, now_ms=0)
        assert ok is False and wait == 334, f"expected ceiling wait_ms=334, got {wait}"
        assert b.consume(1, now_ms=333)[0] is False
        assert b.consume(1, now_ms=334) == (True, 0)
        ok2, wait2 = b.consume(6, now_ms=5000)
        assert (ok2, wait2) == (False, -1), f"over-capacity must return (False, -1), got {(ok2, wait2)}"
        assert b.consume(5, now_ms=5000) == (True, 0)
    tests.append(("ceil_wait_over_capacity", t3_ceil_wait_and_over_capacity))

    def t4_atomic_two_bucket_debit():
        r = TenantQuotaRouter(
            global_capacity=6, global_rate_per_sec=2,
            default_tenant_capacity=5, default_tenant_rate_per_sec=1,
            start_ms=0,
        )
        assert r.admit("alice", 5, now_ms=0) == (True, 0)
        ok, wait = r.admit("bob", 4, now_ms=0)
        assert ok is False and wait == 1500, f"expected (False, 1500), got {(ok, wait)}"
        assert r.admit("bob", 4, now_ms=1500) == (True, 0)
        assert r.tenants["bob"].check_wait_ms(1, now_ms=1500) == 0 and r.tenants["bob"].check_wait_ms(2, now_ms=1500) == 1000, "bob should have exactly 1 token left after atomic debit"
        assert r.admit("bob", 1, now_ms=1500) == (False, 500)
        assert r.admit("bob", 1, now_ms=2000) == (True, 0)
    tests.append(("atomic_two_bucket", t4_atomic_two_bucket_debit))

    def t5_combined_wait_and_impossible_propagation():
        r = TenantQuotaRouter(
            global_capacity=4, global_rate_per_sec=2,
            default_tenant_capacity=6, default_tenant_rate_per_sec=5,
            start_ms=0,
        )
        assert r.admit("t1", 4, now_ms=0) == (True, 0)
        ok, wait = r.admit("t1", 3, now_ms=0)
        assert (ok, wait) == (False, 1500), f"expected (False, 1500), got {(ok, wait)}"
        ok2, wait2 = r.admit("t1", 5, now_ms=10000)
        assert (ok2, wait2) == (False, -1), f"expected (False, -1), got {(ok2, wait2)}"
        assert r.admit("t1", 4, now_ms=10000) == (True, 0)
    tests.append(("combined_wait_propagation", t5_combined_wait_and_impossible_propagation))

    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as exc:
            errs.append(f"{name}: {type(exc).__name__}: {exc}")
    print(f"BENCH_SCORE:{passed}/{len(tests)}|{'; '.join(errs)}")

_run_tests()
'''

_P2_REFERENCE_PATCH = '''# === FILE: token_bucket.py ===
<<<<<<< SEARCH
        self.capacity = int(capacity)
        self.refill_rate_per_sec = int(refill_rate_per_sec)
        self.tokens = int(capacity)
        self.last_ms = int(start_ms)

    def refill(self, now_ms: int) -> None:
        elapsed_ms = now_ms - self.last_ms
        added = (elapsed_ms // 1000) * self.refill_rate_per_sec
        self.tokens = min(self.capacity, self.tokens + added)
        self.last_ms = now_ms

    def consume(self, tokens: int, now_ms: int) -> tuple[bool, int]:
        self.refill(now_ms)
        if tokens <= 0:
            return True, 0
        if self.tokens >= tokens:
            self.tokens -= tokens
            return True, 0
        deficit = tokens - self.tokens
        wait_ms = (deficit * 1000) // self.refill_rate_per_sec
        return False, wait_ms
=======
        self.capacity = int(capacity)
        self.refill_rate_per_sec = int(refill_rate_per_sec)
        self._milli_tokens = self.capacity * 1000
        self.tokens = int(capacity)
        self.last_ms = int(start_ms)

    def refill(self, now_ms: int) -> None:
        if now_ms <= self.last_ms:
            return
        elapsed_ms = now_ms - self.last_ms
        self._milli_tokens = min(
            self.capacity * 1000,
            self._milli_tokens + elapsed_ms * self.refill_rate_per_sec,
        )
        self.tokens = self._milli_tokens // 1000
        self.last_ms = now_ms

    def check_wait_ms(self, tokens: int, now_ms: int) -> int:
        self.refill(now_ms)
        if tokens <= 0:
            return 0
        if tokens > self.capacity:
            return -1
        need_milli = tokens * 1000
        if self._milli_tokens >= need_milli:
            return 0
        deficit_milli = need_milli - self._milli_tokens
        return (deficit_milli + self.refill_rate_per_sec - 1) // self.refill_rate_per_sec

    def consume(self, tokens: int, now_ms: int) -> tuple[bool, int]:
        wait_ms = self.check_wait_ms(tokens, now_ms)
        if wait_ms != 0:
            return False, wait_ms
        if tokens > 0:
            self._milli_tokens -= tokens * 1000
            self.tokens = self._milli_tokens // 1000
        return True, 0
>>>>>>> REPLACE

# === FILE: tenant_router.py ===
<<<<<<< SEARCH
    def admit(self, tenant_id: str, cost: int, now_ms: int) -> tuple[bool, int]:
        tb = self.get_tenant_bucket(tenant_id)
        ok_t, wait_t = tb.consume(cost, now_ms)
        if not ok_t:
            return False, wait_t
        ok_g, wait_g = self.global_bucket.consume(cost, now_ms)
        if not ok_g:
            return False, wait_g
        return True, 0
=======
    def admit(self, tenant_id: str, cost: int, now_ms: int) -> tuple[bool, int]:
        tb = self.get_tenant_bucket(tenant_id)
        wait_t = tb.check_wait_ms(cost, now_ms)
        wait_g = self.global_bucket.check_wait_ms(cost, now_ms)
        if wait_t < 0 or wait_g < 0:
            return False, -1
        if wait_t > 0 or wait_g > 0:
            return False, max(wait_t, wait_g)
        tb.consume(cost, now_ms)
        self.global_bucket.consume(cost, now_ms)
        return True, 0
>>>>>>> REPLACE
'''


def _grade_p2(resp: str) -> tuple[float, str]:
    patched_files, applied, failed, notes = apply_multifile_sr(_P2_BASE_FILES, resp)
    if applied == 0:
        return 0.0, f"No SEARCH/REPLACE blocks applied ({'; '.join(notes[:2])})"
    frac, detail = run_multifile_python_harness(patched_files, _P2_HARNESS)
    if failed > 0:
        detail += f" [failed_hunks={failed}]"
    return frac, detail


# ============================================================================
# TASK P3: Unified Diff (--- / +++ / @@) — 4-bug POSIX Cron Schedule Matcher
# ============================================================================

_P3_CRON_SOURCE = '''from datetime import datetime, timedelta


def _parse_field(spec: str, min_val: int, max_val: int, is_dow: bool = False) -> set[int]:
    values: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            raise ValueError("empty cron field part")
        if "/" in part:
            base, step_s = part.split("/", 1)
            step = int(step_s)
            if step <= 0:
                raise ValueError("step must be positive")
        else:
            base, step = part, 1

        if base == "*":
            lo, hi = min_val, max_val
        elif "-" in base:
            lo_s, hi_s = base.split("-", 1)
            lo, hi = int(lo_s), int(hi_s)
        else:
            val = int(base)
            if val < min_val or val > max_val:
                raise ValueError(f"value out of range: {val}")
            values.add(val)
            continue

        if lo < min_val or hi > max_val or lo > hi:
            raise ValueError(f"range out of bounds: {lo}-{hi}")
        for v in range(lo, hi, step):
            values.add(v)
    return values


def matches(expr: str, dt: datetime) -> bool:
    fields = expr.strip().split()
    if len(fields) != 5:
        raise ValueError("cron expression must have 5 fields")
    min_s, hour_s, dom_s, mon_s, dow_s = fields
    mins = _parse_field(min_s, 0, 59)
    hours = _parse_field(hour_s, 0, 23)
    doms = _parse_field(dom_s, 1, 31)
    mons = _parse_field(mon_s, 1, 12)
    dows = _parse_field(dow_s, 0, 6, is_dow=True)

    if dt.minute not in mins or dt.hour not in hours or dt.month not in mons:
        return False
    return (dt.day in doms) and (dt.weekday() in dows)


def next_fire(expr: str, after_dt: datetime) -> datetime:
    cur = after_dt.replace(second=0, microsecond=0)
    if after_dt.second > 0 or after_dt.microsecond > 0:
        cur += timedelta(minutes=1)
    limit = cur + timedelta(days=366)
    while cur <= limit:
        if matches(expr, cur):
            return cur
        cur += timedelta(minutes=1)
    raise ValueError("no matching fire time found")
'''

_P3_HARNESS = '''
from datetime import datetime
from cron_eval import _parse_field, matches, next_fire

def _run_tests():
    passed = 0
    errs = []
    tests = []

    def t1_step_and_inclusive_range():
        assert _parse_field("0-10/5", 0, 59) == {0, 5, 10}
        assert _parse_field("5/15", 0, 59) == {5, 20, 35, 50}
        assert _parse_field("*/20", 0, 59) == {0, 20, 40}
        assert _parse_field("1-3", 1, 12) == {1, 2, 3}
    tests.append(("step_inclusive_range", t1_step_and_inclusive_range))

    def t2_sunday_7_and_weekday_mapping():
        sun = datetime(2026, 12, 6, 8, 30)
        mon = datetime(2026, 12, 7, 8, 30)
        assert matches("30 8 * * 0", sun) is True
        assert matches("30 8 * * 7", sun) is True
        assert matches("30 8 * * 5-7", sun) is True
        assert matches("30 8 * * 6", sun) is False
        assert matches("30 8 * * 1", mon) is True
        assert matches("30 8 * * 0", mon) is False
    tests.append(("sunday_dow_mapping", t2_sunday_7_and_weekday_mapping))

    def t3_posix_dom_or_dow():
        tue_15 = datetime(2026, 12, 15, 9, 0)
        mon_14 = datetime(2026, 12, 14, 9, 0)
        wed_16 = datetime(2026, 12, 16, 9, 0)
        assert matches("0 9 15 * 1", tue_15) is True, "restricted DOM+DOW must OR: 15th matches"
        assert matches("0 9 15 * 1", mon_14) is True, "restricted DOM+DOW must OR: Monday matches"
        assert matches("0 9 15 * 1", wed_16) is False
        assert matches("0 9 15 * *", mon_14) is False
        assert matches("0 9 * * 1", tue_15) is False
    tests.append(("posix_dom_or_dow", t3_posix_dom_or_dow))

    def t4_strict_next_fire():
        dt_exact = datetime(2026, 5, 1, 12, 0, 0)
        dt_mid = datetime(2026, 5, 1, 12, 0, 30)
        assert next_fire("*/15 * * * *", dt_exact) == datetime(2026, 5, 1, 12, 15)
        assert next_fire("*/15 * * * *", dt_mid) == datetime(2026, 5, 1, 12, 15)
    tests.append(("strict_next_fire", t4_strict_next_fire))

    def t5_leap_day_search():
        got = next_fire("0 0 29 2 *", datetime(2025, 3, 1, 0, 0))
        assert got == datetime(2028, 2, 29, 0, 0), f"expected 2028-02-29 00:00, got {got}"
    tests.append(("leap_day_search", t5_leap_day_search))

    for name, fn in tests:
        try:
            fn()
            passed += 1
        except Exception as exc:
            errs.append(f"{name}: {type(exc).__name__}: {exc}")
    print(f"BENCH_SCORE:{passed}/{len(tests)}|{'; '.join(errs)}")

_run_tests()
'''

_P3_REFERENCE_DIFF = '''--- a/cron_eval.py
+++ b/cron_eval.py
@@ -2,6 +2,7 @@
 
 
 def _parse_field(spec: str, min_val: int, max_val: int, is_dow: bool = False) -> set[int]:
+    eff_max = 7 if is_dow else max_val
     values: set[int] = set()
     for part in spec.split(","):
         part = part.strip()
@@ -21,15 +22,18 @@
             lo, hi = int(lo_s), int(hi_s)
         else:
             val = int(base)
-            if val < min_val or val > max_val:
+            if val < min_val or val > eff_max:
                 raise ValueError(f"value out of range: {val}")
-            values.add(val)
-            continue
+            if "/" in part:
+                lo, hi = val, eff_max
+            else:
+                values.add(0 if (is_dow and val == 7) else val)
+                continue
 
-        if lo < min_val or hi > max_val or lo > hi:
+        if lo < min_val or hi > eff_max or lo > hi:
             raise ValueError(f"range out of bounds: {lo}-{hi}")
-        for v in range(lo, hi, step):
-            values.add(v)
+        for v in range(lo, hi + 1, step):
+            values.add(0 if (is_dow and v == 7) else v)
     return values
 
 
@@ -47,16 +51,30 @@
 
     if dt.minute not in mins or dt.hour not in hours or dt.month not in mons:
         return False
-    return (dt.day in doms) and (dt.weekday() in dows)
+    cron_dow = (dt.weekday() + 1) % 7
+    dom_match = dt.day in doms
+    dow_match = cron_dow in dows
+    if dom_s != "*" and dow_s != "*":
+        return dom_match or dow_match
+    return dom_match and dow_match
 
 
 def next_fire(expr: str, after_dt: datetime) -> datetime:
-    cur = after_dt.replace(second=0, microsecond=0)
-    if after_dt.second > 0 or after_dt.microsecond > 0:
-        cur += timedelta(minutes=1)
-    limit = cur + timedelta(days=366)
+    fields = expr.strip().split()
+    if len(fields) != 5:
+        raise ValueError("cron expression must have 5 fields")
+    hours = _parse_field(fields[1], 0, 23)
+    mons = _parse_field(fields[3], 1, 12)
+    cur = after_dt.replace(second=0, microsecond=0) + timedelta(minutes=1)
+    limit = cur + timedelta(days=366 * 8)
     while cur <= limit:
+        if cur.month not in mons:
+            ny = cur.year + (1 if cur.month == 12 else 0)
+            nm = 1 if cur.month == 12 else cur.month + 1
+            cur = datetime(ny, nm, 1, 0, 0)
+            continue
+        if cur.hour not in hours:
+            cur = (cur + timedelta(hours=1)).replace(minute=0)
+            continue
         if matches(expr, cur):
             return cur
         cur += timedelta(minutes=1)
'''


def _grade_p3(resp: str) -> tuple[float, str]:
    patched, applied, failed, notes = apply_unified_diff(_P3_CRON_SOURCE, resp)
    if applied == 0:
        return 0.0, f"No unified diff hunks applied ({'; '.join(notes[:2])})"
    frac, detail = run_multifile_python_harness({"cron_eval.py": patched}, _P3_HARNESS)
    if failed > 0:
        detail += f" [failed_hunks={failed}]"
    return frac, detail


# ============================================================================
# LONG-CONTEXT HELPER FOR REALISTIC MULTI-MODULE REPOS (~24K, ~30K, ~36K TOKENS)
# ============================================================================

def _filler_module(idx: int, filename: str, n_funcs: int, topic: str) -> str:
    out = [f"# === FILE: {filename} ===", f'"""Module {idx:02d}: {filename} — {topic} support utilities."""\n']
    for k in range(n_funcs):
        out.append(
            f"def {topic}_helper_{idx:02d}_{k:02d}(value: int, weight: int = {(k % 7) + 1}) -> int:\n"
            f"    \"\"\"Deterministic telemetry normalization step {k} for {filename}.\"\"\"\n"
            f"    acc = (value * weight + {idx * 17 + k * 3}) % 100_003\n"
            f"    return acc ^ {(k + 5) * 11}\n"
        )
    return "\n".join(out)


# ============================================================================
# TASK LC1: ~24K-token Cloud Egress & Committed Spend Audit (16 files, 3 red herrings)
# ============================================================================

def _build_lc1_codebase() -> str:
    parts: list[str] = []
    parts.append(_filler_module(1, "telemetry_ingest.py", 30, "ingest"))

    m2 = [
        "# === FILE: region_catalog.py ===",
        '"""Canonical inter-region egress base rates (millicents per GiB; 1000 millicents = 1 USD cent)."""',
        "BASE_EGRESS_MILLICENTS = {",
        '    "us-east->eu-central": 9000,',
        '    "eu-west->ap-south": 11500,',
        '    "us-west->ap-northeast": 10500,',
        "}",
        "PEERING_FACTOR = {",
        '    "public_internet": (1, 1),',
        '    "private_backbone": (4, 5),',
        '    "direct_connect": (3, 5),',
        "}",
        "def get_peered_base_millicents(route: str, peering: str) -> int:",
        "    base = BASE_EGRESS_MILLICENTS[route]",
        "    num, den = PEERING_FACTOR[peering]",
        "    return (base * num) // den",
    ]
    for k in range(28):
        m2.append(f"def region_tag_code_{k:02d}(x: int) -> int:\n    return (x + {k * 13}) % 997\n")
    parts.append("\n".join(m2))

    m3 = [
        "# === FILE: legacy_egress_v1.py ===",
        '"""DEPRECATED v1 egress estimator (NOT wired into live invoice_builder)."""',
        "LEGACY_RATE_MILLICENTS = 12_000",
        "def compute_legacy_v1_fee(raw_gib: int) -> int:",
        "    return (raw_gib * LEGACY_RATE_MILLICENTS) // 100",
    ]
    for k in range(28):
        m3.append(f"def legacy_bucket_{k:02d}(n: int) -> int:\n    return n // {k + 2}\n")
    parts.append("\n".join(m3))

    parts.append(_filler_module(4, "dns_geo_router.py", 32, "dns"))

    m5 = [
        "# === FILE: tier_discounts.py ===",
        '"""Volume discount tiers and committed-spend credit eligibility rules."""',
        "# Thresholds are INCLUSIVE (>= threshold_gib) evaluated on replicated billable GiB.",
        "VOLUME_TIERS = [",
        "    (50_000, 1500),",
        "    (20_000, 1000),",
        "    (5_000, 500),",
        "]",
        "# Committed-spend credit applies when egress_cents >= MIN_CREDIT_ELIGIBILITY_CENTS[plan] (INCLUSIVE).",
        "MIN_CREDIT_ELIGIBILITY_CENTS = {",
        '    "enterprise": 129_600,',
        '    "growth": 60_000,',
        '    "starter": 25_000,',
        "}",
        "MAX_CREDIT_PCT = {",
        '    "enterprise": 25,',
        '    "growth": 15,',
        '    "starter": 10,',
        "}",
        "def volume_discount_bps(billable_gib: int) -> int:",
        "    for threshold, bps in VOLUME_TIERS:",
        "        if billable_gib >= threshold:",
        "            return bps",
        "    return 0",
    ]
    for k in range(28):
        m5.append(f"def tier_audit_hash_{k:02d}(v: int) -> int:\n    return (v * 31 + {k}) % 4093\n")
    parts.append("\n".join(m5))

    parts.append(_filler_module(6, "vpc_flow_sampler.py", 32, "vpc"))

    m7 = [
        "# === FILE: cdn_cache_rebate.py ===",
        '"""CDN origin-shield cache-hit rebate calculator (verified correct)."""',
        "def compute_cache_rebate_cents(cdn_cents: int, hit_pct: int) -> int:",
        "    if hit_pct < 0 or hit_pct > 100:",
        '        raise ValueError("invalid hit_pct")',
        "    return (cdn_cents * hit_pct) // 1000",
    ]
    for k in range(28):
        m7.append(f"def cdn_edge_metric_{k:02d}(v: int) -> int:\n    return max(0, v - {k * 3})\n")
    parts.append("\n".join(m7))

    m8 = [
        "# === FILE: nat_gateway_rules.py ===",
        '"""Replication multipliers and plan free-tier egress allowances (GiB)."""',
        "FREE_TIER_GIB = {",
        '    "enterprise": 2_000,',
        '    "growth": 500,',
        '    "starter": 100,',
        "}",
        "REPLICATION_FACTORS = {",
        '    "single_az": (1, 1),',
        '    "active_active": (3, 2),',
        '    "multi_region_dr": (2, 1),',
        "}",
        "def get_free_tier_gib(plan: str) -> int:",
        "    return FREE_TIER_GIB[plan]",
        "def get_replication_factor(mode: str) -> tuple[int, int]:",
        "    return REPLICATION_FACTORS[mode]",
    ]
    for k in range(28):
        m8.append(f"def nat_port_map_{k:02d}(p: int) -> int:\n    return 1024 + (p + {k}) % 60000\n")
    parts.append("\n".join(m8))

    parts.append(_filler_module(9, "bgp_route_monitor.py", 32, "bgp"))

    m10 = [
        "# === FILE: billing_spec.py ===",
        '"""Authoritative billing contract & reference dry-run quote."""',
        "from region_catalog import get_peered_base_millicents",
        "from nat_gateway_rules import get_free_tier_gib, get_replication_factor",
        "from tier_discounts import volume_discount_bps",
        "",
        "def quote_egress_reference(raw_gib: int, plan: str, mode: str, route: str, peering: str) -> tuple[int, int, int]:",
        '    """Canonical order: subtract free tier from raw_gib FIRST, THEN apply replication multiplier."""',
        "    net_raw_gib = max(0, raw_gib - get_free_tier_gib(plan))",
        "    r_num, r_den = get_replication_factor(mode)",
        "    billable_gib = (net_raw_gib * r_num) // r_den",
        "    base_mc = get_peered_base_millicents(route, peering)",
        "    disc_bps = volume_discount_bps(billable_gib)",
        "    eff_rate_mc = (base_mc * (10_000 - disc_bps)) // 10_000",
        "    egress_cents = (billable_gib * eff_rate_mc) // 1000",
        "    return billable_gib, eff_rate_mc, egress_cents",
    ]
    for k in range(28):
        m10.append(f"def quote_checksum_{k:02d}(x: int) -> int:\n    return (x ^ {k * 29}) & 0xFFFF\n")
    parts.append("\n".join(m10))

    m11 = [
        "# === FILE: egress_pipeline.py ===",
        '"""Live production egress pipeline."""',
        "from region_catalog import get_peered_base_millicents",
        "from nat_gateway_rules import get_free_tier_gib, get_replication_factor",
        "from tier_discounts import volume_discount_bps",
    ]
    for k in range(14):
        m11.append(f"def egress_pre_stage_{k:02d}(x: int) -> int:\n    return x + {k}\n")
    m11.append(
        "def compute_live_egress_cents(raw_gib: int, plan: str, mode: str, route: str, peering: str) -> tuple[int, int]:\n"
        "    r_num, r_den = get_replication_factor(mode)\n"
        "    replicated_raw = (raw_gib * r_num) // r_den\n"
        "    billable_gib = max(0, replicated_raw - get_free_tier_gib(plan))\n"
        "    base_mc = get_peered_base_millicents(route, peering)\n"
        "    disc_bps = volume_discount_bps(billable_gib)\n"
        "    eff_rate_mc = (base_mc * (10_000 - disc_bps)) // 10_000\n"
        "    return eff_rate_mc, (billable_gib * eff_rate_mc) // 1000\n"
    )
    for k in range(14, 28):
        m11.append(f"def egress_post_stage_{k:02d}(x: int) -> int:\n    return x ^ {k}\n")
    parts.append("\n".join(m11))

    m12 = [
        "# === FILE: sandbox_estimator.py ===",
        '"""Non-production estimator delegating to billing_spec (correct)."""',
        "from billing_spec import quote_egress_reference",
        "def estimate_monthly(raw_gib: int, plan: str, mode: str, route: str, peering: str) -> int:",
        "    _, _, cents = quote_egress_reference(raw_gib, plan, mode, route, peering)",
        "    return cents",
    ]
    for k in range(28):
        m12.append(f"def sandbox_sample_{k:02d}(x: int) -> int:\n    return (x + {k}) // 2\n")
    parts.append("\n".join(m12))

    m13 = [
        "# === FILE: invoice_builder.py ===",
        '"""Live invoice assembler combining egress charges and committed-spend credit."""',
        "from egress_pipeline import compute_live_egress_cents",
        "from tier_discounts import MIN_CREDIT_ELIGIBILITY_CENTS, MAX_CREDIT_PCT",
    ]
    for k in range(14):
        m13.append(f"def invoice_line_pad_{k:02d}(x: int) -> int:\n    return x * 2 + {k}\n")
    m13.append(
        "def apply_committed_spend_credit(egress_cents: int, plan: str, credit_pool_cents: int) -> int:\n"
        "    if egress_cents > MIN_CREDIT_ELIGIBILITY_CENTS[plan]:\n"
        "        cap = (egress_cents * MAX_CREDIT_PCT[plan]) // 100\n"
        "        return min(credit_pool_cents, cap)\n"
        "    return 0\n\n"
        "def build_live_invoice(raw_gib: int, plan: str, mode: str, route: str, peering: str, credit_pool_cents: int) -> dict:\n"
        "    eff_rate_mc, egress_cents = compute_live_egress_cents(raw_gib, plan, mode, route, peering)\n"
        "    credit = apply_committed_spend_credit(egress_cents, plan, credit_pool_cents)\n"
        "    return {'rate': eff_rate_mc, 'egress': egress_cents, 'credit': credit, 'final': egress_cents - credit}\n"
    )
    for k in range(14, 28):
        m13.append(f"def invoice_footer_sig_{k:02d}(x: int) -> int:\n    return x % {k + 7}\n")
    parts.append("\n".join(m13))

    parts.append(_filler_module(14, "ledger_exporter.py", 32, "export"))
    parts.append(_filler_module(15, "tax_jurisdiction_map.py", 32, "tax"))
    parts.append(_filler_module(16, "webhook_dispatcher.py", 32, "webhook"))
    return "\n\n".join(parts)


_LC1_EXPECTED = {
    "bug1_file": "egress_pipeline.py",
    "bug1_function": "compute_live_egress_cents",
    "bug2_file": "invoice_builder.py",
    "bug2_function": "apply_committed_spend_credit",
    "effective_rate_millicents_per_gib": 6480,
    "corrected_egress_cents": 129_600,
    "corrected_credit_cents": 32_400,
    "corrected_final_invoice_cents": 97_200,
}


def _grade_lc1(resp: str) -> tuple[float, str]:
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    hits = 0
    if "egress_pipeline.py" in str(obj.get("bug1_file", "")) and str(obj.get("bug1_function", "")).strip() == "compute_live_egress_cents":
        hits += 1
    if "invoice_builder.py" in str(obj.get("bug2_file", "")) and str(obj.get("bug2_function", "")).strip() == "apply_committed_spend_credit":
        hits += 1
    for k in (
        "effective_rate_millicents_per_gib",
        "corrected_egress_cents",
        "corrected_credit_cents",
        "corrected_final_invoice_cents",
    ):
        try:
            if int(obj.get(k, -999)) == _LC1_EXPECTED[k]:
                hits += 1
        except Exception:
            pass
    return hits / 6.0, f"{hits}/6 cloud-egress 24K facts exact (rate=6480, egress=129600, credit=32400, final=97200)"


# ============================================================================
# TASK LC2: ~30K-token Supply-Chain BOM & Quarterly Customs Tariff Audit
# ============================================================================

def _build_lc2_codebase() -> str:
    parts: list[str] = []
    parts.append(_filler_module(1, "erp_sync_adapter.py", 34, "erp"))
    parts.append(_filler_module(2, "barcode_formatter.py", 34, "barcode"))

    m3 = [
        "# === FILE: part_registry.py ===",
        '"""Hardware parts & recursive Bill-of-Materials definitions."""',
        "PARTS = {",
        '    "PART_BEARING_B7": {"kind": "leaf", "unit_cost_cents": 600, "default_origin": "DE"},',
        '    "PART_SHAFT_T1":   {"kind": "leaf", "unit_cost_cents": 1100, "default_origin": "JP"},',
        '    "PART_SENSOR_S2":  {"kind": "leaf", "unit_cost_cents": 4000, "default_origin": "US"},',
        '    "SUB_GEARBOX_G4":  {"kind": "assembly", "yield_permille": 800, "assembly_fee_cents": 500,',
        '                        "children": [("PART_BEARING_B7", 4), ("PART_SHAFT_T1", 2)]},',
        '    "SKU_ACTUATOR_X9": {"kind": "assembly", "yield_permille": 1000, "assembly_fee_cents": 1500,',
        '                        "children": [("SUB_GEARBOX_G4", 2), ("PART_SENSOR_S2", 1)]},',
        "}",
    ]
    for k in range(30):
        m3.append(f"def part_sku_checksum_{k:02d}(x: int) -> int:\n    return (x * 19 + {k}) % 8191\n")
    parts.append("\n".join(m3))

    m4 = [
        "# === FILE: deprecated_tariffs_2024.py ===",
        '"""ARCHIVED 2024 customs tariff schedule (NOT imported by live procurement)."""',
        'TARIFF_BPS_2024 = {"US": 0, "DE": 200, "JP": 200, "MX": 100, "VN": 800}',
        "def legacy_tariff_calc(cents: int, country: str) -> int:",
        "    return (cents * TARIFF_BPS_2024.get(country, 500)) // 1000",
    ]
    for k in range(30):
        m4.append(f"def archive_tariff_row_{k:02d}(v: int) -> int:\n    return v + {k * 5}\n")
    parts.append("\n".join(m4))

    parts.append(_filler_module(5, "factory_shift_calendar.py", 34, "shift"))

    m6 = [
        "# === FILE: bom_invariants.py ===",
        '"""Authoritative BOM yield-loss & assembly explosion invariants."""',
        "def required_gross_units(good_qty: int, yield_permille: int) -> int:",
        '    """Yield scrap applies recursively at EVERY assembly depth (depth 0, 1, 2, ...)."""',
        "    if yield_permille >= 1000:",
        "        return good_qty",
        "    return (good_qty * 1000 + yield_permille - 1) // yield_permille",
    ]
    for k in range(30):
        m6.append(f"def bom_tolerance_check_{k:02d}(x: int) -> int:\n    return abs(x - {k * 7})\n")
    parts.append("\n".join(m6))

    m7 = [
        "# === FILE: warehouse_safety_stock.py ===",
        '"""Safety stock calculator (verified accurate)."""',
        "def safety_stock_units(avg_daily: int, lead_days: int, buffer_pct: int) -> int:",
        "    return (avg_daily * lead_days * (100 + buffer_pct) + 99) // 100",
    ]
    for k in range(30):
        m7.append(f"def bin_locator_{k:02d}(slot: int) -> int:\n    return (slot + {k}) % 512\n")
    parts.append("\n".join(m7))

    parts.append(_filler_module(8, "freight_container_packer.py", 34, "freight"))

    m9 = [
        "# === FILE: supplier_overrides.py ===",
        '"""Quarterly supplier sourcing origin overrides (MUST be consulted for customs tariffs)."""',
        "from part_registry import PARTS",
        "QUARTER_ORIGIN_OVERRIDES = {",
        '    ("PART_BEARING_B7", "2026Q3"): "MX",',
        '    ("PART_BEARING_B7", "2026Q4"): "VN",',
        '    ("PART_SENSOR_S2", "2026Q4"): "US",',
        "}",
        "def get_effective_origin(part_id: str, quarter: str) -> str:",
        "    if (part_id, quarter) in QUARTER_ORIGIN_OVERRIDES:",
        "        return QUARTER_ORIGIN_OVERRIDES[(part_id, quarter)]",
        '    return PARTS[part_id]["default_origin"]',
    ]
    for k in range(30):
        m9.append(f"def supplier_scorecard_{k:02d}(x: int) -> int:\n    return (x + {k * 11}) % 100\n")
    parts.append("\n".join(m9))

    parts.append(_filler_module(10, "quality_lot_tracker.py", 34, "lot"))

    m11 = [
        "# === FILE: mock_vendor_quotes.py ===",
        '"""Test fixture vendor quotes (not used in production)."""',
        'MOCK_QUOTES = {"PART_BEARING_B7": 550, "PART_SHAFT_T1": 1000}',
    ]
    for k in range(30):
        m11.append(f"def mock_quote_seq_{k:02d}(x: int) -> int:\n    return x * 3 + {k}\n")
    parts.append("\n".join(m11))

    m12 = [
        "# === FILE: subassembly_bom.py ===",
        '"""Live recursive BOM cost & leaf-cost breakdown engine."""',
        "from part_registry import PARTS",
        "from bom_invariants import required_gross_units",
    ]
    for k in range(15):
        m12.append(f"def bom_pre_index_{k:02d}(x: int) -> int:\n    return x + {k * 2}\n")
    m12.append(
        "def explode_bom_cost_cents(part_id: str, qty: int, depth: int = 0) -> tuple[int, dict[str, int]]:\n"
        "    node = PARTS[part_id]\n"
        '    if node["kind"] == "leaf":\n'
        '        ext = qty * node["unit_cost_cents"]\n'
        "        return ext, {part_id: ext}\n"
        '    gross = required_gross_units(qty, node["yield_permille"]) if depth == 0 else qty\n'
        '    total = gross * node["assembly_fee_cents"]\n'
        "    leaf_costs: dict[str, int] = {}\n"
        '    for child_id, per_parent in node["children"]:\n'
        "        c_total, c_leaves = explode_bom_cost_cents(child_id, gross * per_parent, depth + 1)\n"
        "        total += c_total\n"
        "        for lid, lcost in c_leaves.items():\n"
        "            leaf_costs[lid] = leaf_costs.get(lid, 0) + lcost\n"
        "    return total, leaf_costs\n"
    )
    for k in range(15, 30):
        m12.append(f"def bom_post_audit_{k:02d}(x: int) -> int:\n    return x ^ {k * 5}\n")
    parts.append("\n".join(m12))

    parts.append(_filler_module(13, "pallet_weight_estimator.py", 34, "pallet"))

    m14 = [
        "# === FILE: customs_schedule.py ===",
        '"""Live 2026 customs tariff calculator (basis points; 10_000 bps = 100%)."""',
        "from part_registry import PARTS",
        "from supplier_overrides import get_effective_origin",
        'TARIFF_BPS = {"US": 0, "DE": 450, "JP": 300, "MX": 250, "VN": 1200}',
    ]
    for k in range(15):
        m14.append(f"def hs_code_classify_{k:02d}(x: int) -> int:\n    return (x + {k}) % 9999\n")
    m14.append(
        "def compute_batch_tariff_cents(leaf_costs: dict[str, int], quarter: str) -> int:\n"
        "    total_tariff = 0\n"
        "    for part_id, ext_cents in leaf_costs.items():\n"
        '        origin = PARTS[part_id]["default_origin"]\n'
        "        bps = TARIFF_BPS[origin]\n"
        "        total_tariff += (ext_cents * bps) // 10_000\n"
        "    return total_tariff\n"
    )
    for k in range(15, 30):
        m14.append(f"def customs_seal_id_{k:02d}(x: int) -> int:\n    return x + {k * 17}\n")
    parts.append("\n".join(m14))

    m15 = [
        "# === FILE: expedite_simulator.py ===",
        '"""Air-freight expedite cost simulator (verified correct)."""',
        "def air_expedite_surcharge_cents(weight_kg: int, rate_cents: int) -> int:",
        "    return max(5000, weight_kg * rate_cents)",
    ]
    for k in range(30):
        m15.append(f"def expedite_lane_{k:02d}(x: int) -> int:\n    return x % {k + 11}\n")
    parts.append("\n".join(m15))

    m16 = [
        "# === FILE: procurement_planner.py ===",
        '"""Live landed-cost procurement planner."""',
        "from subassembly_bom import explode_bom_cost_cents",
        "from customs_schedule import compute_batch_tariff_cents",
        "def plan_landed_order(sku: str, order_qty: int, quarter: str) -> dict:",
        "    bom_cents, leaf_costs = explode_bom_cost_cents(sku, order_qty)",
        "    tariff_cents = compute_batch_tariff_cents(leaf_costs, quarter)",
        '    return {"bom": bom_cents, "tariff": tariff_cents, "landed": bom_cents + tariff_cents}',
    ]
    for k in range(28):
        m16.append(f"def po_batch_ref_{k:02d}(x: int) -> int:\n    return (x + {k}) * 7\n")
    parts.append("\n".join(m16))

    parts.append(_filler_module(17, "vendor_invoice_matcher.py", 36, "vinv"))
    parts.append(_filler_module(18, "inventory_cycle_count.py", 36, "cycle"))
    return "\n\n".join(parts)


_LC2_EXPECTED = {
    "bug1_file": "subassembly_bom.py",
    "bug1_function": "explode_bom_cost_cents",
    "bug2_file": "customs_schedule.py",
    "bug2_function": "compute_batch_tariff_cents",
    "override_origin_country": "VN",
    "corrected_batch_bom_cost_cents": 73_000,
    "corrected_tariff_cents": 3_540,
    "corrected_total_landed_cents": 76_540,
}


def _grade_lc2(resp: str) -> tuple[float, str]:
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    hits = 0
    if "subassembly_bom.py" in str(obj.get("bug1_file", "")) and str(obj.get("bug1_function", "")).strip() == "explode_bom_cost_cents":
        hits += 1
    if "customs_schedule.py" in str(obj.get("bug2_file", "")) and str(obj.get("bug2_function", "")).strip() == "compute_batch_tariff_cents":
        hits += 1
    if str(obj.get("override_origin_country", "")).strip().upper() == "VN":
        hits += 1
    for k in (
        "corrected_batch_bom_cost_cents",
        "corrected_tariff_cents",
        "corrected_total_landed_cents",
    ):
        try:
            if int(obj.get(k, -999)) == _LC2_EXPECTED[k]:
                hits += 1
        except Exception:
            pass
    return hits / 6.0, f"{hits}/6 supply-chain 30K facts exact (origin=VN, bom=73000, tariff=3540, landed=76540)"


# ============================================================================
# TASK LC3: ~36K-token Mixed Logs + Rollout YAML + Gateway Services 5-Hop Audit
# ============================================================================

def _build_log_shard(shard: str, n_lines: int, special_line: tuple[int, str] | None = None) -> str:
    out = [f"# === FILE: logs/gateway_shard_{shard}.log ==="]
    for i in range(n_lines):
        if special_line is not None and i == special_line[0]:
            out.append(special_line[1])
            continue
        ts_sec = i % 60
        ts_min = (i // 60) % 60
        out.append(
            f"2026-12-07T11:{ts_min:02d}:{ts_sec:02d}.{i%999:03d}Z level=INFO svc=checkout-gateway "
            f"shard={shard} corr=req-{shard}{i:04x} status=200 latency_ms={18 + (i % 45)} "
            f'deployment=rev-2026-12-07b msg="ok_dispatched"'
        )
    return "\n".join(out)


def _build_lc3_bundle() -> str:
    parts: list[str] = []

    decoy_a = (
        '2026-12-07T11:02:14.112Z level=WARN svc=checkout-gateway shard=a corr=req-1a2b3c '
        'status=200 latency_ms=94 deployment=rev-2026-12-07b err=REDIS_RECONNECT_OK '
        'msg="transient cache blip recovered automatically on retry"'
    )
    parts.append(_build_log_shard("a", 105, (48, decoy_a)))

    parts.append("\n".join([
        "# === FILE: docs/gateway_sla_spec.md ===",
        "# Checkout Gateway Retry & Deadline Budget Specification",
        "1. Retry Backoff Policy:",
        "   - Across `max_retries` retries (`attempt = 0 .. max_retries - 1`), each retry delay is",
        "     `min(MAX_SINGLE_BACKOFF_MS, backoff_base_ms * (2 ** attempt))`.",
        "   - `total_backoff_ms` is the sum of those capped per-attempt delays.",
        "2. Downstream Deadline Budget:",
        "   - Before forwarding `x-deadline-ms` to downstream RPCs, the gateway MUST subtract BOTH",
        "     `ingress_overhead_ms` (from the active profile) AND `total_backoff_ms` from `client_deadline_ms`:",
        "     `available = client_deadline_ms - ingress_overhead_ms - total_backoff_ms`.",
        "   - The forwarded `downstream_deadline_ms` is clamped:",
        "     `max(MIN_DOWNSTREAM_FLOOR_MS, min(per_attempt_rpc_cap_ms, available))`.",
    ]))

    parts.append(_filler_module(3, "gateway/metrics_collector.py", 24, "metrics"))

    parts.append("\n".join([
        "# === FILE: config/rollout_manifest.yaml ===",
        "service: checkout-gateway",
        "revisions:",
        "  - revision: rev-2026-12-05a",
        "    status: SUPERSEDED",
        "    profile: eu_west_relaxed",
        "    rollout_pct: 0",
        "  - revision: rev-2026-12-06c",
        "    status: ROLLED_BACK",
        "    profile: us_east_burst",
        "    rollout_pct: 0",
        "  - revision: rev-2026-12-07b",
        "    status: ACTIVE",
        "    profile: eu_west_strict",
        "    rollout_pct: 100",
    ]))

    parts.append("\n".join([
        "# === FILE: profiles/defaults.py ===",
        '"""Global gateway backoff and deadline safety constants."""',
        "MAX_SINGLE_BACKOFF_MS = 250",
        "MIN_DOWNSTREAM_FLOOR_MS = 100",
    ] + [f"def default_guard_{k:02d}(x: int) -> int:\n    return x + {k}\n" for k in range(20)]))

    parts.append("\n".join([
        "# === FILE: profiles/eu_west_relaxed.py ===",
        '"""Superseded profile (NOT active in rev-2026-12-07b)."""',
        "PROFILE = {",
        '    "name": "eu_west_relaxed",',
        '    "max_retries": 2,',
        '    "backoff_base_ms": 80,',
        '    "ingress_overhead_ms": 50,',
        '    "per_attempt_rpc_cap_ms": 600,',
        "}",
    ] + [f"def relaxed_tune_{k:02d}(x: int) -> int:\n    return x * 2 + {k}\n" for k in range(20)]))

    parts.append("\n".join([
        "# === FILE: profiles/us_east_burst.py ===",
        '"""Rolled-back burst profile."""',
        "PROFILE = {",
        '    "name": "us_east_burst",',
        '    "max_retries": 4,',
        '    "backoff_base_ms": 150,',
        '    "ingress_overhead_ms": 90,',
        '    "per_attempt_rpc_cap_ms": 500,',
        "}",
    ] + [f"def burst_tune_{k:02d}(x: int) -> int:\n    return x + {k * 3}\n" for k in range(20)]))

    decoy_b = (
        '2026-12-07T11:05:41.308Z level=WARN svc=checkout-gateway shard=b corr=req-7d8e9f '
        'status=200 latency_ms=140 deployment=rev-2026-12-07b err=PLANNED_DRAIN_503_RETRIED '
        'msg="node draining during scheduled deploy; rerouted cleanly"'
    )
    parts.append(_build_log_shard("b", 105, (56, decoy_b)))

    parts.append("\n".join([
        "# === FILE: profiles/eu_west_strict.py ===",
        '"""Active strict SLA profile for checkout-gateway."""',
        "PROFILE = {",
        '    "name": "eu_west_strict",',
        '    "max_retries": 3,',
        '    "backoff_base_ms": 100,',
        '    "ingress_overhead_ms": 120,',
        '    "per_attempt_rpc_cap_ms": 400,',
        "}",
    ] + [f"def strict_guard_{k:02d}(x: int) -> int:\n    return (x + {k}) % 1009\n" for k in range(20)]))

    parts.append(_filler_module(10, "gateway/auth_jwt_verifier.py", 24, "jwt"))
    parts.append(_filler_module(11, "gateway/tls_session_pool.py", 24, "tls"))

    parts.append("\n".join([
        "# === FILE: gateway/legacy_circuit_breaker.py ===",
        '"""Auxiliary circuit breaker helper (accurate, not involved in deadline math)."""',
        "def should_trip(failures: int, threshold: int) -> bool:",
        "    return failures >= threshold",
    ] + [f"def cb_window_{k:02d}(x: int) -> int:\n    return max(0, x - {k})\n" for k in range(20)]))

    m13 = [
        "# === FILE: gateway/retry_policy.py ===",
        '"""Live gateway retry backoff calculator."""',
        "from profiles.defaults import MAX_SINGLE_BACKOFF_MS",
    ] + [f"def retry_jitter_seed_{k:02d}(x: int) -> int:\n    return x ^ {k * 7}\n" for k in range(12)]
    m13.append(
        "def compute_total_backoff_ms(profile: dict) -> int:\n"
        '    base = profile["backoff_base_ms"]\n'
        '    retries = profile["max_retries"]\n'
        "    return sum(base * (2 ** attempt) for attempt in range(retries))\n"
    )
    m13 += [f"def retry_bucket_stat_{k:02d}(x: int) -> int:\n    return (x + {k}) // 3\n" for k in range(12, 22)]
    parts.append("\n".join(m13))

    parts.append(_filler_module(14, "gateway/header_sanitizer.py", 24, "hdr"))

    m15 = [
        "# === FILE: gateway/deadline_budget.py ===",
        '"""Live downstream RPC deadline propagator."""',
        "from profiles.defaults import MIN_DOWNSTREAM_FLOOR_MS",
        "from gateway.retry_policy import compute_total_backoff_ms",
    ] + [f"def budget_trace_span_{k:02d}(x: int) -> int:\n    return x + {k * 13}\n" for k in range(12)]
    m15.append(
        "def compute_downstream_deadline_ms(client_deadline_ms: int, profile: dict) -> int:\n"
        "    total_backoff = compute_total_backoff_ms(profile)\n"
        "    available = client_deadline_ms - total_backoff\n"
        '    capped = min(profile["per_attempt_rpc_cap_ms"], available)\n'
        "    return max(MIN_DOWNSTREAM_FLOOR_MS, capped)\n"
    )
    m15 += [f"def budget_emit_tag_{k:02d}(x: int) -> int:\n    return x % {k + 5}\n" for k in range(12, 22)]
    parts.append("\n".join(m15))

    real_incident = (
        '2026-12-07T11:08:29.744Z level=ERROR svc=checkout-gateway shard=c corr=req-9f41c8 '
        'status=504 latency_ms=902 deployment=rev-2026-12-07b client_deadline_ms=900 '
        'err=UPSTREAM_DEADLINE_EXCEEDED msg="fatal checkout timeout after 3 retries"'
    )
    parts.append(_build_log_shard("c", 115, (73, real_incident)))

    parts.append(_filler_module(17, "gateway/rate_card_cache.py", 24, "rcard"))
    parts.append(_filler_module(18, "gateway/audit_ringbuffer.py", 24, "ring"))
    parts.append(_filler_module(19, "gateway/grpc_codec_bridge.py", 24, "grpc"))
    parts.append(_filler_module(20, "gateway/shutdown_coordinator.py", 24, "shut"))
    return "\n\n".join(parts)


_LC3_EXPECTED = {
    "failing_correlation_id": "req-9f41c8",
    "active_rollout_revision": "rev-2026-12-07b",
    "active_profile": "eu_west_strict",
    "bug1_file": "gateway/retry_policy.py",
    "bug1_function": "compute_total_backoff_ms",
    "bug2_file": "gateway/deadline_budget.py",
    "bug2_function": "compute_downstream_deadline_ms",
    "corrected_total_backoff_ms": 550,
    "corrected_downstream_deadline_ms": 230,
}


def _grade_lc3(resp: str) -> tuple[float, str]:
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    hits = 0
    if str(obj.get("failing_correlation_id", "")).strip() == "req-9f41c8":
        hits += 1
    if str(obj.get("active_rollout_revision", "")).strip() == "rev-2026-12-07b":
        hits += 1
    if str(obj.get("active_profile", "")).strip() == "eu_west_strict":
        hits += 1
    if "retry_policy.py" in str(obj.get("bug1_file", "")) and str(obj.get("bug1_function", "")).strip() == "compute_total_backoff_ms":
        hits += 1
    if "deadline_budget.py" in str(obj.get("bug2_file", "")) and str(obj.get("bug2_function", "")).strip() == "compute_downstream_deadline_ms":
        hits += 1
    for k in ("corrected_total_backoff_ms", "corrected_downstream_deadline_ms"):
        try:
            if int(obj.get(k, -999)) == _LC3_EXPECTED[k]:
                hits += 1
        except Exception:
            pass
    return hits / 7.0, f"{hits}/7 incident-36K facts exact (corr=req-9f41c8, backoff=550, deadline=230)"




# ============================================================================
# TASK LC4: ~72K-token Ultra-Long Megarepo Margin & Haircut Audit (Exceeds 65K/49K Solo Windows!)
# ============================================================================

def _build_lc4_megarepo() -> str:
    parts: list[str] = []
    for idx in range(1, 4):
        parts.append(_filler_module(idx, f"clearing_feed_{idx:02d}.py", 38, f"feed{idx}"))

    m4 = [
        "# === FILE: collateral_schedule.py ===",
        '"""Canonical collateral haircut schedule and FX conversion table (basis points; 10_000 = 100%)."""',
        "HAIRCUT_BPS = {",
        '    "UST_10Y": 200,',
        '    "IG_CORP": 800,',
        '    "EQUITY_BLUECHIP": 1500,',
        "}",
        "FX_TO_USD_BPS = {",
        '    "USD": 10_000,',
        '    "EUR": 10_800,',
        '    "CHF": 11_200,',
        "}",
        "CONCENTRATION_THRESHOLD_CENTS = 5_400_000",
        "CONCENTRATION_SURCHARGE_BPS = 250",
        "def to_usd_cents(face_cents: int, ccy: str) -> int:",
        "    return (face_cents * FX_TO_USD_BPS[ccy]) // 10_000",
    ]
    for k in range(30):
        m4.append(f"def cusip_hash_{k:02d}(x: int) -> int:\n    return (x * 13 + {k}) % 65521\n")
    parts.append("\n".join(m4))

    for idx in range(5, 9):
        parts.append(_filler_module(idx, f"custody_recon_{idx:02d}.py", 38, f"cust{idx}"))

    m9 = [
        "# === FILE: legacy_haircuts_2023.py ===",
        '"""DEPRECATED 2023 haircut table (NOT imported by live haircut_engine)."""',
        'OLD_HAIRCUTS = {"UST_10Y": 100, "IG_CORP": 500, "EQUITY_BLUECHIP": 1200}',
        "def legacy_collateral_value(face_cents: int, asset: str) -> int:",
        "    return (face_cents * (10_000 - OLD_HAIRCUTS[asset])) // 10_000",
    ]
    for k in range(34):
        m9.append(f"def legacy_hc_row_{k:02d}(x: int) -> int:\n    return x + {k * 7}\n")
    parts.append("\n".join(m9))

    for idx in range(10, 15):
        parts.append(_filler_module(idx, f"position_ledger_{idx:02d}.py", 38, f"pos{idx}"))

    m15 = [
        "# === FILE: margin_spec.py ===",
        '"""Authoritative margin & collateral haircut specification."""',
        "# 1. Concentration surcharge: applies whenever usd_val >= CONCENTRATION_THRESHOLD_CENTS (INCLUSIVE).",
        "#    effective_haircut_bps = HAIRCUT_BPS[asset] + (CONCENTRATION_SURCHARGE_BPS if usd_val >= CONCENTRATION_THRESHOLD_CENTS else 0)",
        "#    eligible_collateral_cents = (usd_val * (10_000 - effective_haircut_bps)) // 10_000",
        "# 2. Required initial margin: MUST look up active stress regime for valuation_date via regime_calendar.get_active_regime(valuation_date).",
        "#    base_im = (notional_usd_cents * base_im_bps) // 10_000",
        "#    required_margin_cents = (base_im * STRESS_MULTIPLIER_BPS[regime]) // 10_000",
        "# 3. Net margin shortfall = max(0, required_margin_cents - eligible_collateral_cents).",
        "STRESS_MULTIPLIER_BPS = {",
        '    "calm": 10_000,',
        '    "elevated": 11_500,',
        '    "crisis": 13_000,',
        "}",
    ]
    for k in range(30):
        m15.append(f"def spec_invariant_tag_{k:02d}(x: int) -> int:\n    return (x ^ {k * 19}) & 0xFFFF\n")
    parts.append("\n".join(m15))

    for idx in range(16, 21):
        parts.append(_filler_module(idx, f"risk_telemetry_{idx:02d}.py", 38, f"risk{idx}"))

    m21 = [
        "# === FILE: regime_calendar.py ===",
        '"""Authoritative daily stress-regime calendar."""',
        "REGIME_BY_DATE = {",
        '    "2026-12-01": "calm",',
        '    "2026-12-04": "crisis",',
        '    "2026-12-07": "elevated",',
        "}",
        "def get_active_regime(valuation_date: str) -> str:",
        '    return REGIME_BY_DATE.get(valuation_date, "calm")',
    ]
    for k in range(30):
        m21.append(f"def calendar_bizday_{k:02d}(d: int) -> int:\n    return (d + {k}) % 365\n")
    parts.append("\n".join(m21))

    m22 = [
        "# === FILE: intraday_var_estimator.py ===",
        '"""Verified accurate intraday VaR estimator (not involved in margin call)."""',
        "def estimate_var_cents(notional_cents: int, vol_bps: int) -> int:",
        "    return (notional_cents * vol_bps) // 10_000",
    ]
    for k in range(34):
        m22.append(f"def var_bucket_{k:02d}(v: int) -> int:\n    return max(0, v - {k * 5})\n")
    parts.append("\n".join(m22))

    for idx in range(23, 26):
        parts.append(_filler_module(idx, f"settlement_wire_{idx:02d}.py", 38, f"wire{idx}"))

    m26 = [
        "# === FILE: haircut_engine.py ===",
        '"""Live eligible collateral haircut engine."""',
        "from collateral_schedule import (",
        "    HAIRCUT_BPS,",
        "    CONCENTRATION_THRESHOLD_CENTS,",
        "    CONCENTRATION_SURCHARGE_BPS,",
        "    to_usd_cents,",
        ")",
    ]
    for k in range(15):
        m26.append(f"def hc_pre_stage_{k:02d}(x: int) -> int:\n    return x + {k}\n")
    m26.append(
        "def compute_eligible_collateral_cents(face_cents: int, ccy: str, asset: str) -> tuple[int, int]:\n"
        "    usd_val = to_usd_cents(face_cents, ccy)\n"
        "    eff_bps = HAIRCUT_BPS[asset]\n"
        "    if usd_val > CONCENTRATION_THRESHOLD_CENTS:\n"
        "        eff_bps += CONCENTRATION_SURCHARGE_BPS\n"
        "    eligible = (usd_val * (10_000 - eff_bps)) // 10_000\n"
        "    return eff_bps, eligible\n"
    )
    for k in range(15, 30):
        m26.append(f"def hc_post_stage_{k:02d}(x: int) -> int:\n    return x ^ {k}\n")
    parts.append("\n".join(m26))

    parts.append(_filler_module(27, "fee_rebate_desk.py", 36, "rebate"))
    parts.append(_filler_module(28, "counterparty_kyc.py", 36, "kyc"))

    m29 = [
        "# === FILE: margin_calculator.py ===",
        '"""Live initial margin calculator."""',
        "from margin_spec import STRESS_MULTIPLIER_BPS",
        "from regime_calendar import get_active_regime",
    ]
    for k in range(15):
        m29.append(f"def im_pre_step_{k:02d}(x: int) -> int:\n    return x * 2 + {k}\n")
    m29.append(
        "def compute_required_margin_cents(notional_usd_cents: int, base_im_bps: int, valuation_date: str) -> int:\n"
        "    base_im = (notional_usd_cents * base_im_bps) // 10_000\n"
        '    stress_bps = STRESS_MULTIPLIER_BPS["calm"]\n'
        "    return (base_im * stress_bps) // 10_000\n"
    )
    for k in range(15, 30):
        m29.append(f"def im_post_step_{k:02d}(x: int) -> int:\n    return x % {k + 7}\n")
    parts.append("\n".join(m29))

    m30 = [
        "# === FILE: margin_call_engine.py ===",
        '"""Live margin call shortfall coordinator."""',
        "from haircut_engine import compute_eligible_collateral_cents",
        "from margin_calculator import compute_required_margin_cents",
        "def evaluate_margin_call(face_cents: int, ccy: str, asset: str, notional_usd_cents: int, base_im_bps: int, valuation_date: str) -> dict:",
        "    eff_bps, eligible = compute_eligible_collateral_cents(face_cents, ccy, asset)",
        "    req_im = compute_required_margin_cents(notional_usd_cents, base_im_bps, valuation_date)",
        "    shortfall = max(0, req_im - eligible)",
        '    return {"eff_bps": eff_bps, "eligible": eligible, "req_im": req_im, "shortfall": shortfall}',
    ]
    for k in range(28):
        m30.append(f"def call_dispatch_tag_{k:02d}(x: int) -> int:\n    return (x + {k}) * 3\n")
    parts.append("\n".join(m30))

    parts.append(_filler_module(31, "regulatory_report_xml.py", 42, "regxml"))
    parts.append(_filler_module(32, "archive_audit_trail.py", 42, "arch"))
    return "\n\n".join(parts)


_LC4_EXPECTED = {
    "active_regime": "elevated",
    "bug1_file": "haircut_engine.py",
    "bug1_function": "compute_eligible_collateral_cents",
    "bug2_file": "margin_calculator.py",
    "bug2_function": "compute_required_margin_cents",
    "effective_haircut_bps": 1050,
    "corrected_collateral_cents": 4_833_000,
    "corrected_required_margin_cents": 5_520_000,
    "corrected_shortfall_cents": 687_000,
}


def _grade_lc4(resp: str) -> tuple[float, str]:
    obj = v2.extract_json_object(resp)
    if not isinstance(obj, dict):
        return 0.0, "No valid JSON object found"
    hits = 0
    if str(obj.get("active_regime", "")).strip().lower() == "elevated":
        hits += 1
    if "haircut_engine.py" in str(obj.get("bug1_file", "")) and str(obj.get("bug1_function", "")).strip() == "compute_eligible_collateral_cents":
        hits += 1
    if "margin_calculator.py" in str(obj.get("bug2_file", "")) and str(obj.get("bug2_function", "")).strip() == "compute_required_margin_cents":
        hits += 1
    for k in (
        "effective_haircut_bps",
        "corrected_collateral_cents",
        "corrected_required_margin_cents",
        "corrected_shortfall_cents",
    ):
        try:
            if int(obj.get(k, -999)) == _LC4_EXPECTED[k]:
                hits += 1
        except Exception:
            pass
    return hits / 7.0, f"{hits}/7 megarepo-72K facts exact (regime=elevated, hc=1050, collat=4833000, im=5520000, shortfall=687000)"


def build_ultra_longctx_tasks() -> list[BenchTask]:
    strict_json_sys = "Output ONLY raw valid JSON with NO markdown code fences and NO extra keys."
    return [
        BenchTask(
            task_id="LC4_72k_megarepo_overflow_audit",
            category="longctx",
            title="72K-Token 32-Module Derivatives Margin & Haircut Audit (Exceeds 65K/49K Solo Windows)",
            weight=1.0,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Audit the 32-file Python derivatives risk & collateral repository below (~72K tokens). "
                "There are NO bug comments and multiple red-herring modules.\n"
                "There are TWO LIVE BUGS in TWO DIFFERENT LIVE FILES:\n"
                "- Bug 1: the live collateral haircut engine violates the inclusive concentration surcharge threshold in `margin_spec.py`.\n"
                "- Bug 2: the live initial margin calculator ignores the active stress regime for `valuation_date` from `regime_calendar.py`.\n\n"
                "Find BOTH live bugs and compute exact corrected values for:\n"
                "`face_cents=5_000_000`, `ccy='EUR'`, `asset='IG_CORP'`, `notional_usd_cents=40_000_000`, `base_im_bps=1200`, `valuation_date='2026-12-07'`,\n"
                "where `corrected_shortfall_cents = max(0, corrected_required_margin_cents - corrected_collateral_cents)`.\n"
                "Return ONLY JSON:\n"
                '{"active_regime": "...", "bug1_file": "...", "bug1_function": "...", "bug2_file": "...", "bug2_function": "...", '
                '"effective_haircut_bps": int, "corrected_collateral_cents": int, "corrected_required_margin_cents": int, "corrected_shortfall_cents": int}\n\n'
                + _build_lc4_megarepo()
            ),
            grader=_grade_lc4,
        )
    ]


# ============================================================================
# Task Registry
# ============================================================================

def build_heldout_tasks() -> list[BenchTask]:
    strict_json_sys = "Output ONLY raw valid JSON with NO markdown code fences and NO extra keys."
    sr_sys = (
        "You are a surgical code editor. Output ONLY exact patch blocks using:\n"
        "<<<<<<< SEARCH\n<exact verbatim lines from file>\n=======\n<fixed replacement lines>\n>>>>>>> REPLACE\n"
        "No prose and no markdown fences outside patch blocks."
    )
    diff_sys = (
        "You are a surgical code editor. Output ONLY a valid standard unified diff "
        "(--- a/cron_eval.py, +++ b/cron_eval.py, @@ ... @@ hunks) with exact verbatim context lines. "
        "No prose outside the unified diff."
    )

    return [
        BenchTask(
            task_id="P1_lease_fencing_4bugs_sr",
            category="patch",
            title="Single-File SEARCH/REPLACE: 4-Bug Distributed Lease & Fencing Manager",
            weight=1.0,
            system_prompt=sr_sys,
            user_prompt=(
                "Audit `LeaseManager` below (NO bug comments) and fix ALL 4 concurrency/state-machine bugs "
                "using ONLY exact SEARCH/REPLACE blocks:\n"
                "1. Expiration boundary (`_purge_if_expired`): a lease granted at `t` with `ttl` is valid only for `[t, t + ttl)`. "
                "When `now >= lease.expires_at` (inclusive!), the lease is expired and MUST be purged.\n"
                "2. Renewal (`renew`): must purge any expired lease first, verify BOTH `lease.owner == owner` AND `lease.token == token` "
                "(raising `LeaseError` otherwise), and set `lease.expires_at = now + ttl` (keeping the same token).\n"
                "3. Waiter promotion (`release`): promote queued waiters in FIFO order (`q.pop(0)`) AND assign a fresh strictly greater "
                "monotonic token via `self._alloc_token()` (NEVER reusing the released lease's token!).\n"
                "4. Fenced storage writes (`write_with_fence`): purge any expired lease at `now` first; raise `StaleTokenError` if "
                "`token <= 0`, OR if `token < self.high_water.get(resource, 0)`, OR if there is an active (non-expired) lease on "
                "`resource` with `lease.token > token`. Otherwise advance `self.high_water[resource] = max(self.high_water.get(resource, 0), token)` "
                "(never lowering high_water!) and write `self.storage[(resource, key)] = value`.\n\n"
                "```python\n" + _P1_LEASE_SOURCE + "```"
            ),
            grader=_grade_p1,
        ),
        BenchTask(
            task_id="P2_multifile_rate_quota_sr",
            category="patch",
            title="Multi-File 2-Module SEARCH/REPLACE: Coupled Atomic TokenBucket & TenantQuotaRouter",
            weight=1.0,
            system_prompt=(
                "You are a surgical multi-file code editor. For each modified file emit `# === FILE: <filename> ===` "
                "followed by exact SEARCH/REPLACE blocks (`<<<<<<< SEARCH`, `=======`, `>>>>>>> REPLACE`). "
                "No prose outside file headers and patch blocks."
            ),
            user_prompt=(
                "Audit both modules below (`token_bucket.py` and `tenant_router.py`) and fix ALL coupled rate-limiting bugs "
                "using ONLY `# === FILE: ... ===` headers and exact SEARCH/REPLACE blocks:\n"
                "1. Sub-second fixed-point refill & clock skew (`token_bucket.py`): track integer milli-tokens (`capacity * 1000`) "
                "so sub-second calls (`elapsed_ms * refill_rate_per_sec` milli-tokens) accumulate accurately without rounding loss. "
                "If `now_ms <= self.last_ms` (backward clock skew), `refill` MUST be a no-op (never subtract tokens or move `last_ms` backward).\n"
                "2. Exact ceiling `wait_ms`, impossible-cost handling, and non-destructive preview (`token_bucket.py`): "
                "add `check_wait_ms(self, tokens: int, now_ms: int) -> int` which refills to `now_ms` without consuming tokens and returns: "
                "`0` if `tokens <= 0` or affordable now; `-1` if `tokens > self.capacity`; otherwise exact ceiling milliseconds "
                "`(deficit_milli + self.refill_rate_per_sec - 1) // self.refill_rate_per_sec`. Update `consume` to use `check_wait_ms`.\n"
                "3. Atomic two-bucket admission & wait propagation (`tenant_router.py`): `admit(tenant_id, cost, now_ms)` MUST check BOTH "
                "`tb.check_wait_ms(cost, now_ms)` and `self.global_bucket.check_wait_ms(cost, now_ms)` BEFORE consuming from either bucket. "
                "If either returns `-1`, return `(False, -1)` without debiting either bucket. If either returns `> 0`, return `(False, max(wait_t, wait_g))` "
                "without debiting either bucket. Only when both return `0`, debit both buckets and return `(True, 0)`.\n\n"
                "# === FILE: token_bucket.py ===\n```python\n" + _P2_TOKEN_BUCKET_SOURCE + "```\n\n"
                "# === FILE: tenant_router.py ===\n```python\n" + _P2_TENANT_ROUTER_SOURCE + "```"
            ),
            grader=_grade_p2,
        ),
        BenchTask(
            task_id="P3_unified_diff_cron_matcher",
            category="patch",
            title="Unified Diff (---/+++/@@): 4-Bug POSIX Cron Matcher & Next-Fire Engine",
            weight=1.0,
            system_prompt=diff_sys,
            user_prompt=(
                "Audit `cron_eval.py` below and output ONLY a valid standard unified diff (`--- a/cron_eval.py`, `+++ b/cron_eval.py`, `@@ ... @@`) "
                "fixing ALL 4 subtle bugs:\n"
                "1. Inclusive ranges & `start/step` syntax (`_parse_field`): `a-b/step` MUST include `b` (`range(lo, hi + 1, step)`), "
                "and single-start stepped syntax `a/step` (e.g. `5/15`) MUST expand from `a` through the upper bound inclusive (`5, 20, 35, 50`).\n"
                "2. Cron day-of-week & Sunday `7 == 0`: in `_parse_field(..., is_dow=True)`, accept `0..7` (including in ranges like `5-7`) and map `7 -> 0`. "
                "In `matches`, convert Python's `dt.weekday()` (Mon=0..Sun=6) to cron DOW `(dt.weekday() + 1) % 7` (Sun=0..Sat=6).\n"
                "3. POSIX DOM/DOW union semantics (`matches`): when BOTH `dom_s != '*'` AND `dow_s != '*'`, the day matches if EITHER "
                "`dt.day in doms` OR `cron_dow in dows`; otherwise both must match.\n"
                "4. Strict `next_fire` & leap-day multi-year horizon (`next_fire`): always start strictly AFTER `after_dt` "
                "(`after_dt.replace(second=0, microsecond=0) + timedelta(minutes=1)`), and scan up to 8 years (fast-forwarding unmatched months/hours "
                "so `0 0 29 2 *` from 2025 finds `2028-02-29 00:00` quickly).\n\n"
                "# === FILE: cron_eval.py ===\n```python\n" + _P3_CRON_SOURCE + "```"
            ),
            grader=_grade_p3,
        ),
        BenchTask(
            task_id="LC1_24k_cloud_egress_audit",
            category="longctx",
            title="24K-Token Multi-Region Cloud Egress & Credit Audit (16 Files + 3 Red Herrings)",
            weight=1.0,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Audit the 16-file Python cloud billing repository below (~24K tokens). There are NO bug comments and 3 red-herring files.\n"
                "There are TWO LIVE BUGS in TWO DIFFERENT LIVE FILES:\n"
                "- Bug 1: the live egress pipeline violates the canonical free-tier vs replication order defined in `billing_spec.py`.\n"
                "- Bug 2: the live invoice builder has an off-by-one eligibility boundary bug against the inclusive rule in `tier_discounts.py`.\n\n"
                "Find BOTH live bugs and compute the exact corrected values for:\n"
                "`raw_gib=12_000`, `plan='enterprise'`, `mode='multi_region_dr'`, `route='us-east->eu-central'`, "
                "`peering='private_backbone'`, `credit_pool_cents=50_000`,\n"
                "where `corrected_final_invoice_cents = corrected_egress_cents - corrected_credit_cents`.\n"
                "Return ONLY JSON:\n"
                '{"bug1_file": "...", "bug1_function": "...", "bug2_file": "...", "bug2_function": "...", '
                '"effective_rate_millicents_per_gib": int, "corrected_egress_cents": int, '
                '"corrected_credit_cents": int, "corrected_final_invoice_cents": int}\n\n'
                + _build_lc1_codebase()
            ),
            grader=_grade_lc1,
        ),
        BenchTask(
            task_id="LC2_30k_supply_chain_bom_audit",
            category="longctx",
            title="30K-Token Recursive BOM Scrap & Quarterly Customs Audit (18 Files + 4 Red Herrings)",
            weight=1.0,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Audit the 18-file Python supply-chain repository below (~30K tokens). There are NO bug comments and 4 red-herring files.\n"
                "There are TWO LIVE BUGS in TWO DIFFERENT LIVE FILES:\n"
                "- Bug 1: the live BOM explosion function violates the recursive yield-loss invariant in `bom_invariants.py` for nested subassemblies.\n"
                "- Bug 2: the live customs tariff function ignores quarterly sourcing overrides in `supplier_overrides.py`.\n\n"
                "Find BOTH live bugs and compute exact corrected values for:\n"
                "`sku='SKU_ACTUATOR_X9'`, `order_qty=4`, `quarter='2026Q4'`,\n"
                "where `override_origin_country` is the effective `2026Q4` origin country of `PART_BEARING_B7`, and "
                "`corrected_total_landed_cents = corrected_batch_bom_cost_cents + corrected_tariff_cents`.\n"
                "Return ONLY JSON:\n"
                '{"bug1_file": "...", "bug1_function": "...", "bug2_file": "...", "bug2_function": "...", '
                '"override_origin_country": "...", "corrected_batch_bom_cost_cents": int, '
                '"corrected_tariff_cents": int, "corrected_total_landed_cents": int}\n\n'
                + _build_lc2_codebase()
            ),
            grader=_grade_lc2,
        ),
        BenchTask(
            task_id="LC3_36k_incident_config_audit",
            category="longctx",
            title="36K-Token Mixed Incident Logs + Rollout YAML + Gateway Services 5-Hop Audit",
            weight=1.0,
            system_prompt=strict_json_sys,
            user_prompt=(
                "Audit the 20-file production bundle below (~36K tokens: structured logs, rollout YAML, profiles, spec, and Python gateway services). "
                "There are NO bug comments and multiple decoy log warnings / superseded profiles.\n"
                "Trace the 5-hop root cause of the fatal HTTP 504 `UPSTREAM_DEADLINE_EXCEEDED` incident in the logs:\n"
                "1. Identify `failing_correlation_id`, its `active_rollout_revision` (from `config/rollout_manifest.yaml`), and `active_profile`.\n"
                "2. Find Bug 1 in the live retry backoff module (violates `docs/gateway_sla_spec.md` cap from `profiles/defaults.py`).\n"
                "3. Find Bug 2 in the live downstream deadline budget module (omits profile `ingress_overhead_ms` subtraction per `docs/gateway_sla_spec.md`).\n"
                "4. Compute `corrected_total_backoff_ms` and `corrected_downstream_deadline_ms` for the failing request's `client_deadline_ms` and active profile.\n"
                "Return ONLY JSON:\n"
                '{"failing_correlation_id": "...", "active_rollout_revision": "...", "active_profile": "...", '
                '"bug1_file": "...", "bug1_function": "...", "bug2_file": "...", "bug2_function": "...", '
                '"corrected_total_backoff_ms": int, "corrected_downstream_deadline_ms": int}\n\n'
                + _build_lc3_bundle()
            ),
            grader=_grade_lc3,
        ),
    ]


def build_pillar_f_tasks() -> list[BenchTask]:
    """Wrap official v3.1-extreme Pillar F (T1..T4) tasks verbatim."""
    out: list[BenchTask] = []
    for t in v3.build_tasks():
        if t.pillar == "agentic":
            out.append(
                BenchTask(
                    task_id=t.task_id,
                    category="pillar_f",
                    title=t.title,
                    weight=t.weight,
                    system_prompt=t.system_prompt,
                    user_prompt=t.user_prompt,
                    grader=t.grader,
                    max_tokens_think=t.max_tokens_think,
                    max_tokens_no_think=t.max_tokens_no_think,
                )
            )
    return out


def select_tasks(suite: str, tasks_arg: str | None) -> list[BenchTask]:
    heldout = build_heldout_tasks()
    pillar_f = build_pillar_f_tasks()
    if suite == "heldout":
        pool = heldout
    elif suite == "pillar_f":
        pool = pillar_f
    elif suite == "all":
        pool = pillar_f + heldout
    elif suite == "patches":
        pool = [t for t in pillar_f if t.task_id.startswith("T1")] + [t for t in heldout if t.category == "patch"]
    elif suite == "longctx":
        pool = [t for t in pillar_f if t.task_id.startswith("T4")] + [t for t in heldout if t.category == "longctx"]
    elif suite == "ultra_longctx":
        pool = build_ultra_longctx_tasks()
    else:
        raise ValueError(f"Unknown suite: {suite}")

    if tasks_arg:
        want = {x.strip().lower() for x in tasks_arg.split(",") if x.strip()}
        pool = [t for t in pool if t.task_id.lower() in want or any(t.task_id.lower().startswith(w) for w in want)]
    return pool


# ============================================================================
# Deterministic Self-Test (verifies graders, token sizes, 0% unpatched, 100% ref)
# ============================================================================

def run_self_test() -> int:
    print("=== Running Held-Out Benchmark Grader & Anti-Contamination Self-Test ===")
    tasks = {t.task_id: t for t in build_heldout_tasks()}

    for tid, lo_tok, hi_tok in [
        ("LC1_24k_cloud_egress_audit", 20_000, 28_000),
        ("LC2_30k_supply_chain_bom_audit", 26_000, 34_000),
        ("LC3_36k_incident_config_audit", 32_000, 40_000),
    ]:
        chars = len(tasks[tid].user_prompt)
        est_toks = chars / 2.85
        print(f"  [size] {tid:32s}: {chars:7d} chars (~{est_toks:,.0f} est tokens)")
        assert lo_tok <= est_toks <= hi_tok, f"{tid} est_toks={est_toks:.0f} outside [{lo_tok}, {hi_tok}]"

    p1_base_frac, p1_base_det = run_multifile_python_harness({"lease_mod.py": _P1_LEASE_SOURCE + "\n" + _P1_HARNESS}, "import lease_mod\n")
    print(f"  [P1 unpatched] {p1_base_frac*100:5.1f}% | {p1_base_det}")
    assert p1_base_frac == 0.0, f"P1 unpatched should score 0%, got {p1_base_frac}"
    p1_ref_frac, p1_ref_det = _grade_p1(_P1_REFERENCE_PATCH)
    print(f"  [P1 reference] {p1_ref_frac*100:5.1f}% | {p1_ref_det}")
    assert p1_ref_frac == 1.0, f"P1 reference should score 100%, got {p1_ref_frac}: {p1_ref_det}"
    assert _grade_p1("no patch here")[0] == 0.0
    p1_partial = _P1_REFERENCE_PATCH.split(">>>>>>> REPLACE")[0] + ">>>>>>> REPLACE\n"
    p1_part_frac, p1_part_det = _grade_p1(p1_partial)
    print(f"  [P1 partial 1/4] {p1_part_frac*100:5.1f}% | {p1_part_det}")
    assert 0.0 < p1_part_frac < 1.0, f"P1 partial should score strictly between 0 and 1, got {p1_part_frac}" 

    p2_base_frac, p2_base_det = run_multifile_python_harness(_P2_BASE_FILES, _P2_HARNESS)
    print(f"  [P2 unpatched] {p2_base_frac*100:5.1f}% | {p2_base_det}")
    assert p2_base_frac == 0.0, f"P2 unpatched should score 0%, got {p2_base_frac}"
    p2_ref_frac, p2_ref_det = _grade_p2(_P2_REFERENCE_PATCH)
    print(f"  [P2 reference] {p2_ref_frac*100:5.1f}% | {p2_ref_det}")
    assert p2_ref_frac == 1.0, f"P2 reference should score 100%, got {p2_ref_frac}: {p2_ref_det}"
    assert _grade_p2("no patch here")[0] == 0.0

    p3_base_frac, p3_base_det = run_multifile_python_harness({"cron_eval.py": _P3_CRON_SOURCE}, _P3_HARNESS)
    print(f"  [P3 unpatched] {p3_base_frac*100:5.1f}% | {p3_base_det}")
    assert p3_base_frac == 0.0, f"P3 unpatched should score 0%, got {p3_base_frac}"
    p3_ref_frac, p3_ref_det = _grade_p3(_P3_REFERENCE_DIFF)
    print(f"  [P3 reference] {p3_ref_frac*100:5.1f}% | {p3_ref_det}")
    assert p3_ref_frac == 1.0, f"P3 reference should score 100%, got {p3_ref_frac}: {p3_ref_det}"
    assert _grade_p3("no diff here")[0] == 0.0

    def _parse_bundle_files(bundle: str) -> dict[str, str]:
        files: dict[str, str] = {}
        cur_name: str | None = None
        buf: list[str] = []
        for ln in bundle.splitlines():
            m = re.match(r"^# === FILE: (.+?) ===$", ln)
            if m:
                if cur_name is not None:
                    files[cur_name] = "\n".join(buf) + "\n"
                cur_name = m.group(1).strip()
                buf = []
            elif cur_name is not None:
                buf.append(ln)
        if cur_name is not None:
            files[cur_name] = "\n".join(buf) + "\n"
        return files

    lc1_files = _parse_bundle_files(_build_lc1_codebase())
    lc1_verify_code = (
        "from billing_spec import quote_egress_reference\n"
        "from invoice_builder import build_live_invoice, apply_committed_spend_credit\n"
        "bg, er, ec = quote_egress_reference(12_000, 'enterprise', 'multi_region_dr', 'us-east->eu-central', 'private_backbone')\n"
        "assert (bg, er, ec) == (20_000, 6480, 129_600), (bg, er, ec)\n"
        "buggy = build_live_invoice(12_000, 'enterprise', 'multi_region_dr', 'us-east->eu-central', 'private_backbone', 50_000)\n"
        "assert buggy['egress'] != 129_600, buggy\n"
        "assert apply_committed_spend_credit(129_600, 'enterprise', 50_000) == 0\n"
        "print('BENCH_SCORE:1/1|lc1_live_bugs_confirmed')\n"
    )
    f_lc1_chk, d_lc1_chk = run_multifile_python_harness(lc1_files, lc1_verify_code)
    assert f_lc1_chk == 1.0, f"LC1 bug confirmation failed: {d_lc1_chk}"

    lc2_files = _parse_bundle_files(_build_lc2_codebase())
    lc2_verify_code = (
        "from procurement_planner import plan_landed_order\n"
        "from supplier_overrides import get_effective_origin\n"
        "assert get_effective_origin('PART_BEARING_B7', '2026Q4') == 'VN'\n"
        "buggy = plan_landed_order('SKU_ACTUATOR_X9', 4, '2026Q4')\n"
        "assert buggy['bom'] != 73_000 and buggy['tariff'] != 3_540, buggy\n"
        "print('BENCH_SCORE:1/1|lc2_live_bugs_confirmed')\n"
    )
    f_lc2_chk, d_lc2_chk = run_multifile_python_harness(lc2_files, lc2_verify_code)
    assert f_lc2_chk == 1.0, f"LC2 bug confirmation failed: {d_lc2_chk}"

    lc3_files = _parse_bundle_files(_build_lc3_bundle())
    lc3_files["profiles/__init__.py"] = ""
    lc3_files["gateway/__init__.py"] = ""
    lc3_verify_code = (
        "from profiles.eu_west_strict import PROFILE\n"
        "from gateway.retry_policy import compute_total_backoff_ms\n"
        "from gateway.deadline_budget import compute_downstream_deadline_ms\n"
        "assert compute_total_backoff_ms(PROFILE) == 700\n"
        "assert compute_downstream_deadline_ms(900, PROFILE) == 200\n"
        "print('BENCH_SCORE:1/1|lc3_live_bugs_confirmed')\n"
    )
    f_lc3_chk, d_lc3_chk = run_multifile_python_harness(lc3_files, lc3_verify_code)
    assert f_lc3_chk == 1.0, f"LC3 bug confirmation failed: {d_lc3_chk}"

    for tid, expected, grader in [
        ("LC1_24k_cloud_egress_audit", _LC1_EXPECTED, _grade_lc1),
        ("LC2_30k_supply_chain_bom_audit", _LC2_EXPECTED, _grade_lc2),
        ("LC3_36k_incident_config_audit", _LC3_EXPECTED, _grade_lc3),
    ]:
        f_ref, d_ref = grader(json.dumps(expected))
        f_bad, _ = grader("{}")
        print(f"  [{tid} ref] {f_ref*100:5.1f}% | {d_ref}")
        assert f_ref == 1.0, f"{tid} reference failed: {d_ref}"
        assert f_bad == 0.0, f"{tid} empty should score 0%"

    for tid, task in tasks.items():
        assert "# BUG" not in task.user_prompt.upper() and "BUG #" not in task.user_prompt.upper(), (
            f"Leaked bug marker in {tid}"
        )

    lc4_task = build_ultra_longctx_tasks()[0]
    lc4_chars = len(lc4_task.user_prompt)
    lc4_toks = lc4_chars / 2.85
    print(f"  [size] {lc4_task.task_id:32s}: {lc4_chars:7d} chars (~{lc4_toks:,.0f} est tokens)")
    assert lc4_toks >= 66_000, f"LC4 should exceed 65K window, got {lc4_toks:.0f}"
    lc4_files = _parse_bundle_files(_build_lc4_megarepo())
    lc4_verify_code = (
        "from margin_call_engine import evaluate_margin_call\n"
        "from regime_calendar import get_active_regime\n"
        "assert get_active_regime('2026-12-07') == 'elevated'\n"
        "buggy = evaluate_margin_call(5_000_000, 'EUR', 'IG_CORP', 40_000_000, 1200, '2026-12-07')\n"
        "assert buggy['eligible'] != 4_833_000 and buggy['req_im'] != 5_520_000 and buggy['shortfall'] == 0, buggy\n"
        "print('BENCH_SCORE:1/1|lc4_live_bugs_confirmed')\n"
    )
    f_lc4_chk, d_lc4_chk = run_multifile_python_harness(lc4_files, lc4_verify_code)
    assert f_lc4_chk == 1.0, f"LC4 bug confirmation failed: {d_lc4_chk}"
    f4_ref, d4_ref = _grade_lc4(json.dumps(_LC4_EXPECTED))
    print(f"  [LC4_72k ref] {f4_ref*100:5.1f}% | {d4_ref}")
    assert f4_ref == 1.0 and _grade_lc4("{}")[0] == 0.0

    print("=== ALL SELF-TESTS PASSED 100% ===")
    return 0


# ============================================================================
# Live Benchmark Runner
# ============================================================================

def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self-test", action="store_true", help="Run deterministic grader & anti-contamination self-tests")
    ap.add_argument("--endpoint", default="http://127.0.0.1:18940/v1")
    ap.add_argument("--model", default="apex-swarm-auto")
    ap.add_argument("--label", default="")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--engine-hint", default="auto")
    ap.add_argument("--thinking", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--suite", choices=["heldout", "pillar_f", "all", "patches", "longctx", "ultra_longctx"], default="heldout")
    ap.add_argument("--tasks", default=None, help="Comma-separated task IDs or prefixes")
    ap.add_argument("--out-json", default="", help="Write structured JSON results to this path")
    args = ap.parse_args(argv)

    if args.self_test:
        return run_self_test()

    tasks = select_tasks(args.suite, args.tasks)
    if not tasks:
        print("No tasks matched.", file=sys.stderr)
        return 2

    label = args.label or f"{args.model} ({args.suite})"
    engine = v3._detect_engine(args.model, label, args.engine_hint)
    print(f"=== ApexSwarm Surgical Patch & Long-Context Benchmark ({args.suite}) ===")
    print(f"Label: {label} | Model: {args.model} | Engine: {engine} | Endpoint: {args.endpoint}")
    print(f"Tasks: {len(tasks)} | Thinking: {args.thinking} | Timeout: {args.timeout}s")
    print("-" * 88)

    results: list[dict[str, Any]] = []
    total_pts = 0.0
    max_pts = sum(t.weight for t in tasks)
    total_wall = 0.0

    for idx, task in enumerate(tasks, 1):
        t_mode = args.thinking
        if t_mode == "auto":
            t_mode = "on"
        max_tok = task.max_tokens_think if t_mode == "on" else task.max_tokens_no_think
        print(f"[{idx:02d}/{len(tasks):02d}] {task.task_id:34s} ({task.category:8s}) ... ", end="", flush=True)
        try:
            call = v3.call_llm_bench_v3(
                args.endpoint,
                args.model,
                task.system_prompt,
                task.user_prompt,
                max_tokens=max_tok,
                temperature=args.temperature,
                thinking_mode=t_mode,
                timeout=args.timeout,
                api_key=args.api_key,
                engine=engine,
            )
            frac, detail = task.grader(call["content"])
            pts = round(frac * task.weight, 3)
            status = "PASS" if frac >= 0.999 else ("PARTIAL" if frac > 0.0 else "FAIL")
            total_pts += pts
            total_wall += call["wall_sec"]
            print(
                f"{status:7s} {pts:4.2f}/{task.weight:4.2f} ({frac*100:5.1f}%) | "
                f"{call['server_tok_s']:5.1f} tok/s | {call['wall_sec']:6.2f}s | {detail[:80]}"
            )
            results.append(
                {
                    "task_id": task.task_id,
                    "category": task.category,
                    "title": task.title,
                    "status": status,
                    "fraction": round(frac, 4),
                    "points": pts,
                    "weight": task.weight,
                    "detail": detail,
                    "prompt_tokens": call["prompt_tokens"],
                    "completion_tokens": call["completion_tokens"],
                    "wall_sec": call["wall_sec"],
                    "ttft_ms": call["ttft_ms"],
                    "server_tok_s": call["server_tok_s"],
                    "finish_reason": call["finish_reason"],
                    "response_excerpt": call["content"][:1200],
                }
            )
        except Exception as exc:
            print(f"ERROR   0.00/{task.weight:4.2f} | {exc}")
            results.append(
                {
                    "task_id": task.task_id,
                    "category": task.category,
                    "title": task.title,
                    "status": "ERROR",
                    "fraction": 0.0,
                    "points": 0.0,
                    "weight": task.weight,
                    "detail": str(exc),
                    "wall_sec": 0.0,
                }
            )

    pct = (total_pts / max_pts * 100.0) if max_pts > 0 else 0.0
    cat_summary: dict[str, dict[str, Any]] = {}
    for cat in ("pillar_f", "patch", "longctx"):
        rows = [r for r in results if r["category"] == cat]
        if rows:
            cp = sum(r["points"] for r in rows)
            cw = sum(r["weight"] for r in rows)
            cat_summary[cat] = {
                "points": round(cp, 3),
                "max_points": round(cw, 3),
                "pct": round(cp / cw * 100.0, 2) if cw > 0 else 0.0,
                "passed": sum(1 for r in rows if r["status"] == "PASS"),
                "total": len(rows),
            }

    print("-" * 88)
    print(f"TOTAL: {total_pts:.2f}/{max_pts:.2f} ({pct:.1f}%) | Wall: {total_wall:.1f}s")
    for cat, s in cat_summary.items():
        print(f"  {cat:10s}: {s['points']:.2f}/{s['max_points']:.2f} ({s['pct']:.1f}%) [{s['passed']}/{s['total']} PASS]")

    summary_obj = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "suite": args.suite,
        "label": label,
        "model": args.model,
        "endpoint": args.endpoint,
        "engine": engine,
        "score_points": round(total_pts, 3),
        "max_points": round(max_pts, 3),
        "score_pct": round(pct, 2),
        "total_wall_sec": round(total_wall, 2),
        "categories": cat_summary,
        "results": results,
    }
    if args.out_json:
        out_p = Path(args.out_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary_obj, indent=2), encoding="utf-8")
        print(f"Saved JSON report to: {out_p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
