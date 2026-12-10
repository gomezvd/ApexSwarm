"""Self-Evolving Verified Project Playbooks (I3a) for ApexSwarm.

Deterministic, zero-LLM procedural playbook evolution tightly aligned with
ApexSwarm's L0/L1/L2 memory architecture (`memory_store.py` & `projects.py`):

  - Anti-Hallucination Promotion Guard:
    `record_verified_lesson()` ONLY promotes a lesson when `passed_oracle=True`,
    preventing speculative or self-graded LLM rules from poisoning project memory.
  - Canonical Root-Cause Deduplication:
    Normalizes volatile details (line numbers, hex pointers, numeric literals,
    timestamps) into a deterministic SHA-256 root-cause fingerprint so recurring
    bugs reinforce and refine a single rule instead of spamming duplicates.
  - Per-Project Atomic JSONL Persistence:
    Stores each `project_id` in its own `0600` JSONL file (`os.replace` + `fsync`),
    with secret/PII redaction via `memory_store.scrub_secrets()` and optional
    mirroring into L2 `MemoryStore.store_playbook(verified_by="deterministic_oracle")`.
  - Deterministic Staleness Decay & Quarantine:
    Unreconfirmed rules decay exponentially over `half_life_days` and drop to
    `status="decayed"` once confidence falls below threshold; repeatedly harmful
    rules quarantine automatically.
  - Sub-5ms BM25 + Archetype Retrieval:
    Zero-LLM deterministic BM25 + archetype + decayed-confidence ranking emits a
    concise, XML-escaped `<verified_project_playbooks>` block bounded by `max_chars`
    with anti-feedback-loop hygiene (`hit_count` NEVER inflates relevance).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import re
import threading
import time
from typing import Any, Iterable, Sequence

from .memory_store import _chmod_private, get_app_support_dir, scrub_secrets
from .projects import slugify_human_label


VALID_FAILURE_SOURCES: frozenset[str] = frozenset(
    {
        "sim_verify",
        "bug_catcher",
        "apexforge_redteam",
        "foveated_qa",
        "web_runtime_heal",
        "oracle_generic",
    }
)

_TOKEN_RE = re.compile(r"[a-z0-9_+#.-]{2,}", re.I)
_CAMEL_SPLIT_RE = re.compile(r"([a-z0-9])([A-Z])")
_HEX_RE = re.compile(r"\b0x[0-9a-f]+\b", re.I)
_LINE_NUM_RE = re.compile(r"\b(?:line|col|column|row|pos|offset|idx|index)\s*[:=#]?\s*\d+\b", re.I)
_NUM_RE = re.compile(r"\b\d+(?:\.\d+)?\b")
_STOPWORDS: frozenset[str] = frozenset(
    {
        "at", "of", "in", "on", "to", "by", "is", "it", "as", "or", "an", "be", "do", "if",
        "no", "so", "up", "we", "he", "me", "my", "us", "el", "la", "de", "en", "un", "es",
        "the", "and", "for", "that", "this", "with", "from", "into", "when", "where",
        "were", "have", "has", "had", "not", "but", "are", "was", "will", "can", "all",
        "any", "use", "using", "used", "only", "make", "sure", "must", "should", "avoid",
        "instead", "line", "col", "row", "ptr",
        "error", "failed", "failure", "issue", "bug", "code", "file", "function", "value",
        "para", "con", "por", "una", "uno", "unos", "unas", "los", "las", "del", "que",
        "como", "pero", "sin", "sobre", "entre", "desde", "hasta", "donde",
    }
)

_MAX_ANTI_PATTERN_CHARS = 320
_MAX_FIX_PATTERN_CHARS = 360
_MAX_DIGEST_CHARS = 240
_MAX_KEYWORDS = 16


def _tokenize(text: str) -> list[str]:
    """Deterministic code-aware tokenizer (handles camelCase, snake_case, kebab-case, ES/EN)."""
    if not text:
        return []
    expanded = _CAMEL_SPLIT_RE.sub(r"\1 \2", str(text))
    raw_tokens = _TOKEN_RE.findall(expanded.lower())
    out: list[str] = []
    for tok in raw_tokens:
        clean = tok.strip(".-_")
        if len(clean) < 2:
            continue
        out.append(clean)
        if "_" in clean or "-" in clean or "." in clean:
            for part in re.split(r"[_.-]+", clean):
                if len(part) >= 2 and part != clean:
                    out.append(part)
    return out


def _normalize_for_fingerprint(text: str) -> str:
    txt = str(text or "").strip().lower()
    txt = _HEX_RE.sub("<hex>", txt)
    txt = _LINE_NUM_RE.sub("<loc>", txt)
    txt = _NUM_RE.sub("<n>", txt)
    toks = [t for t in _tokenize(txt) if t not in _STOPWORDS and t not in ("<hex>", "<loc>", "<n>")]
    # Preserve deduplicated sorted core terms so small rewordings collide cleanly
    unique_sorted = sorted(set(toks))[:20]
    return " ".join(unique_sorted) if unique_sorted else re.sub(r"\s+", " ", txt)[:120]


def _extract_keywords(texts: Sequence[str], explicit: Sequence[str] = (), limit: int = _MAX_KEYWORDS) -> list[str]:
    counts: Counter[str] = Counter()
    ordered: list[str] = []
    seen: set[str] = set()
    for kw in explicit:
        for tok in _tokenize(str(kw)):
            if tok not in _STOPWORDS and not tok.isdigit() and tok not in seen:
                seen.add(tok)
                ordered.append(tok)
    for t in texts:
        for tok in _tokenize(str(t)):
            if tok not in _STOPWORDS and not tok.isdigit():
                counts[tok] += 1
    for tok, _ in counts.most_common(limit * 2):
        if tok not in seen:
            seen.add(tok)
            ordered.append(tok)
        if len(ordered) >= limit:
            break
    return ordered[:limit]


def _xml_escape(text: str) -> str:
    return (
        str(text or "")
        .replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _clean_scrubbed(text: str, *, max_chars: int) -> str:
    scrubbed, _ = scrub_secrets(str(text or ""))
    collapsed = re.sub(r"\s+", " ", scrubbed).strip()
    if len(collapsed) > max_chars:
        return collapsed[: max_chars - 1].rstrip() + "…"
    return collapsed


# ---------------------------------------------------------------------------
# Data Structures
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FailureEvidence:
    """Structured oracle-observed failure evidence from ApexSwarm verifiers."""

    source: str  # sim_verify | bug_catcher | apexforge_redteam | foveated_qa | web_runtime_heal | oracle_generic
    archetype: str  # python_algo | state_machine | web_app | 3d_scene | architecture_design | strategy_economic | patch_diff | general
    summary: str
    anti_pattern: str = ""
    counterexample_trace: str = ""
    defect_category: str = ""
    severity: str = "P1"
    trigger_keywords: tuple[str, ...] = ()
    oracle_name: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def normalized_source(self) -> str:
        s = str(self.source or "oracle_generic").strip().lower()
        return s if s in VALID_FAILURE_SOURCES else "oracle_generic"

    def normalized_archetype(self) -> str:
        a = re.sub(r"[^a-z0-9_/-]+", "_", str(self.archetype or "general").strip().lower()).strip("_")
        return a or "general"

    def canonical_fingerprint(self) -> str:
        """Deterministic root-cause SHA-256 prefix (20 hex chars) for deduplication."""
        core_src = self.anti_pattern.strip() or self.summary.strip()
        canon_core = _normalize_for_fingerprint(core_src)
        cat = re.sub(r"[^a-z0-9_]+", "_", str(self.defect_category or "").strip().lower()).strip("_")
        material = f"{self.normalized_archetype()}|{self.normalized_source()}|{cat}|{canon_core}"
        return hashlib.sha256(material.encode("utf-8", errors="replace")).hexdigest()[:20]

    @classmethod
    def from_sim_verify(
        cls,
        archetype: str,
        summary: str,
        counterexample_trace: str,
        *,
        anti_pattern: str = "",
        defect_category: str = "behavioral_invariant",
        trigger_keywords: Sequence[str] = (),
        severity: str = "P0",
    ) -> "FailureEvidence":
        return cls(
            source="sim_verify",
            archetype=archetype,
            summary=summary,
            anti_pattern=anti_pattern or summary,
            counterexample_trace=counterexample_trace,
            defect_category=defect_category,
            severity=severity,
            trigger_keywords=tuple(trigger_keywords),
            oracle_name="sim_verify_sandbox",
        )

    @classmethod
    def from_bug_catcher(
        cls,
        archetype: str,
        summary: str,
        anti_pattern: str,
        *,
        defect_category: str = "patch_defect",
        trigger_keywords: Sequence[str] = (),
        severity: str = "P1",
    ) -> "FailureEvidence":
        return cls(
            source="bug_catcher",
            archetype=archetype,
            summary=summary,
            anti_pattern=anti_pattern,
            defect_category=defect_category,
            severity=severity,
            trigger_keywords=tuple(trigger_keywords),
            oracle_name="bug_catcher_audit",
        )

    @classmethod
    def from_apexforge_redteam(
        cls,
        archetype: str,
        structural_flaw: str,
        *,
        anti_pattern: str = "",
        defect_category: str = "structural_flaw",
        trigger_keywords: Sequence[str] = (),
        severity: str = "P1",
    ) -> "FailureEvidence":
        return cls(
            source="apexforge_redteam",
            archetype=archetype,
            summary=structural_flaw,
            anti_pattern=anti_pattern or structural_flaw,
            defect_category=defect_category,
            severity=severity,
            trigger_keywords=tuple(trigger_keywords),
            oracle_name="apexforge_redteam_oracle",
        )

    @classmethod
    def from_foveated_qa(
        cls,
        defect_type: str,
        reason: str,
        *,
        archetype: str = "web_app",
        view_label: str = "",
        trigger_keywords: Sequence[str] = (),
        severity: str = "P1",
    ) -> "FailureEvidence":
        desc = f"{defect_type}: {reason}" + (f" (view={view_label})" if view_label else "")
        return cls(
            source="foveated_qa",
            archetype=archetype,
            summary=desc,
            anti_pattern=desc,
            defect_category=defect_type,
            severity=severity,
            trigger_keywords=tuple(trigger_keywords) + (defect_type,),
            oracle_name="foveated_visual_qa",
        )


@dataclass
class PlaybookEntry:
    """Verified procedural playbook rule scoped to a single project."""

    rule_id: str
    project_id: str
    fingerprint: str
    archetype: str
    source: str
    defect_category: str
    trigger_keywords: list[str]
    anti_pattern: str
    verified_fix_pattern: str
    confidence: float
    hit_count: int
    verified_by_oracle: bool
    created_at: float
    last_validated_at: float
    helpful_count: int = 1
    harmful_count: int = 0
    status: str = "active"  # active | decayed | quarantined
    oracle_evidence_digest: str = ""

    def effective_confidence(self, *, now_ts: float | None = None, half_life_days: float = 30.0) -> float:
        now = time.time() if now_ts is None else float(now_ts)
        age_sec = max(0.0, now - float(self.last_validated_at or self.created_at))
        hl_sec = max(1.0, float(half_life_days) * 86400.0)
        decay_factor = 0.5 ** (age_sec / hl_sec)
        return round(max(0.0, min(1.0, float(self.confidence) * decay_factor)), 4)

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule_id": self.rule_id,
            "project_id": self.project_id,
            "fingerprint": self.fingerprint,
            "archetype": self.archetype,
            "source": self.source,
            "defect_category": self.defect_category,
            "trigger_keywords": list(self.trigger_keywords),
            "anti_pattern": self.anti_pattern,
            "verified_fix_pattern": self.verified_fix_pattern,
            "confidence": round(float(self.confidence), 4),
            "hit_count": int(self.hit_count),
            "helpful_count": int(self.helpful_count),
            "harmful_count": int(self.harmful_count),
            "verified_by_oracle": bool(self.verified_by_oracle),
            "status": self.status,
            "created_at": float(self.created_at),
            "last_validated_at": float(self.last_validated_at),
            "oracle_evidence_digest": self.oracle_evidence_digest,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "PlaybookEntry":
        return cls(
            rule_id=str(raw["rule_id"]),
            project_id=str(raw.get("project_id") or "default"),
            fingerprint=str(raw.get("fingerprint") or ""),
            archetype=str(raw.get("archetype") or "general"),
            source=str(raw.get("source") or "oracle_generic"),
            defect_category=str(raw.get("defect_category") or ""),
            trigger_keywords=[str(k) for k in (raw.get("trigger_keywords") or []) if str(k).strip()][:_MAX_KEYWORDS],
            anti_pattern=str(raw.get("anti_pattern") or ""),
            verified_fix_pattern=str(raw.get("verified_fix_pattern") or ""),
            confidence=float(raw.get("confidence", 0.75)),
            hit_count=int(raw.get("hit_count", 0)),
            helpful_count=int(raw.get("helpful_count", 1)),
            harmful_count=int(raw.get("harmful_count", 0)),
            verified_by_oracle=bool(raw.get("verified_by_oracle", False)),
            status=str(raw.get("status") or "active"),
            created_at=float(raw.get("created_at", 0.0)),
            last_validated_at=float(raw.get("last_validated_at", raw.get("created_at", 0.0))),
            oracle_evidence_digest=str(raw.get("oracle_evidence_digest") or ""),
        )


@dataclass
class PlaybookRetrievalResult:
    """Result returned by `PlaybookStore.retrieve_relevant_playbooks`."""

    project_id: str
    prompt_block: str
    entries: list[PlaybookEntry]
    scores: dict[str, float]
    elapsed_ms: float

    @property
    def block(self) -> str:
        return self.prompt_block

    def __str__(self) -> str:
        return self.prompt_block


# ---------------------------------------------------------------------------
# PlaybookStore (Per-Project Atomic JSONL + BM25 + Anti-Hallucination Guard)
# ---------------------------------------------------------------------------


class PlaybookStore:
    """Deterministic per-project store for oracle-verified self-evolving playbooks."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        *,
        half_life_days: float = 30.0,
        min_active_confidence: float = 0.22,
    ) -> None:
        if base_dir is not None:
            self.base_dir = Path(base_dir)
        else:
            self.base_dir = get_app_support_dir() / "playbooks"
        self.half_life_days = max(1.0, float(half_life_days))
        self.min_active_confidence = max(0.05, min(0.9, float(min_active_confidence)))
        self._lock = threading.RLock()
        # Cache keyed by project_id -> (mtime_ns, size, list[PlaybookEntry])
        self._cache: dict[str, tuple[int, int, list[PlaybookEntry]]] = {}

    def _project_path(self, project_id: str) -> Path:
        pid = str(project_id or "default").strip() or "default"
        slug = slugify_human_label(pid, max_len=40, default="project")
        h8 = hashlib.sha256(pid.encode("utf-8", errors="replace")).hexdigest()[:8]
        return self.base_dir / f"{slug}_{h8}.jsonl"

    def _load_locked(self, project_id: str) -> list[PlaybookEntry]:
        path = self._project_path(project_id)
        if not path.is_file():
            self._cache.pop(project_id, None)
            return []
        try:
            st = path.stat()
            sig = (int(st.st_mtime_ns), int(st.st_size))
        except OSError:
            return []
        cached = self._cache.get(project_id)
        if cached is not None and cached[0] == sig[0] and cached[1] == sig[1]:
            return [PlaybookEntry.from_dict(e.to_dict()) for e in cached[2]]

        entries: list[PlaybookEntry] = []
        try:
            raw_lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            return []
        for line in raw_lines:
            s = line.strip()
            if not s:
                continue
            try:
                obj = json.loads(s)
                if isinstance(obj, dict) and obj.get("rule_id"):
                    entries.append(PlaybookEntry.from_dict(obj))
            except Exception:
                continue
        self._cache[project_id] = (sig[0], sig[1], [PlaybookEntry.from_dict(e.to_dict()) for e in entries])
        return entries

    def _save_locked(self, project_id: str, entries: list[PlaybookEntry]) -> None:
        self.base_dir.mkdir(parents=True, exist_ok=True)
        _chmod_private(self.base_dir, is_dir=True)
        path = self._project_path(project_id)
        tmp = path.with_suffix(f".jsonl.tmp.{os.getpid()}.{threading.get_ident()}")
        # Deterministic ordering by rule_id for clean diffs and KV cache stability
        ordered = sorted(entries, key=lambda e: e.rule_id)
        payload = "\n".join(json.dumps(e.to_dict(), sort_keys=True, ensure_ascii=False) for e in ordered)
        if payload:
            payload += "\n"
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        _chmod_private(tmp)
        os.replace(tmp, path)
        _chmod_private(path)
        st = path.stat()
        self._cache[project_id] = (
            int(st.st_mtime_ns),
            int(st.st_size),
            [PlaybookEntry.from_dict(e.to_dict()) for e in ordered],
        )

    def list_entries(self, project_id: str, *, include_inactive: bool = False) -> list[PlaybookEntry]:
        with self._lock:
            entries = self._load_locked(project_id)
            if include_inactive:
                return entries
            return [e for e in entries if e.status == "active" and e.verified_by_oracle]

    def record_verified_lesson(
        self,
        project_id: str,
        evidence: FailureEvidence,
        fix_summary: str,
        *,
        passed_oracle: bool = True,
        now_ts: float | None = None,
        memory_store: Any = None,
        namespace: str | None = None,
    ) -> PlaybookEntry | None:
        """Promote a failure-to-fix lesson ONLY when verified by an oracle (`passed_oracle=True`).

        Anti-hallucination guard: returns `None` without writing if `passed_oracle` is False
        or if essential anti-pattern / fix fields are empty.
        """
        if passed_oracle is not True:
            return None

        pid = str(project_id or "default").strip() or "default"
        clean_fix = _clean_scrubbed(fix_summary, max_chars=_MAX_FIX_PATTERN_CHARS)
        raw_anti = evidence.anti_pattern.strip() or evidence.summary.strip()
        clean_anti = _clean_scrubbed(raw_anti, max_chars=_MAX_ANTI_PATTERN_CHARS)
        if not clean_fix or not clean_anti:
            return None

        now = time.time() if now_ts is None else float(now_ts)
        fp = evidence.canonical_fingerprint()
        rule_id = f"pb_{fp[:12]}"
        arch = evidence.normalized_archetype()
        src = evidence.normalized_source()
        cat = re.sub(r"[^a-z0-9_]+", "_", str(evidence.defect_category or "").strip().lower()).strip("_")
        digest_src = evidence.counterexample_trace.strip() or evidence.summary.strip()
        digest = _clean_scrubbed(digest_src, max_chars=_MAX_DIGEST_CHARS)
        new_kws = _extract_keywords(
            [arch, cat, clean_anti, clean_fix, evidence.summary],
            explicit=evidence.trigger_keywords,
            limit=_MAX_KEYWORDS,
        )

        with self._lock:
            entries = self._load_locked(pid)
            existing_idx = next(
                (i for i, e in enumerate(entries) if e.fingerprint == fp or e.rule_id == rule_id),
                None,
            )
            is_new = existing_idx is None
            if existing_idx is not None:
                cur = entries[existing_idx]
                explicit_new = _extract_keywords([], explicit=evidence.trigger_keywords, limit=_MAX_KEYWORDS)
                merged_kws: list[str] = []
                seen_kw: set[str] = set()
                for kw in explicit_new + list(cur.trigger_keywords) + new_kws:
                    if kw not in seen_kw:
                        seen_kw.add(kw)
                        merged_kws.append(kw)
                    if len(merged_kws) >= _MAX_KEYWORDS:
                        break
                cur.trigger_keywords = merged_kws
                cur.verified_fix_pattern = clean_fix
                cur.anti_pattern = clean_anti
                cur.helpful_count = int(cur.helpful_count) + 1
                cur.confidence = round(min(0.98, max(cur.confidence, 0.72) + 0.08 * (1.0 - max(cur.confidence, 0.72))), 4)
                cur.verified_by_oracle = True
                cur.status = "active"
                cur.last_validated_at = now
                if digest:
                    cur.oracle_evidence_digest = digest
                entry = cur
            else:
                entry = PlaybookEntry(
                    rule_id=rule_id,
                    project_id=pid,
                    fingerprint=fp,
                    archetype=arch,
                    source=src,
                    defect_category=cat,
                    trigger_keywords=new_kws,
                    anti_pattern=clean_anti,
                    verified_fix_pattern=clean_fix,
                    confidence=0.76,
                    hit_count=0,
                    helpful_count=1,
                    harmful_count=0,
                    verified_by_oracle=True,
                    status="active",
                    created_at=now,
                    last_validated_at=now,
                    oracle_evidence_digest=digest,
                )
                entries.append(entry)

            self._save_locked(pid, entries)
            result_copy = PlaybookEntry.from_dict(entry.to_dict())

        # Optional mirror into ApexSwarm's L2 deterministic MemoryStore
        if memory_store is not None:
            try:
                if is_new and hasattr(memory_store, "store_playbook"):
                    rule_line = f"[{arch}] AVOID: {clean_anti} | FIX: {clean_fix}"
                    memory_store.store_playbook(
                        namespace=namespace or pid,
                        scope_pattern=arch,
                        rule_text=rule_line,
                        playbook_id=rule_id,
                        trust_level="verified_oracle",
                        verified_by="deterministic_oracle",
                    )
                elif (not is_new) and hasattr(memory_store, "record_playbook_outcome"):
                    memory_store.record_playbook_outcome(
                        rule_id,
                        True,
                        source="deterministic_oracle",
                    )
            except Exception:
                pass

        return result_copy

    def record_rule_outcome(
        self,
        project_id: str,
        rule_id: str,
        *,
        passed_oracle: bool,
        now_ts: float | None = None,
    ) -> PlaybookEntry | None:
        """Deterministically update rule confidence/quarantine after an oracle-checked run."""
        pid = str(project_id or "default").strip() or "default"
        now = time.time() if now_ts is None else float(now_ts)
        with self._lock:
            entries = self._load_locked(pid)
            target = next((e for e in entries if e.rule_id == rule_id), None)
            if target is None:
                return None
            if passed_oracle:
                target.helpful_count += 1
                target.confidence = round(min(0.98, target.confidence + 0.06 * (1.0 - target.confidence)), 4)
                target.last_validated_at = now
                if target.status == "decayed":
                    target.status = "active"
            else:
                target.harmful_count += 1
                target.confidence = round(max(0.05, target.confidence * 0.72), 4)
                total = target.helpful_count + target.harmful_count
                if target.harmful_count >= 2 and total > 0 and (target.harmful_count / float(total)) > 0.40:
                    target.status = "quarantined"
            self._save_locked(pid, entries)
            return PlaybookEntry.from_dict(target.to_dict())

    def decay_stale_rules(
        self,
        project_id: str,
        *,
        now_ts: float | None = None,
        half_life_days: float | None = None,
        min_active_confidence: float | None = None,
    ) -> dict[str, int]:
        """Decay stale unconfirmed rules and demote rules below confidence floor."""
        pid = str(project_id or "default").strip() or "default"
        now = time.time() if now_ts is None else float(now_ts)
        hl = self.half_life_days if half_life_days is None else max(1.0, float(half_life_days))
        floor = self.min_active_confidence if min_active_confidence is None else float(min_active_confidence)

        decayed_count = 0
        updated_count = 0
        active_remaining = 0

        with self._lock:
            entries = self._load_locked(pid)
            if not entries:
                return {"checked": 0, "updated": 0, "decayed": 0, "active": 0}
            for e in entries:
                if e.status == "quarantined":
                    continue
                eff = e.effective_confidence(now_ts=now, half_life_days=hl)
                if eff < e.confidence - 1e-4:
                    e.confidence = eff
                    updated_count += 1
                if e.status == "active" and eff < floor:
                    e.status = "decayed"
                    decayed_count += 1
                if e.status == "active":
                    active_remaining += 1
            if updated_count > 0 or decayed_count > 0:
                self._save_locked(pid, entries)
            return {
                "checked": len(entries),
                "updated": updated_count,
                "decayed": decayed_count,
                "active": active_remaining,
            }

    def retrieve_relevant_playbooks(
        self,
        project_id: str,
        prompt: str,
        archetype: str = "",
        *,
        max_chars: int = 1200,
        max_rules: int = 5,
        min_score: float = 0.12,
        now_ts: float | None = None,
        update_hits: bool = False,
    ) -> PlaybookRetrievalResult:
        """Rank project playbooks with deterministic BM25 + archetype + decayed confidence (<5ms, 0 LLM)."""
        t0 = time.perf_counter()
        pid = str(project_id or "default").strip() or "default"
        now = time.time() if now_ts is None else float(now_ts)
        req_arch = re.sub(r"[^a-z0-9_/-]+", "_", str(archetype or "").strip().lower()).strip("_")
        q_tokens = [t for t in _tokenize(prompt) if t not in _STOPWORDS]
        if req_arch:
            q_tokens.extend(t for t in _tokenize(req_arch) if t not in _STOPWORDS)

        with self._lock:
            all_entries = self._load_locked(pid)

        active: list[tuple[PlaybookEntry, float]] = []
        for e in all_entries:
            if e.status != "active" or not e.verified_by_oracle:
                continue
            eff_conf = e.effective_confidence(now_ts=now, half_life_days=self.half_life_days)
            if eff_conf < self.min_active_confidence:
                continue
            active.append((e, eff_conf))

        if not active or (not q_tokens and not req_arch):
            return PlaybookRetrievalResult(
                project_id=pid,
                prompt_block="",
                entries=[],
                scores={},
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 3),
            )

        # Build BM25 corpus over active entries
        docs_tf: list[Counter[str]] = []
        doc_lens: list[int] = []
        df: Counter[str] = Counter()

        for e, _ in active:
            # Give trigger keywords 2x term weight for high-precision deterministic recall
            doc_terms = (
                list(e.trigger_keywords) * 2
                + _tokenize(e.archetype)
                + _tokenize(e.defect_category)
                + _tokenize(e.anti_pattern)
                + _tokenize(e.verified_fix_pattern)
            )
            tf = Counter(t for t in doc_terms if t not in _STOPWORDS)
            docs_tf.append(tf)
            doc_lens.append(max(1, sum(tf.values())))
            for term in tf:
                df[term] += 1

        n_docs = len(active)
        avgdl = sum(doc_lens) / float(max(1, n_docs))
        k1 = 1.2
        b = 0.75
        q_unique = list(dict.fromkeys(q_tokens))

        scored: list[tuple[float, PlaybookEntry]] = []
        for idx, (entry, eff_conf) in enumerate(active):
            tf = docs_tf[idx]
            dl = doc_lens[idx]
            bm25 = 0.0
            kw_hits = 0
            kw_set = set(entry.trigger_keywords)
            for qt in q_unique:
                freq = tf.get(qt, 0)
                if freq <= 0:
                    continue
                if qt in kw_set:
                    kw_hits += 1
                idf = math.log(1.0 + (n_docs - df[qt] + 0.5) / (df[qt] + 0.5))
                denom = freq + k1 * (1.0 - b + b * (dl / max(1.0, avgdl)))
                bm25 += idf * ((freq * (k1 + 1.0)) / max(1e-6, denom))

            # Normalize BM25 smoothly into [0, ~1.5]
            norm_bm25 = bm25 / (bm25 + 1.8) if bm25 > 0.0 else 0.0
            kw_bonus = min(0.25, 0.09 * kw_hits)

            arch_bonus = 0.0
            if req_arch and entry.archetype:
                if entry.archetype == req_arch:
                    arch_bonus = 0.35
                elif entry.archetype.split("_", 1)[0] == req_arch.split("_", 1)[0]:
                    arch_bonus = 0.14

            # Require either lexical overlap or exact archetype match to avoid spurious matches
            if norm_bm25 <= 0.0 and arch_bonus < 0.35:
                continue

            # Anti-feedback-loop invariant: hit_count is NEVER multiplied into relevance score!
            final_score = (norm_bm25 + kw_bonus + arch_bonus) * (0.45 + 0.55 * eff_conf)
            if final_score >= min_score:
                scored.append((round(final_score, 4), entry))

        scored.sort(key=lambda pair: (-pair[0], -pair[1].last_validated_at, pair[1].rule_id))
        selected = scored[: max(1, int(max_rules))]

        selected_entries: list[PlaybookEntry] = []
        selected_scores: dict[str, float] = {}
        block = render_playbooks_prompt_block(
            pid,
            [e for _, e in selected],
            max_chars=max_chars,
            included_out=selected_entries,
        )
        for sc, e in selected:
            if any(inc.rule_id == e.rule_id for inc in selected_entries):
                selected_scores[e.rule_id] = sc

        if update_hits and selected_entries:
            hit_ids = {e.rule_id for e in selected_entries}
            with self._lock:
                cur_entries = self._load_locked(pid)
                changed = False
                for e in cur_entries:
                    if e.rule_id in hit_ids:
                        e.hit_count += 1
                        changed = True
                if changed:
                    self._save_locked(pid, cur_entries)
            for e in selected_entries:
                e.hit_count += 1

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return PlaybookRetrievalResult(
            project_id=pid,
            prompt_block=block,
            entries=selected_entries,
            scores=selected_scores,
            elapsed_ms=elapsed_ms,
        )


def render_playbooks_prompt_block(
    project_id: str,
    entries: Sequence[PlaybookEntry],
    *,
    max_chars: int = 1200,
    included_out: list[PlaybookEntry] | None = None,
) -> str:
    """Format verified playbooks into a concise `<verified_project_playbooks>` XML block strictly <= max_chars."""
    if not entries or max_chars < 96:
        return ""
    header = (
        f'<verified_project_playbooks project="{_xml_escape(project_id)}">\n'
        "Oracle-verified project guardrails (apply where relevant; do not copy prior outputs):\n"
    )
    footer = "</verified_project_playbooks>"
    budget = int(max_chars) - len(header) - len(footer)
    if budget <= 24:
        return ""

    lines: list[str] = []
    used = 0
    for e in entries:
        line = (
            f"- [{_xml_escape(e.archetype)}|{e.rule_id}|c={e.confidence:.2f}] "
            f"AVOID: {_xml_escape(e.anti_pattern)} | FIX: {_xml_escape(e.verified_fix_pattern)}\n"
        )
        if used + len(line) > budget:
            if not lines:
                # Truncate single highest-ranked entry cleanly so we still return useful guidance within cap
                avail = max(0, budget - 4)
                if avail >= 32:
                    lines.append(line[:avail].rstrip() + "…\n")
                    if included_out is not None:
                        included_out.append(e)
            break
        lines.append(line)
        used += len(line)
        if included_out is not None:
            included_out.append(e)

    if not lines:
        return ""
    out = header + "".join(lines) + footer
    return out[:max_chars]


__all__ = [
    "FailureEvidence",
    "PlaybookEntry",
    "PlaybookRetrievalResult",
    "PlaybookStore",
    "VALID_FAILURE_SOURCES",
    "render_playbooks_prompt_block",
]
