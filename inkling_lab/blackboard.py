"""L0 Unified Shared Working Blackboard for ApexSwarm.

Provides a thread-safe, monotonically versioned, deterministic in-memory
blackboard shared across parallel swarm lanes, tool-swarm retries, and
SwarmManager sessions.

Design invariants:
- Typed slots: invariants, symbols, contracts, bugs, nogoods, failed_tools.
- Deduplication with monotonic versioning (`version` bumps only on real state changes).
- Deterministic, sorted, timestamp-free `render_compact()` output so Zone-4 /
  retry injections remain KV-prefix-cache-friendly and leak zero volatile tokens.
- Clean JSON `snapshot()` / `from_snapshot()` persistence and `to_episodes()`
  hand-off into L1 `MemoryStore`.
"""

from __future__ import annotations

import copy
import hashlib
import json
import re
import threading
from typing import Any, Sequence

VALID_SLOTS: tuple[str, ...] = (
    "invariants",
    "symbols",
    "contracts",
    "bugs",
    "nogoods",
    "failed_tools",
)

_ORACLE_SOURCES: frozenset[str] = frozenset(
    {"deterministic", "deterministic_oracle", "oracle", "pytest", "sandbox", "verifier"}
)
_UNTRUSTED_SOURCES: frozenset[str] = frozenset(
    {"tool_output_untrusted", "external_web_untrusted", "untrusted", "web", "external"}
)


def _collapse_ws(text: Any, max_len: int = 320) -> str:
    s = " ".join(str(text or "").split())
    if len(s) > max_len:
        return s[: max(0, max_len - 3)].rstrip() + "..."
    return s


def _canonical_json(obj: Any) -> str:
    try:
        return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    except TypeError:
        return json.dumps(str(obj), ensure_ascii=False)


def _make_json_safe(obj: Any) -> Any:
    try:
        json.dumps(obj, ensure_ascii=False)
        return copy.deepcopy(obj)
    except TypeError:
        return str(obj)


_HEX_ADDR_RE = re.compile(r"0x[0-9a-fA-F]{6,16}")
_ATTEMPT_SUFFIX_RE = re.compile(r"\s*\(x\d+\)\s*$")


def _normalize_error_fp_text(text: Any) -> str:
    """Normalize error text for fingerprint deduplication (strip hex addresses, whitespace, attempt tags)."""
    s = _HEX_ADDR_RE.sub("0xADDR", str(text or ""))
    s = _ATTEMPT_SUFFIX_RE.sub("", s)
    return " ".join(s.lower().split())


def _format_entry_value(slot: str, value: Any, *, max_item_chars: int = 240) -> str:
    cap = max(48, int(max_item_chars))
    if slot == "failed_tools" and isinstance(value, dict):
        tool = _collapse_ws(value.get("tool_or_lane", "tool"), min(64, cap // 2))
        err = _collapse_ws(value.get("error_summary", ""), cap)
        attempts = int(value.get("attempts", 1) or 1)
        suffix = f" (x{attempts})" if attempts > 1 else ""
        return f"{tool}: {err}{suffix}" if err else f"{tool}{suffix}"
    if slot == "nogoods" and isinstance(value, dict):
        half = max(36, cap // 2)
        case = _collapse_ws(value.get("case", ""), half)
        reason = _collapse_ws(value.get("failure_reason", ""), cap - half + 24)
        return f"{case} => {reason}" if reason else case
    if isinstance(value, dict):
        return _collapse_ws(_canonical_json(value), cap)
    if isinstance(value, (list, tuple)):
        return _collapse_ws(", ".join(_collapse_ws(v, min(80, cap // 2)) for v in value), cap)
    return _collapse_ws(value, cap)


def _derive_episode_trust(source: str, verified: bool) -> tuple[str, str]:
    src = str(source or "").strip().lower()
    if src == "user_explicit":
        return "user_explicit", "user_explicit"
    if not verified or src in _UNTRUSTED_SOURCES:
        return "tool_output_untrusted", ""
    if src in _ORACLE_SOURCES:
        return "verified_oracle", "deterministic_oracle"
    return "assistant_observed", ""


class WorkingBlackboard:
    """Thread-safe L0 shared working blackboard with typed slots and deterministic rendering."""

    VALID_SLOTS = VALID_SLOTS

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._version: int = 0
        self._slots: dict[str, dict[str, dict[str, Any]]] = {s: {} for s in VALID_SLOTS}

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def _validate_slot(self, slot: str) -> str:
        s = str(slot or "").strip()
        if s not in self._slots:
            raise ValueError(f"Invalid blackboard slot {slot!r}; valid slots: {VALID_SLOTS}")
        return s

    def add(
        self,
        slot: str,
        key: str,
        value: Any,
        *,
        source: str = "deterministic",
        verified: bool = True,
        confidence: float = 1.0,
        file_anchors: Sequence[Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Insert or update an entry in a typed slot with deduplication and monotonic versioning."""
        clean_slot = self._validate_slot(slot)
        clean_key = str(key or "").strip()[:160]
        if not clean_key:
            raise ValueError("Blackboard key must be non-empty")

        safe_val = _make_json_safe(value)
        clean_source = str(source or "deterministic").strip()[:64] or "deterministic"
        clean_verified = bool(verified)
        clean_conf = max(0.0, min(1.0, float(confidence)))
        clean_anchors = _make_json_safe(list(file_anchors)) if file_anchors else []
        clean_meta = _make_json_safe(dict(metadata)) if metadata else {}

        val_sig = _canonical_json(safe_val)
        anc_sig = _canonical_json(clean_anchors)
        meta_sig = _canonical_json(clean_meta)

        with self._lock:
            prev = self._slots[clean_slot].get(clean_key)
            if prev is not None:
                same_payload = (
                    _canonical_json(prev.get("value")) == val_sig
                    and prev.get("source") == clean_source
                    and bool(prev.get("verified")) == clean_verified
                    and abs(float(prev.get("confidence", 1.0)) - clean_conf) < 1e-9
                    and _canonical_json(prev.get("file_anchors", [])) == anc_sig
                    and _canonical_json(prev.get("metadata", {})) == meta_sig
                )
                if same_payload:
                    return copy.deepcopy(prev)

            self._version += 1
            entry: dict[str, Any] = {
                "slot": clean_slot,
                "key": clean_key,
                "value": safe_val,
                "source": clean_source,
                "verified": clean_verified,
                "confidence": clean_conf,
                "version": self._version,
                "supersedes": prev["version"] if prev is not None else None,
                "file_anchors": clean_anchors,
                "metadata": clean_meta,
            }
            self._slots[clean_slot][clean_key] = entry
            return copy.deepcopy(entry)

    def record_failed_attempt(
        self,
        tool_or_lane: str,
        error_summary: str,
        fingerprint: str = "",
    ) -> dict[str, Any]:
        """Record a failed tool call or swarm lane attempt into `failed_tools` with dedup + attempt counting."""
        tool_norm = _collapse_ws(tool_or_lane, 80) or "unknown_tool"
        err_norm = _collapse_ws(error_summary, 260) or "unspecified_error"
        fp = _collapse_ws(fingerprint, 64)
        if not fp:
            norm_sig = f"{tool_norm.lower()}|{_normalize_error_fp_text(err_norm)}"
            fp = hashlib.sha256(norm_sig.encode("utf-8", errors="replace")).hexdigest()[:12]
        key = f"{tool_norm}:{fp}"[:160]

        with self._lock:
            prev = self._slots["failed_tools"].get(key)
            attempts = 1
            if prev is not None and isinstance(prev.get("value"), dict):
                attempts = int(prev["value"].get("attempts", 1) or 1) + 1
            payload = {
                "tool_or_lane": tool_norm,
                "error_summary": err_norm,
                "fingerprint": fp,
                "attempts": attempts,
            }
            return self.add(
                "failed_tools",
                key,
                payload,
                source="deterministic",
                verified=True,
                confidence=1.0,
            )

    def record_counterexample(
        self,
        case: str,
        failure_reason: str,
    ) -> dict[str, Any]:
        """Record a verified failing test case / counterexample into `nogoods`."""
        case_norm = _collapse_ws(case, 220) or "counterexample"
        reason_norm = _collapse_ws(failure_reason, 260) or "failed"
        norm_sig = f"{_normalize_error_fp_text(case_norm)}|{_normalize_error_fp_text(reason_norm)}"
        fp = hashlib.sha256(norm_sig.encode("utf-8", errors="replace")).hexdigest()[:12]
        key = f"cx_{fp}"
        return self.add(
            "nogoods",
            key,
            {"case": case_norm, "failure_reason": reason_norm},
            source="deterministic",
            verified=True,
            confidence=1.0,
        )

    def get(self, slot: str, key: str) -> dict[str, Any] | None:
        clean_slot = self._validate_slot(slot)
        with self._lock:
            entry = self._slots[clean_slot].get(str(key).strip())
            return copy.deepcopy(entry) if entry is not None else None

    def list_slot(self, slot: str) -> list[dict[str, Any]]:
        clean_slot = self._validate_slot(slot)
        with self._lock:
            bucket = self._slots[clean_slot]
            return [copy.deepcopy(bucket[k]) for k in sorted(bucket)]

    def remove(self, slot: str, key: str) -> bool:
        clean_slot = self._validate_slot(slot)
        clean_key = str(key).strip()
        with self._lock:
            if clean_key in self._slots[clean_slot]:
                del self._slots[clean_slot][clean_key]
                self._version += 1
                return True
            return False

    def clear(self, slot: str | None = None) -> None:
        with self._lock:
            if slot is None:
                had_any = any(bool(b) for b in self._slots.values())
                for s in VALID_SLOTS:
                    self._slots[s].clear()
                if had_any:
                    self._version += 1
            else:
                clean_slot = self._validate_slot(slot)
                if self._slots[clean_slot]:
                    self._slots[clean_slot].clear()
                    self._version += 1

    def is_empty(self) -> bool:
        with self._lock:
            return not any(self._slots[s] for s in VALID_SLOTS)

    def __len__(self) -> int:
        with self._lock:
            return sum(len(self._slots[s]) for s in VALID_SLOTS)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            per_slot = {s: len(self._slots[s]) for s in VALID_SLOTS}
            return {
                "version": self._version,
                "total_entries": sum(per_slot.values()),
                "slots": per_slot,
            }

    def merge_from(self, other: "WorkingBlackboard") -> int:
        """Merge entries from another blackboard deterministically; returns number of entries merged."""
        snap = other.snapshot()
        merged = 0
        for slot in VALID_SLOTS:
            entries = snap.get("slots", {}).get(slot, {})
            for key in sorted(entries):
                e = entries[key]
                self.add(
                    slot,
                    key,
                    e.get("value"),
                    source=str(e.get("source", "deterministic")),
                    verified=bool(e.get("verified", True)),
                    confidence=float(e.get("confidence", 1.0)),
                    file_anchors=e.get("file_anchors") or [],
                    metadata=e.get("metadata") or {},
                )
                merged += 1
        return merged

    def render_compact(
        self,
        max_chars: int = 1200,
        slots: Sequence[str] | None = None,
        *,
        exclude_text: str | Sequence[str] | None = None,
    ) -> str:
        """Render deterministic, sorted, deduplicated, timestamp-free compact text for Zone-4 / retry injection.

        Supports ultra-terse budgets (e.g., `max_chars=600`), strictly deduplicates repeated
        error fingerprints across slots, and optionally skips entries already verbatim in `exclude_text`.
        """
        budget = max(0, int(max_chars))
        if budget == 0:
            return ""

        if slots is None:
            target_slots = VALID_SLOTS
        else:
            requested = {self._validate_slot(s) for s in slots}
            target_slots = tuple(s for s in VALID_SLOTS if s in requested)

        # Tighten per-entry cap automatically under terse budgets (<= 600 chars)
        per_item_cap = 110 if budget <= 600 else (170 if budget <= 900 else 240)

        excl_corpus = ""
        if isinstance(exclude_text, str):
            excl_corpus = _normalize_error_fp_text(exclude_text)
        elif exclude_text is not None:
            excl_corpus = " ".join(_normalize_error_fp_text(x) for x in exclude_text if x)

        seen_fingerprints: set[str] = set()
        with self._lock:
            sections: list[str] = []
            for slot in target_slots:
                bucket = self._slots[slot]
                if not bucket:
                    continue
                sec_lines = [f"[{slot}]"]
                for key in sorted(bucket):
                    entry = bucket[key]
                    val = entry.get("value")
                    formatted = _format_entry_value(slot, val, max_item_chars=per_item_cap)
                    # Build cross-slot deduplication fingerprints for repeated errors / nogoods / values
                    cand_fps: list[str] = []
                    if slot == "failed_tools" and isinstance(val, dict):
                        explicit_fp = _normalize_error_fp_text(val.get("fingerprint", ""))
                        err_fp = _normalize_error_fp_text(val.get("error_summary", ""))
                        if explicit_fp:
                            cand_fps.append(f"fp:{explicit_fp}")
                        if err_fp:
                            cand_fps.append(f"err:{err_fp}")
                    elif slot == "nogoods" and isinstance(val, dict):
                        err_fp = _normalize_error_fp_text(val.get("failure_reason", ""))
                        case_fp = _normalize_error_fp_text(val.get("case", ""))
                        if case_fp or err_fp:
                            cand_fps.append(f"cx:{case_fp}|{err_fp}")
                        if err_fp and len(err_fp) >= 16:
                            cand_fps.append(f"err:{err_fp}")
                    else:
                        body_fp = _normalize_error_fp_text(formatted)
                        if body_fp:
                            cand_fps.append(f"txt:{body_fp}")
                            if slot == "bugs" and len(body_fp) >= 16:
                                cand_fps.append(f"err:{body_fp}")

                    if any(fp in seen_fingerprints for fp in cand_fps):
                        continue

                    # Skip entries whose core error/value text is already verbatim in `exclude_text`
                    if excl_corpus:
                        core_norm = _normalize_error_fp_text(
                            val.get("error_summary", "")
                            if (slot == "failed_tools" and isinstance(val, dict))
                            else (
                                val.get("failure_reason", "")
                                if (slot == "nogoods" and isinstance(val, dict))
                                else formatted
                            )
                        )
                        if len(core_norm) >= 16 and core_norm in excl_corpus:
                            continue

                    seen_fingerprints.update(cand_fps)
                    tag = "" if entry.get("verified", True) else "[unverified] "
                    if slot in ("failed_tools", "nogoods"):
                        sec_lines.append(f"- {tag}{formatted}")
                    else:
                        sec_lines.append(f"- {tag}{key}: {formatted}")
                if len(sec_lines) > 1:
                    sections.append("\n".join(sec_lines))

        if not sections:
            return ""

        open_tag = "<working_blackboard>"
        close_tag = "</working_blackboard>"
        full = f"{open_tag}\n" + "\n".join(sections) + f"\n{close_tag}"
        if len(full) <= budget:
            return full

        min_wrapper = len(open_tag) + len(close_tag) + 2
        if budget < min_wrapper:
            return full[:budget]

        # Trim cleanly on line boundaries while always preserving closing tag.
        body_lines = ("\n".join(sections)).splitlines()
        out_lines = [open_tag]
        used = len(open_tag)
        tail_reserve = len("\n") + len(close_tag)
        trunc_marker = "- ..."
        for ln in body_lines:
            needed = 1 + len(ln)
            if used + needed + tail_reserve <= budget:
                out_lines.append(ln)
                used += needed
            else:
                if used + 1 + len(trunc_marker) + tail_reserve <= budget:
                    out_lines.append(trunc_marker)
                break
        out_lines.append(close_tag)
        return "\n".join(out_lines)

    def snapshot(self) -> dict[str, Any]:
        """Serialize full blackboard state into a deterministic JSON-compatible dict."""
        with self._lock:
            return {
                "schema_version": 1,
                "version": self._version,
                "slots": {
                    slot: {k: copy.deepcopy(self._slots[slot][k]) for k in sorted(self._slots[slot])}
                    for slot in VALID_SLOTS
                },
            }

    @classmethod
    def from_snapshot(cls, data: dict[str, Any] | None) -> "WorkingBlackboard":
        """Reconstruct a WorkingBlackboard from a snapshot dict (gracefully handles empty/None)."""
        bb = cls()
        if not isinstance(data, dict):
            return bb
        raw_slots = data.get("slots")
        max_ver = 0
        if isinstance(raw_slots, dict):
            for slot in VALID_SLOTS:
                bucket = raw_slots.get(slot)
                if not isinstance(bucket, dict):
                    continue
                for key in sorted(bucket):
                    raw_entry = bucket[key]
                    if not isinstance(raw_entry, dict):
                        continue
                    clean_key = str(raw_entry.get("key") or key).strip()[:160]
                    if not clean_key:
                        continue
                    ver = int(raw_entry.get("version", 0) or 0)
                    max_ver = max(max_ver, ver)
                    bb._slots[slot][clean_key] = {
                        "slot": slot,
                        "key": clean_key,
                        "value": _make_json_safe(raw_entry.get("value")),
                        "source": str(raw_entry.get("source", "deterministic") or "deterministic")[:64],
                        "verified": bool(raw_entry.get("verified", True)),
                        "confidence": max(0.0, min(1.0, float(raw_entry.get("confidence", 1.0)))),
                        "version": ver,
                        "supersedes": raw_entry.get("supersedes"),
                        "file_anchors": _make_json_safe(raw_entry.get("file_anchors") or []),
                        "metadata": _make_json_safe(raw_entry.get("metadata") or {}),
                    }
        stored_ver = int(data.get("version", 0) or 0)
        bb._version = max(stored_ver, max_ver)
        return bb

    def to_episodes(
        self,
        namespace: str,
        session_id: str | None = None,
        swarm_id: str | None = None,
        *,
        verified_only: bool = True,
        git_sha: str = "",
    ) -> list[dict[str, Any]]:
        """Export L0 findings as episode payloads ready for L1 `MemoryStore.store_episode()`."""
        ns = str(namespace or "default").strip() or "default"
        sess = str(session_id or "").strip()
        sw = str(swarm_id or "").strip()
        sha = str(git_sha or "").strip()

        episodes: list[dict[str, Any]] = []
        with self._lock:
            for slot in VALID_SLOTS:
                bucket = self._slots[slot]
                for key in sorted(bucket):
                    entry = bucket[key]
                    verified = bool(entry.get("verified", False))
                    if verified_only and not verified:
                        continue
                    source = str(entry.get("source", "deterministic"))
                    trust_level, verified_by = _derive_episode_trust(source, verified)
                    formatted = _format_entry_value(slot, entry.get("value"))
                    if slot in ("failed_tools", "nogoods"):
                        content = f"[blackboard:{slot}] {formatted}"
                    else:
                        content = f"[blackboard:{slot}] {key}: {formatted}"
                    episodes.append(
                        {
                            "namespace": ns,
                            "session_id": sess,
                            "swarm_id": sw,
                            "kind": f"blackboard_{slot}",
                            "content_verbatim": content,
                            "git_sha": sha,
                            "file_anchors": copy.deepcopy(entry.get("file_anchors") or []),
                            "trust_level": trust_level,
                            "verified_by": verified_by,
                        }
                    )
        return episodes


__all__ = [
    "VALID_SLOTS",
    "WorkingBlackboard",
]


_HTTP_ERR_RE = re.compile(
    r'(?:"(?:status|status_code|code)"\s*:\s*(4\d\d|5\d\d)|\bHTTP\s+(4\d\d|5\d\d)\b)',
    re.I,
)
_RC_ERR_RE = re.compile(
    r'(?:<returncode>\s*([1-9]\d*)\s*</returncode>|\b(?:exit(?:\s+code|\s+status)?|returncode)\s*[:=]\s*([1-9]\d*)\b)',
    re.I,
)
_TRACEBACK_ERR_RE = re.compile(
    r'(?:Traceback \(most recent call last\)|\b(?:AssertionError|TypeError|ValueError|KeyError|AttributeError|SyntaxError|RuntimeError|PermissionError|FileNotFoundError)\b)',
)


def compact_messages_for_critic(
    messages: list[dict[str, Any]],
    *,
    keep_last_reasoning: int = 0,
    max_tool_chars: int = 0,
) -> list[dict[str, Any]]:
    """Return a critic-only compacted copy of messages without mutating Tier-0 messages.

    Stripping older assistant `reasoning_content`/`reasoning` blocks strictly inside critic/audit
    payloads preserves 100% byte-identical Tier-0 KV prefix caching while preventing smaller-context
    critics from overflowing on 50-80 turn trajectories.
    """
    if not messages:
        return []
    assistant_idxs = [
        i for i, m in enumerate(messages)
        if isinstance(m, dict) and m.get("role") == "assistant"
        and (m.get("reasoning_content") or m.get("reasoning"))
    ]
    keep_set = set(assistant_idxs[-keep_last_reasoning:]) if keep_last_reasoning > 0 else set()
    out: list[dict[str, Any]] = []
    for i, m in enumerate(messages):
        if not isinstance(m, dict):
            out.append(m)
            continue
        mc = dict(m)
        if i not in keep_set and mc.get("role") == "assistant":
            mc.pop("reasoning_content", None)
            mc.pop("reasoning", None)
        if max_tool_chars > 0 and mc.get("role") == "tool" and isinstance(mc.get("content"), str):
            raw_c = mc["content"]
            if len(raw_c) > max_tool_chars:
                head = max_tool_chars // 2
                tail = max_tool_chars - head
                mc["content"] = raw_c[:head] + "\n...[compacted for critic]...\n" + raw_c[-tail:]
        out.append(mc)
    return out


def harvest_tool_errors_from_messages(
    messages: list[dict[str, Any]],
    bb: "WorkingBlackboard",
    *,
    max_items: int = 6,
) -> int:
    """Passively harvest 0ms intra-session L0 failure signals from prior tool outputs into blackboard.

    Captures non-zero return codes, Python/Node tracebacks, and HTTP 4xx/5xx JSON API errors
    strictly from the current session transcript (empty on turn 0; zero cross-task leakage).
    """
    if not messages:
        return 0
    added = 0
    for idx, m in enumerate(messages):
        if added >= max_items:
            break
        if not isinstance(m, dict) or m.get("role") != "tool":
            continue
        raw = m.get("content")
        if not isinstance(raw, str) or not raw.strip():
            continue
        tname = str(m.get("name") or "tool").strip() or "tool"
        err_kind = ""
        m_http = _HTTP_ERR_RE.search(raw)
        m_rc = _RC_ERR_RE.search(raw)
        if m_http:
            code = m_http.group(1) or m_http.group(2)
            err_kind = f"HTTP {code}"
        elif m_rc:
            rc = m_rc.group(1) or m_rc.group(2)
            err_kind = f"rc={rc}"
        elif _TRACEBACK_ERR_RE.search(raw):
            err_kind = "runtime_error"
        else:
            # Check compact JSON error payload {"error": "..."} or {"ok": false}
            st = raw.lstrip()
            if st.startswith("{") and len(st) <= 8000:
                try:
                    obj = json.loads(st)
                    if isinstance(obj, dict) and (obj.get("error") or obj.get("ok") is False or obj.get("success") is False):
                        err_kind = "api_error"
                except Exception:
                    pass
        if not err_kind:
            continue
        # Extract the most informative error line
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        snippet = ""
        for ln in reversed(lines):
            if any(tok in ln for tok in ("Error", "Exception", "error", "status", "FAIL", "denied", "invalid", "40", "50")):
                snippet = ln
                break
        if not snippet and lines:
            snippet = lines[-1]
        summary = _collapse_ws(f"{err_kind}: {snippet}", max_len=180)
        bb.record_failed_attempt(
            tool_or_lane=tname,
            error_summary=summary,
        )
        added += 1
    return added
