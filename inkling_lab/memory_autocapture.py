"""Zero-LLM (<1 ms) Natural-Language Memory Auto-Capture & Human Card Formatting.

Silently detects high-signal, user-explicit standing preferences, project facts,
and corrections from Spanish and English user messages without invoking any LLM:
- High-precision start-anchored intent patterns (zero triggers on normal questions,
  chatter, code dumps, or assistant prose).
- Anti-parrot safe: strips fenced code blocks, scrubs secrets/PII, rejects `<8`-char
  fragments, caps at `<=220` chars, and deduplicates cleanly (`Jaccard >= 0.80`).
- Corrections automatically search active `user_explicit` facts by lexical + bilingual
  overlap (`>= 0.25`) and call `supersede_fact(..., carry_unchanged=True)`.
- Plain-language `format_human_memories()` transforms internal facts/playbooks into
  jargon-free cards for Web UI and native macOS SwiftUI views.
"""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from .memory_bilingual import bilingual_concept_score, strip_diacritics
from .memory_store import (
    _jaccard_similarity,
    _strip_code_fences_and_dumps,
    _token_set_for_jaccard,
    scrub_secrets,
)

MIN_AUTOCAPTURE_CHARS: int = 8
MAX_AUTOCAPTURE_CHARS: int = 220
MAX_CAPTURES_PER_TURN: int = 3
DEDUP_JACCARD_THRESHOLD: float = 0.80
SUPERSEDE_OVERLAP_THRESHOLD: float = 0.25

_FENCE_BLOCK_RE = re.compile(r"```.*?```", re.DOTALL)
_REDACTED_TAG_RE = re.compile(r"\[REDACTED:[A-Z0-9_]+\]")
_URL_PROTECT_RE = re.compile(r"https?://\S+", re.IGNORECASE)
_POLITE_PREFIX_RE = re.compile(
    r"^(?:(?:por\s+favor|please|oye|hey|mira|fyi|btw|ah|bueno|ok|okay|vale)\s*[,:-]?\s+)+",
    re.IGNORECASE,
)
_QUESTION_LEAD_RE = re.compile(
    r"^(?:"
    r"what|how|why|where|when|who|which|whose|"
    r"can\s+you|could\s+you|would\s+you|will\s+you|do\s+you|did\s+you|does|should|is\s+it|are\s+you|is\s+there|"
    r"que|como|por\s+que|donde|cuando|quien|cual|puedes|podrias|deberiamos|sabes|hay|es\s+cierto"
    r")\b",
    re.IGNORECASE,
)

# 1:1 ASCII fold table preserving exact character offsets into original text
_FOLD_1TO1_TABLE = str.maketrans(
    {
        "\u00e1": "a", "\u00e0": "a", "\u00e4": "a", "\u00e2": "a", "\u00e3": "a",
        "\u00e9": "e", "\u00e8": "e", "\u00eb": "e", "\u00ea": "e",
        "\u00ed": "i", "\u00ec": "i", "\u00ef": "i", "\u00ee": "i",
        "\u00f3": "o", "\u00f2": "o", "\u00f6": "o", "\u00f4": "o", "\u00f5": "o",
        "\u00fa": "u", "\u00f9": "u", "\u00fc": "u", "\u00fb": "u",
        "\u00f1": "n", "\u00e7": "c",
        "\u00c1": "A", "\u00c0": "A", "\u00c4": "A", "\u00c2": "A", "\u00c3": "A",
        "\u00c9": "E", "\u00c8": "E", "\u00cb": "E", "\u00ca": "E",
        "\u00cd": "I", "\u00cc": "I", "\u00cf": "I", "\u00ce": "I",
        "\u00d3": "O", "\u00d2": "O", "\u00d6": "O", "\u00d4": "O", "\u00d5": "O",
        "\u00da": "U", "\u00d9": "U", "\u00dc": "U", "\u00db": "U",
        "\u00d1": "N", "\u00c7": "C",
    }
)

# Correction patterns (checked FIRST -> action="supersede")
_CORRECTION_SWAP_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Spanish: "ya no es X, ahora es Y" / "ya no usamos X, ahora usamos Y"
    re.compile(
        r"^ya\s+no\s+(?:es|son|usamos|utilizamos|se\s+usa)\s+(.+?)"
        r"(?:\s*[,;]\s*|\s+)(?:ahora\s+(?:es|son|usamos|utilizamos|se\s+usa)|sino\s+(?:que\s+es\s+)?)\s*(.+)$",
        re.IGNORECASE,
    ),
    # Spanish: "en vez de X, usa Y" / "en lugar de X, usamos Y"
    re.compile(
        r"^en\s+(?:vez|lugar)\s+de\s+(.+?)\s*,\s*(?:usa|usemos|usamos|utiliza|pon|es|son)\s+(.+)$",
        re.IGNORECASE,
    ),
    # English: "instead of X, use Y"
    re.compile(
        r"^instead\s+of\s+(.+?)\s*,\s*(?:use|we\s+use|let'?s\s+use|switch\s+to|it\s+is|it'?s)\s+(.+)$",
        re.IGNORECASE,
    ),
    # English: "no longer X, now it is Y" / "it's no longer X, now Y"
    re.compile(
        r"^(?:it'?s\s+|it\s+is\s+|we\s+are\s+)?no\s+longer\s+(.+?)"
        r"(?:\s*[,;]\s*|\s+)(?:now\s+(?:it'?s|it\s+is|we\s+use)|it'?s\s+now|it\s+is\s+now)\s+(.+)$",
        re.IGNORECASE,
    ),
)

_CORRECTION_DIRECT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^no\s*,\s*en\s+realidad\b[,:\s]+(.+)$", re.IGNORECASE),
    re.compile(r"^corrige\s*[:,-]\s*(.+)$", re.IGNORECASE),
    re.compile(r"^correccion\s*[:,-]\s*(.+)$", re.IGNORECASE),
    re.compile(r"^correction\s*[:,-]\s*(.+)$", re.IGNORECASE),
    re.compile(r"^(?:no\s*,\s*)?actually\s*,\s*((?:it\s+is|it'?s|we\s+use|we'?re\s+using|the\s+.+?)\b.+)$", re.IGNORECASE),
    re.compile(r"^(?:no\s*,\s*)?actually\s+(it\s+is\b.+|it'?s\b.+|we\s+use\b.+)$", re.IGNORECASE),
)

# Standing preference / instruction patterns (-> kind="instruction", category="preference", action="store")
_PREFERENCE_STRIP_PREFIX_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"^a\s+partir\s+de\s+ahora\b[,:\s]+(.+)$", re.IGNORECASE),
    re.compile(r"^de\s+ahora\s+en\s+adelante\b[,:\s]+(.+)$", re.IGNORECASE),
    re.compile(r"^from\s+now\s+on\b[,:\s]+(.+)$", re.IGNORECASE),
)

_PREFERENCE_KEEP_FULL_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Spanish standing directives
    re.compile(r"^(?:responde|contesta|escribe|hablame|explica)\s+siempre\b.+$", re.IGNORECASE),
    re.compile(r"^(?:usa|utiliza|incluye|formatea|devuelve)\s+siempre\b.+$", re.IGNORECASE),
    re.compile(r"^siempre\s+(?:responde|contesta|escribe|usa|utiliza|incluye|devuelve|formatea)\b.+$", re.IGNORECASE),
    re.compile(r"^(?:nunca|jamas)\s+(?:uses|utilices|incluyas|pongas|respondas|escribas|menciones|agregues)\b.+$", re.IGNORECASE),
    re.compile(r"^no\s+(?:uses|utilices)\b.+$", re.IGNORECASE),
    re.compile(r"^prefiero\s+que\b.+$", re.IGNORECASE),
    re.compile(r"^prefiero\s+.+?\s+(?:sobre|antes\s+que|en\s+vez\s+de)\s+.+$", re.IGNORECASE),
    # English standing directives
    re.compile(r"^always\s+(?:respond|reply|answer|write|use|include|format|return|output|keep)\b.+$", re.IGNORECASE),
    re.compile(r"^(?:respond|reply|answer|write|use)\s+always\b.+$", re.IGNORECASE),
    re.compile(r"^never\s+(?:use|include|write|respond|output|mention|add|commit)\b.+$", re.IGNORECASE),
    re.compile(r"^(?:i\s+)?prefer\s+.+?\s+over\s+.+$", re.IGNORECASE),
    re.compile(r"^i\s+prefer\s+(?:that\s+you|responses|answers|concise|short|bullet|spanish|english)\b.+$", re.IGNORECASE),
)

# Explicit facts (-> kind="fact", category="project_fact", action="store")
_EXPLICIT_FACT_PATTERNS: tuple[re.Pattern[str], ...] = (
    # Spanish
    re.compile(r"^recuerda(?:\s+siempre)?\s+que\b[,:\s]+(.+)$", re.IGNORECASE),
    re.compile(r"^recuerda\s*[:,-]\s*(.+)$", re.IGNORECASE),
    re.compile(r"^ten\s+en\s+cuenta\s+que\b[,:\s]+(.+)$", re.IGNORECASE),
    re.compile(r"^no\s+olvides\s+que\b[,:\s]+(.+)$", re.IGNORECASE),
    re.compile(r"^apunta(?:\s+esto)?\s*(?:que\b[,:\s]*|[:,-]\s*)(.+)$", re.IGNORECASE),
    re.compile(r"^guarda(?:\s+esto)?\s*(?:que\b[,:\s]*|[:,-]\s*)(.+)$", re.IGNORECASE),
    # English
    re.compile(r"^remember(?:\s+always)?\s+that\b[,:\s]+(.+)$", re.IGNORECASE),
    re.compile(r"^remember\s*[:,-]\s*(.+)$", re.IGNORECASE),
    re.compile(r"^keep\s+in\s+mind\s+that\b[,:\s]+(.+)$", re.IGNORECASE),
    re.compile(r"^keep\s+in\s+mind\s*[:,-]\s*(.+)$", re.IGNORECASE),
    re.compile(r"^note\s+that\b[,:\s]+(.+)$", re.IGNORECASE),
    re.compile(r"^don'?t\s+forget\s+that\b[,:\s]+(.+)$", re.IGNORECASE),
)

_OVERLAP_STOPWORDS: frozenset[str] = frozenset(
    {
        "the", "and", "for", "with", "that", "this", "from", "are", "was", "were", "use", "using",
        "not", "now", "instead", "always", "never", "prefer", "over", "actually", "note", "remember",
        "los", "las", "del", "una", "uno", "unos", "unas", "para", "con", "por", "que", "como",
        "pero", "mas", "sin", "sobre", "entre", "esta", "este", "estos", "estas", "ahora", "antes",
        "siempre", "nunca", "usa", "usar", "usamos", "vez", "lugar", "realidad", "solo", "ser",
    }
)


def _fold_1to1(text: str) -> str:
    return text.translate(_FOLD_1TO1_TABLE)


def _split_candidate_clauses(text: str) -> list[str]:
    """Split user text into sentence/line clauses without breaking decimals, filenames, or URLs."""
    no_fences = _FENCE_BLOCK_RE.sub("\n", str(text or ""))
    clauses: list[str] = []
    for raw_line in no_fences.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        # Skip markdown quotes or raw code/log lines
        if line.startswith((">", "Traceback", "File \"", "def ", "class ", "import ", "from ", "SELECT ")):
            continue
        # Strip leading markdown list bullet
        line = re.sub(r"^(?:[-*\u2022]|\d+[.)])\s+", "", line).strip()
        if not line:
            continue

        # Protect URLs from sentence splitting on `.`
        url_holders: list[str] = []

        def _stash_url(m: re.Match[str]) -> str:
            idx = len(url_holders)
            url_holders.append(m.group(0))
            return f"__URL{idx}__"

        masked = _URL_PROTECT_RE.sub(_stash_url, line)
        # Split on sentence punctuation followed by whitespace (avoiding abbreviations/decimals like 3.5 or v1.2)
        parts = re.split(r"(?<=[.!?])\s+(?=[A-Z\u00c1\u00c9\u00cd\u00d3\u00da\u00d1\u00bf\u00a1a-z])", masked)
        for p in parts:
            restored = p
            for idx, u in enumerate(url_holders):
                restored = restored.replace(f"__URL{idx}__", u)
            cleaned = restored.strip()
            if cleaned:
                clauses.append(cleaned)
    return clauses


def _strip_polite_prefix(clause: str) -> str:
    folded = _fold_1to1(clause)
    m = _POLITE_PREFIX_RE.match(folded)
    if not m:
        return clause
    return clause[m.end() :].strip()


def _sanitize_captured_text(raw: str) -> str:
    cleaned = _strip_code_fences_and_dumps(str(raw or ""))
    cleaned, _ = scrub_secrets(cleaned)
    cleaned = " ".join(cleaned.split()).strip(" \t\r\n\"'`:-;")
    if not cleaned:
        return ""
    # Reject payloads that are almost entirely redacted secret placeholders
    without_redactions = _REDACTED_TAG_RE.sub("", cleaned).strip(" \t.,:;!?-_/")
    if len(without_redactions) < MIN_AUTOCAPTURE_CHARS:
        return ""
    if len(cleaned) < MIN_AUTOCAPTURE_CHARS:
        return ""
    if len(cleaned) > MAX_AUTOCAPTURE_CHARS:
        cleaned = cleaned[: MAX_AUTOCAPTURE_CHARS - 3].rstrip() + "..."
    return _capitalize_first(cleaned)


def _capitalize_first(text: str) -> str:
    if not text or text.startswith("[REDACTED:"):
        return text
    return text[0].upper() + text[1:] if text[0].islower() else text


def extract_user_memory_candidates(user_text: str) -> list[dict[str, Any]]:
    """Extract high-precision ES+EN user memory directives with `<1 ms` latency and zero LLM calls.

    Returns a deduplicated list of dicts:
        `{"kind": "instruction"|"fact"|"correction", "category": str, "action": "store"|"supersede", "text": str, ...}`
    """
    if not user_text or not isinstance(user_text, str):
        return []

    clauses = _split_candidate_clauses(user_text)
    if not clauses:
        return []

    candidates: list[dict[str, Any]] = []
    seen_norm: set[str] = set()
    seen_tok_sets: list[frozenset[str]] = []

    for raw_clause in clauses:
        if len(candidates) >= MAX_CAPTURES_PER_TURN:
            break
        # Strict question guard: never capture interrogative sentences
        if "?" in raw_clause or "\u00bf" in raw_clause:
            continue

        clause = _strip_polite_prefix(raw_clause)
        if not clause:
            continue
        folded = _fold_1to1(clause)
        if _QUESTION_LEAD_RE.match(folded):
            continue

        matched_kind = ""
        matched_category = ""
        matched_action = "store"
        extracted = ""
        old_term = ""

        # 1. Corrections (highest priority -> action="supersede")
        for pat in _CORRECTION_SWAP_PATTERNS:
            m = pat.match(folded)
            if m:
                old_raw = clause[m.start(1) : m.end(1)].strip(" \t.,;:\"'")
                new_raw = clause[m.start(2) : m.end(2)].strip(" \t.,;:\"'")
                if old_raw and new_raw:
                    old_term = old_raw
                    # Format with `instead of` so `supersede_fact(carry_unchanged=True)` strips stale terms
                    extracted = f"{new_raw} (instead of {old_raw})"
                    matched_kind = "correction"
                    matched_category = "project_fact"
                    matched_action = "supersede"
                break

        if not matched_kind:
            for pat in _CORRECTION_DIRECT_PATTERNS:
                m = pat.match(folded)
                if m:
                    extracted = clause[m.start(1) : m.end(1)].strip()
                    matched_kind = "correction"
                    matched_category = "project_fact"
                    matched_action = "supersede"
                    break

        # 2. Standing preferences / instructions
        if not matched_kind:
            for pat in _PREFERENCE_STRIP_PREFIX_PATTERNS:
                m = pat.match(folded)
                if m:
                    extracted = clause[m.start(1) : m.end(1)].strip()
                    matched_kind = "instruction"
                    matched_category = "preference"
                    matched_action = "store"
                    break

        if not matched_kind:
            for pat in _PREFERENCE_KEEP_FULL_PATTERNS:
                m = pat.match(folded)
                if m:
                    extracted = clause.strip()
                    matched_kind = "instruction"
                    matched_category = "preference"
                    matched_action = "store"
                    break

        # 3. Explicit facts
        if not matched_kind:
            for pat in _EXPLICIT_FACT_PATTERNS:
                m = pat.match(folded)
                if m:
                    extracted = clause[m.start(1) : m.end(1)].strip()
                    matched_kind = "fact"
                    matched_category = "project_fact"
                    matched_action = "store"
                    break

        if not matched_kind or not extracted:
            continue

        clean_text = _sanitize_captured_text(extracted)
        if not clean_text:
            continue

        norm_key = strip_diacritics(clean_text).lower().strip(" .!;,")
        if norm_key in seen_norm:
            continue
        toks = _token_set_for_jaccard(clean_text)
        if toks and any(_jaccard_similarity(toks, prev) >= DEDUP_JACCARD_THRESHOLD for prev in seen_tok_sets):
            continue

        seen_norm.add(norm_key)
        seen_tok_sets.append(toks)
        item: dict[str, Any] = {
            "kind": matched_kind,
            "category": matched_category,
            "action": matched_action,
            "text": clean_text,
        }
        if old_term:
            old_clean, _ = scrub_secrets(old_term)
            if old_clean and not _REDACTED_TAG_RE.search(old_clean):
                item["old_term"] = old_clean.strip()
        candidates.append(item)

    return candidates


def _content_tokens(text: str) -> set[str]:
    folded = strip_diacritics(str(text or "")).lower()
    raw = re.findall(r"[a-z0-9][a-z0-9_.-]{1,}", folded)
    return {t for t in raw if len(t) >= 2 and t not in _OVERLAP_STOPWORDS}


def _supersede_match_score(candidate: Mapping[str, Any], fact_claim: str) -> float:
    cand_text = str(candidate.get("text") or "")
    old_term = str(candidate.get("old_term") or "").strip()
    fact_folded = strip_diacritics(fact_claim).lower()

    best = 0.0
    if old_term:
        old_folded = strip_diacritics(old_term).lower()
        if old_folded and len(old_folded) >= 2 and old_folded in fact_folded:
            best = max(best, 0.75)

    c_toks = _content_tokens(cand_text)
    f_toks = _content_tokens(fact_claim)
    if c_toks and f_toks:
        inter = len(c_toks & f_toks)
        if inter > 0:
            jac = inter / float(len(c_toks | f_toks))
            ov = inter / float(min(len(c_toks), len(f_toks)))
            best = max(best, 0.5 * jac + 0.5 * ov)

    bi = bilingual_concept_score(cand_text, fact_claim)
    if bi > 0.0:
        best = max(best, bi)
    return round(best, 6)


def apply_autocapture(
    store: Any,
    namespace: str,
    user_text: str,
    *,
    session_id: str = "",
) -> list[dict[str, Any]]:
    """Run zero-LLM auto-capture against `store` (`MemoryStore` or `EncryptedMemoryStore`).

    - Corrections (`action="supersede"`) search active `user_explicit` facts for highest
      lexical/bilingual overlap (`>= 0.25`) and call `store.supersede_fact(..., carry_unchanged=True)`.
    - Preferences & facts deduplicate against active facts (`Jaccard >= 0.80` -> skip)
      and call `store.store_fact(..., trust_level="user_explicit", verified_by="user_explicit")`.
    - Returns list of `{"id", "text", "category", "action": "saved"|"updated"}` for UI undo chips.
    """
    _ = session_id  # reserved for caller telemetry consistency
    candidates = extract_user_memory_candidates(user_text)
    if not candidates:
        return []

    active_facts = list(store.list_facts(namespace, active_only=True, include_stale=False, limit=200))
    user_facts = [f for f in active_facts if str(f.get("trust_level") or "") == "user_explicit"]

    def _is_duplicate_of_active(text: str) -> bool:
        norm_new = strip_diacritics(text).lower().strip(" .!;,")
        new_toks = _token_set_for_jaccard(text)
        for existing in active_facts:
            ex_claim = str(existing.get("claim") or "")
            if strip_diacritics(ex_claim).lower().strip(" .!;,") == norm_new:
                return True
            if new_toks and _jaccard_similarity(new_toks, _token_set_for_jaccard(ex_claim)) >= DEDUP_JACCARD_THRESHOLD:
                return True
        return False

    results: list[dict[str, Any]] = []
    for cand in candidates:
        cand_text = str(cand["text"])
        cand_cat = str(cand.get("category") or "project_fact")
        cand_action = str(cand.get("action") or "store")

        if cand_action == "supersede" and user_facts:
            best_fact: dict[str, Any] | None = None
            best_score = 0.0
            for uf in user_facts:
                sc = _supersede_match_score(cand, str(uf.get("claim") or ""))
                if sc > best_score:
                    best_score = sc
                    best_fact = uf
            if best_fact is not None and best_score >= SUPERSEDE_OVERLAP_THRESHOLD:
                updated = store.supersede_fact(
                    str(best_fact["id"]),
                    cand_text,
                    category=str(best_fact.get("category") or cand_cat),
                    trust_level="user_explicit",
                    verified_by="user_explicit",
                    carry_unchanged=True,
                )
                old_id = str(best_fact["id"])
                active_facts = [f for f in active_facts if str(f.get("id")) != old_id]
                user_facts = [f for f in user_facts if str(f.get("id")) != old_id]
                active_facts.append(updated)
                user_facts.append(updated)
                results.append(
                    {
                        "id": str(updated["id"]),
                        "text": str(updated["claim"]),
                        "category": str(updated["category"]),
                        "action": "updated",
                    }
                )
                continue

        if _is_duplicate_of_active(cand_text):
            continue

        stored = store.store_fact(
            namespace,
            cand_text,
            category=cand_cat,
            trust_level="user_explicit",
            verified_by="user_explicit",
        )
        active_facts.append(stored)
        user_facts.append(stored)
        results.append(
            {
                "id": str(stored["id"]),
                "text": str(stored["claim"]),
                "category": str(stored["category"]),
                "action": "saved",
            }
        )

    return results


_CATEGORY_HUMAN_LABELS: dict[str, str] = {
    "project_instructions": "Instructions",
    "instructions": "Instructions",
    "instruction": "Instructions",
    "preference": "Preference",
    "style": "Preference",
    "project_note": "Note",
    "note": "Note",
    "project_fact": "Project Fact",
    "fact": "Project Fact",
    "spec": "Specification",
    "general": "Project Fact",
}


def format_human_memories(
    facts: Sequence[Mapping[str, Any]],
    playbooks: Sequence[Mapping[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Map internal facts and optional active playbooks to jargon-free human UI cards.

    Each card contains: `{id, text, kind_label, category, fresh, created_at}` (plus `item_type`).
    Active `project_instructions` cards appear first, followed by newest items descending.
    """
    cards: list[dict[str, Any]] = []

    for row in facts or ():
        if not isinstance(row, Mapping):
            continue
        if row.get("valid_to") is not None:
            continue
        fid = str(row.get("id") or "").strip()
        text = str(row.get("claim") or row.get("text") or "").strip()
        if not fid or not text:
            continue
        cat = str(row.get("category") or "general").strip().lower() or "general"
        label = _CATEGORY_HUMAN_LABELS.get(cat, "Project Fact")
        is_stale = bool(row.get("stale_flag") or row.get("stale"))
        ts = float(row.get("observed_at") or row.get("created_at") or 0.0)
        cards.append(
            {
                "id": fid,
                "text": text,
                "kind_label": label,
                "category": cat,
                "fresh": not is_stale,
                "created_at": ts,
                "item_type": "fact",
            }
        )

    for row in playbooks or ():
        if not isinstance(row, Mapping):
            continue
        status = str(row.get("status") or "active").strip().lower()
        if status != "active":
            continue
        pid = str(row.get("id") or "").strip()
        text = str(row.get("rule_text") or row.get("text") or "").strip()
        if not pid or not text:
            continue
        scope = str(row.get("scope_pattern") or "*").strip()
        is_stale = bool(row.get("stale_flag") or row.get("stale"))
        ts = float(row.get("updated_at") or row.get("created_at") or 0.0)
        cards.append(
            {
                "id": pid,
                "text": text,
                "kind_label": "Learned Rule",
                "category": scope,
                "fresh": not is_stale,
                "created_at": ts,
                "item_type": "playbook",
            }
        )

    cards.sort(
        key=lambda c: (
            0 if c["category"] in ("project_instructions", "instructions") else 1,
            -float(c["created_at"]),
            str(c["id"]),
        )
    )
    return cards


__all__ = [
    "DEDUP_JACCARD_THRESHOLD",
    "MAX_AUTOCAPTURE_CHARS",
    "MAX_CAPTURES_PER_TURN",
    "MIN_AUTOCAPTURE_CHARS",
    "SUPERSEDE_OVERLAP_THRESHOLD",
    "apply_autocapture",
    "extract_user_memory_candidates",
    "format_human_memories",
]
