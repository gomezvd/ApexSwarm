"""General-purpose Long-Context Surgical Audit & Evidence-Grounded Swarm Engine.

Designed for 12K-100K+ token multi-file repository audits, specification cross-checks,
log investigations, and needle-in-a-haystack multi-hop tracing without hardcoding to
any specific domain or benchmark task.

Core capabilities:
  1. Long-Context Classification & Zero-Loss Input Guard:
     - `estimate_prompt_tokens`, `detect_long_context_audit`, `compute_kv_safe_lane_budget`
     - `filter_compactable_history_indices`, `guard_messages_no_lossy_active_compaction`
  2. Deterministic Structural Index & Multi-Hop Relevance Slicer:
     - `parse_context_segments`, `build_context_index`, `slice_relevant_segments_for_specialist`
     - Unlocks cross-family specialist verification even when raw prompts exceed
       `APEX_SPECIALIST_MAX_CONTEXT` by delivering verbatim 1-2 hop dependency slices.
  3. Programmatic Evidence Grounding, Sandbox Probe & Anti-Red-Herring Synthesis:
     - `verify_candidate_claims_against_context`, `run_context_verification_probe`
     - `rank_long_context_candidates`, `build_evidence_grounded_synthesis_prompt`
     - `run_long_context_audit_swarm` (clean async orchestrator with monotonic grounding guard)
"""

from __future__ import annotations

import ast
import asyncio
from collections import Counter, defaultdict, deque
from dataclasses import asdict, dataclass, field
import json
import math
import os
from pathlib import Path
import re
import sys
from typing import Any, Awaitable, Callable, Mapping, Sequence

_SCRIPTS_DIR = str(Path(__file__).resolve().parent)
if _SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, _SCRIPTS_DIR)

try:
    import apex_sandbox
except Exception:  # pragma: no cover - optional in isolated environments
    apex_sandbox = None  # type: ignore[assignment]

try:
    from apex_utils import extract_json_object as _ext_extract_json_object
except Exception:  # pragma: no cover
    _ext_extract_json_object = None

try:
    import apex_verify_guards
except Exception:  # pragma: no cover
    apex_verify_guards = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Environment / Feature Toggles
# ---------------------------------------------------------------------------

def is_longctx_swarm_enabled() -> bool:
    """Return True unless explicitly disabled via `APEX_LONGCTX_SWARM=0`."""
    raw = os.environ.get("APEX_LONGCTX_SWARM", "1").strip().lower()
    return raw not in ("0", "false", "no", "off")


# ---------------------------------------------------------------------------
# Generic Text / JSON / Token Helpers
# ---------------------------------------------------------------------------

_CODE_EXTS = frozenset({
    ".py", ".js", ".mjs", ".cjs", ".ts", ".tsx", ".jsx", ".go", ".rs", ".java",
    ".kt", ".swift", ".c", ".cc", ".cpp", ".h", ".hpp", ".cs", ".rb", ".php",
    ".sql", ".sh", ".bash", ".zsh", ".yaml", ".yml", ".toml", ".json", ".ini",
    ".cfg", ".conf", ".env", ".xml", ".html", ".css", ".md", ".txt", ".log", ".csv",
})

_CODE_EXT_PATTERN = (
    r"(?:py|js|mjs|cjs|ts|tsx|jsx|go|rs|java|kt|swift|c|cc|cpp|h|hpp|cs|rb|php|"
    r"sql|sh|yaml|yml|toml|json|ini|cfg|conf|xml|html|css|md|txt|log|csv)"
)

_FILENAME_MENTION_RE = re.compile(
    rf"(?<![A-Za-z0-9_./-])([A-Za-z0-9_.-]+(?:/[A-Za-z0-9_.-]+)*\.{_CODE_EXT_PATTERN})\b"
)

_STOPWORDS = frozenset({
    "the", "and", "for", "that", "this", "with", "from", "into", "have", "has",
    "are", "was", "were", "will", "not", "but", "all", "any", "can", "use",
    "using", "return", "output", "only", "json", "exact", "below", "above",
    "file", "files", "module", "modules", "code", "codebase", "function",
    "functions", "find", "audit", "check", "verify", "true", "false", "none",
    "null", "int", "str", "float", "bool", "dict", "list", "where", "when",
    "there", "their", "them", "they", "which", "what", "who", "how", "should",
    "must", "each", "both", "two", "one", "three", "more", "than", "also",
    "actually", "separate", "different", "values", "value", "evaluate",
})

_PLACEHOLDER_VALUES = frozenset({
    "", "...", "…", "tbd", "todo", "n/a", "na", "none", "null", "unknown",
    "placeholder", "???", "?", "<file>", "<function>", "<value>",
})

_AUDIT_SIGNAL_RE = re.compile(
    r"\b(?:audit|bug|bugs|red[- ]herring|multi[- ]hop|trace|root[- ]cause|"
    r"contradiction|invariant|discrepancy|mismatch|off[- ]by[- ]one|"
    r"cross[- ]module|codebase|repository|replay|ledger|specification|"
    r"boundary|postmortem|compliance|log\s+entries|needle)\b",
    re.IGNORECASE,
)

_QUANT_RULE_RE = re.compile(
    r"(?:\b(?:cents|bps|micro_bps|rate|fee|penalty|payout|balance|total|"
    r"ceiling|cap|threshold|latency|timeout|grace|formula|equation|ratio|"
    r"discount|tax|interest|margin|score|sum|average|median|variance|delta)\b"
    r"|[A-Za-z_][A-Za-z0-9_]*\s*=\s*-?\d[\d_]*(?:\.\d+)?)",
    re.IGNORECASE,
)

_JSON_REQ_RE = re.compile(
    r"(?:return|output|emit|produce|respond\s+with)\s+(?:only\s+)?(?:a\s+)?(?:raw\s+|strict\s+|valid\s+|single\s+)?json\b"
    r"|return\s+json\s*:",
    re.IGNORECASE,
)

_LOG_LINE_RE = re.compile(
    r"^(?:\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}|\[\d{2}:\d{2}:\d{2}\]|"
    r"(?:seq|id|ts|time|level)=|(?:INFO|WARN|WARNING|ERROR|DEBUG|CRITICAL)\b)",
    re.MULTILINE,
)

_BACKTICK_TOKEN_RE = re.compile(r"`([^`\n]{2,140})`")
_SNAKE_OR_CAMEL_RE = re.compile(
    r"\b(?:[a-z][a-z0-9]*(?:_[a-z0-9]+)+|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]+)\b"
)
_UPPER_CONST_RE = re.compile(r"\b[A-Z][A-Z0-9_]{2,48}\b")
_HYPHEN_ID_RE = re.compile(r"\b[A-Za-z]{2,12}-[A-Za-z0-9][A-Za-z0-9_-]{1,31}\b")
_QUOTED_KEY_RE = re.compile(r"['\"]([A-Za-z0-9_.:/-]{2,64})['\"]")
_NUM_LITERAL_RE = re.compile(r"(?<![A-Za-z0-9_])(-?\d[\d_]*(?:\.\d+)?)\b")


def _extract_text_from_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for blk in content:
            if isinstance(blk, dict):
                if isinstance(blk.get("text"), str):
                    parts.append(blk["text"])
            elif isinstance(blk, str):
                parts.append(blk)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def _extract_json_dict(text: str) -> dict[str, Any] | None:
    if not text or not isinstance(text, str):
        return None
    if _ext_extract_json_object is not None:
        try:
            obj = _ext_extract_json_object(text)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
    s = text.strip()
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except Exception:
        pass
    for m in re.finditer(r"```(?:json)?\s*\n([\s\S]*?)```", s, flags=re.IGNORECASE):
        try:
            obj = json.loads(m.group(1).strip())
            if isinstance(obj, dict):
                return obj
        except Exception:
            continue
    starts = [i for i, ch in enumerate(s) if ch == "{"]
    for st in reversed(starts[:25]):
        depth = 0
        in_str = False
        esc = False
        for j in range(st, len(s)):
            ch = s[j]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(s[st : j + 1])
                        if isinstance(obj, dict):
                            return obj
                    except Exception:
                        break
    return None


def _normalize_number_str(raw: str) -> str:
    s = raw.replace("_", "").strip()
    if "." in s:
        try:
            f = float(s)
            if math.isfinite(f):
                return str(int(f)) if f.is_integer() else f"{f:.10g}"
        except ValueError:
            return s
    try:
        return str(int(s))
    except ValueError:
        return s


def _adaptive_chars_per_token(sample: str) -> float:
    """Choose conservative chars/token rate: 2.2 for code-heavy text, 2.7 mixed, 3.5 prose.

    Empirically calibrated against local tokenizers where dense multi-file Python code
    tokenizes at ~2.35-2.85 chars/token (avoiding ~25% underestimation & HTTP 400s).
    """
    if not sample:
        return 3.5
    s = sample[:12000]
    sym_count = sum(1 for c in s if c in "{}[]()=:;.,_/'\"+-*<>\n")
    ratio = sym_count / max(1, len(s))
    has_code_syntax = bool(
        re.search(r"^\s*(?:def|class|import|from|function|const|let|var|return|===\s*FILE)\b", s, re.MULTILINE)
        or "```" in s
    )
    if has_code_syntax or ratio >= 0.11:
        return 2.2
    if ratio >= 0.06:
        return 2.7
    return 3.5


def estimate_prompt_tokens(
    text_or_messages: str | Sequence[Mapping[str, Any]],
    *,
    chars_per_token: float | None = None,
) -> int:
    """Conservatively estimate prompt tokens for raw text or OpenAI chat messages."""
    if isinstance(text_or_messages, str):
        text = text_or_messages
        if not text:
            return 0
        if chars_per_token is None:
            # Sample head + middle + tail so long codebodies following a prose preamble use 2.2
            n = len(text)
            if n <= 12000:
                sample = text
            else:
                sample = text[:4000] + "\n" + text[n // 2 - 2000 : n // 2 + 2000] + "\n" + text[-4000:]
            cpt = _adaptive_chars_per_token(sample)
        else:
            cpt = max(1.5, float(chars_per_token))
        return max(1, math.ceil(len(text) / cpt))

    total_chars = 0
    msg_count = 0
    image_blocks = 0
    sample_chunks: list[str] = []
    sample_len = 0
    for msg in text_or_messages or ():
        msg_count += 1
        if not isinstance(msg, Mapping):
            st = str(msg)
            total_chars += len(st)
            continue
        content = msg.get("content")
        if isinstance(content, str):
            total_chars += len(content)
            if sample_len < 12000:
                chunk = content[: 12000 - sample_len]
                sample_chunks.append(chunk)
                sample_len += len(chunk)
        elif isinstance(content, list):
            for blk in content:
                if isinstance(blk, Mapping):
                    if blk.get("type") == "image_url" or "image_url" in blk:
                        image_blocks += 1
                    elif isinstance(blk.get("text"), str):
                        t_blk = blk["text"]
                        total_chars += len(t_blk)
                        if sample_len < 12000:
                            chunk = t_blk[: 12000 - sample_len]
                            sample_chunks.append(chunk)
                            sample_len += len(chunk)
                    else:
                        total_chars += len(json.dumps(blk, ensure_ascii=False))
                else:
                    total_chars += len(str(blk))
        elif content is not None:
            total_chars += len(str(content))
        for k in ("tool_calls", "function_call"):
            v = msg.get(k)
            if v:
                total_chars += len(json.dumps(v, ensure_ascii=False))
    cpt = float(chars_per_token) if chars_per_token is not None else _adaptive_chars_per_token("\n".join(sample_chunks))
    return math.ceil(total_chars / max(1.5, cpt)) + 6 * msg_count + 672 * image_blocks


# ---------------------------------------------------------------------------
# 1. Long-Context Classification, KV-Safe Budgeting & Zero-Loss Input Guard
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class LongContextAuditProfile:
    is_long_context: bool
    is_structured_audit: bool
    char_count: int
    est_tokens: int
    segment_count: int
    context_kind: str  # "short" | "multi_file_code" | "multi_section_doc" | "structured_log" | "long_monolith"
    has_executable_code: bool
    has_quantitative_rules: bool
    requires_json_output: bool
    disable_shallow_fast_hit: bool
    protect_active_input_from_compaction: bool
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KVSafeLaneBudget:
    prompt_tokens: int
    max_context: int
    requested_lanes: int
    safe_parallel_lanes: int
    total_wave_lanes: int
    plan_lanes: int
    warm_prefix_first: bool
    stagger_batches: bool
    max_output_tokens_per_lane: int
    min_reasoning_effort: str
    kv_utilization_ratio: float
    use_sliced_specialist: bool
    specialist_slice_max_chars: int
    use_sliced_primary: bool = False
    primary_slice_max_chars: int = 0
    rationale: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def detect_long_context_audit(
    prompt: str,
    *,
    contract: str = "",
    messages: Sequence[Mapping[str, Any]] | None = None,
    min_chars: int = 12000,
    min_tokens: int = 3500,
) -> LongContextAuditProfile:
    """Classify whether a prompt is a long-context reasoning / multi-file audit task."""
    eff_prompt = prompt or ""
    if not eff_prompt and messages:
        for m in reversed(messages):
            if isinstance(m, Mapping) and m.get("role") == "user":
                eff_prompt = _extract_text_from_content(m.get("content"))
                break

    char_count = len(eff_prompt)
    est_tokens = estimate_prompt_tokens(eff_prompt)
    segments = parse_context_segments(eff_prompt) if char_count >= 400 else []
    non_preamble = [s for s in segments if s.kind != "preamble"]
    file_segs = [s for s in non_preamble if s.kind == "file"]
    section_segs = [s for s in non_preamble if s.kind in ("section", "code_block")]
    log_lines = len(_LOG_LINE_RE.findall(eff_prompt[:60000]))

    has_exec_code = any(
        s.language in ("python", "javascript", "typescript") and len(s.definitions) > 0
        for s in non_preamble
    ) or bool(re.search(r"^\s*(?:def|class|async\s+def)\s+[A-Za-z_]", eff_prompt, re.MULTILINE))
    has_quant = bool(_QUANT_RULE_RE.search(eff_prompt[:20000]))
    combined_head = (contract or "") + "\n" + eff_prompt[:8000] + "\n" + eff_prompt[-2500:]
    requires_json = bool(_JSON_REQ_RE.search(combined_head))
    audit_hits = len(_AUDIT_SIGNAL_RE.findall(eff_prompt[:12000])) + len(_AUDIT_SIGNAL_RE.findall(eff_prompt[-3000:]))

    is_long = (char_count >= min_chars) or (est_tokens >= min_tokens)
    reasons: list[str] = []

    if not is_long and len(file_segs) < 3:
        context_kind = "short"
    elif len(file_segs) >= 2:
        context_kind = "multi_file_code"
        reasons.append(f"{len(file_segs)}_file_segments")
    elif log_lines >= 15:
        context_kind = "structured_log"
        reasons.append(f"{log_lines}_structured_log_lines")
    elif len(section_segs) >= 3:
        context_kind = "multi_section_doc"
        reasons.append(f"{len(section_segs)}_document_sections")
    else:
        context_kind = "long_monolith" if is_long else "short"

    if is_long:
        reasons.append(f"est_tokens={est_tokens}")
    if audit_hits >= 1:
        reasons.append(f"audit_signals={audit_hits}")
    if has_exec_code:
        reasons.append("executable_code")
    if has_quant:
        reasons.append("quantitative_rules")

    is_structured_audit = bool(
        (is_long and (len(non_preamble) >= 2 or context_kind != "short" or audit_hits >= 1))
        or (len(file_segs) >= 3 and (char_count >= 4000 or audit_hits >= 1))
    )

    protect_active = bool(is_long or len(file_segs) >= 2 or log_lines >= 10)

    return LongContextAuditProfile(
        is_long_context=is_long,
        is_structured_audit=is_structured_audit,
        char_count=char_count,
        est_tokens=est_tokens,
        segment_count=len(non_preamble),
        context_kind=context_kind,
        has_executable_code=has_exec_code,
        has_quantitative_rules=has_quant,
        requires_json_output=requires_json,
        disable_shallow_fast_hit=bool(is_long or is_structured_audit),
        protect_active_input_from_compaction=protect_active,
        reasons=tuple(reasons),
    )


def compute_kv_safe_lane_budget(
    prompt_tokens: int,
    max_context: int = 65536,
    requested_lanes: int = 8,
    *,
    specialist_max_context: int = 24576,
    desired_output_tokens: int = 8192,
    kv_pool_budget_tokens: int | None = None,
    engine_hint: str = "auto",
) -> KVSafeLaneBudget:
    """Compute a KV-cache-safe concurrency and prefix-warming plan for local/cloud engines.

    Prevents simultaneous cold-prefill stampedes, KV-cache eviction, sliding-window drops,
    and specialist context-window overflows on long prompts (12K-100K+ tokens).
    """
    p_tok = max(0, int(prompt_tokens))
    ctx = max(4096, int(max_context or 65536))
    req_lanes = max(1, int(requested_lanes or 1))
    spec_ctx = max(0, int(specialist_max_context or 0))
    ratio = round(p_tok / float(ctx), 4)

    safety_margin = 1024 if ctx >= 16384 else 512
    avail_out = max(512, ctx - p_tok - safety_margin)
    max_out = max(512, min(int(desired_output_tokens), avail_out))

    if p_tok < 4000 and ratio < 0.12:
        safe_par = req_lanes
        total_lanes = req_lanes
        plan_lanes = min(4, max(2, req_lanes // 4)) if req_lanes >= 4 else 1
        warm_first = bool(p_tok >= 1024 and safe_par >= 2)
        min_effort = "low"
        rationale = "short_prompt_full_parallelism"
    elif p_tok < 12000 and ratio < 0.25:
        safe_par = min(req_lanes, 4)
        total_lanes = min(req_lanes, 6)
        plan_lanes = min(2, safe_par)
        warm_first = True
        min_effort = "low"
        rationale = "medium_long_warm_prefix_4_parallel"
    elif p_tok < 24000 and ratio < 0.40:
        safe_par = min(req_lanes, 3)
        total_lanes = min(req_lanes, 4)
        plan_lanes = min(2, safe_par)
        warm_first = True
        min_effort = "medium"
        rationale = "long_ctx_warm_prefix_3_parallel"
    elif p_tok < 45000 and ratio < 0.68:
        safe_par = min(req_lanes, 2)
        total_lanes = min(req_lanes, 4)
        plan_lanes = 0
        warm_first = True
        min_effort = "medium"
        rationale = "heavy_long_ctx_warm_prefix_cap_2_parallel"
    else:
        safe_par = 1
        total_lanes = min(req_lanes, 3)
        plan_lanes = 0
        warm_first = True
        min_effort = "medium"
        rationale = "ultra_long_ctx_serialized_primary_kv_guard"

    if kv_pool_budget_tokens is not None and kv_pool_budget_tokens > 0:
        first_slot = p_tok + max_out
        extra_slot = max(1024, int(p_tok * 0.30) + max_out)
        if kv_pool_budget_tokens <= first_slot:
            pool_cap = 1
        else:
            pool_cap = 1 + (kv_pool_budget_tokens - first_slot) // extra_slot
        if pool_cap < safe_par:
            safe_par = max(1, int(pool_cap))
            rationale += f"+kv_pool_cap={safe_par}"

    eng = (engine_hint or "auto").strip().lower()
    if eng in ("splash", "mlx", "mlx-serve") and ratio >= 0.35:
        safe_par = min(safe_par, 2)

    stagger = total_lanes > safe_par

    # Primary clean-room slice fallback if raw prompt exceeds primary max_context (e.g. 32K/48GB hardware)
    prim_out_reserve = min(4096, max(1536, ctx // 6))
    prim_input_tok_budget = max(2048, ctx - prim_out_reserve - safety_margin)
    use_sliced_primary = bool(p_tok + prim_out_reserve + safety_margin > ctx)
    primary_slice_max_chars = max(6000, int(prim_input_tok_budget * 2.15)) if use_sliced_primary else 0
    if use_sliced_primary:
        max_out = max(1024, min(int(desired_output_tokens), prim_out_reserve))
        rationale += "+primary_ctx_overflow_slice"

    if spec_ctx > 0:
        spec_out_reserve = min(4096, max(1536, spec_ctx // 4))
        spec_margin = 1024
        spec_input_tok_budget = max(2048, spec_ctx - spec_out_reserve - spec_margin)
        # Conservative 2.15 chars/tok keeps code-heavy slices safely inside specialist context (zero HTTP 400!)
        spec_max_chars = max(6000, int(spec_input_tok_budget * 2.15))
        use_sliced_spec = bool(p_tok + spec_out_reserve + spec_margin > spec_ctx or p_tok >= 8000)
    else:
        spec_max_chars = 36000
        use_sliced_spec = bool(p_tok >= 8000)

    return KVSafeLaneBudget(
        prompt_tokens=p_tok,
        max_context=ctx,
        requested_lanes=req_lanes,
        safe_parallel_lanes=safe_par,
        total_wave_lanes=total_lanes,
        plan_lanes=plan_lanes,
        warm_prefix_first=warm_first,
        stagger_batches=stagger,
        max_output_tokens_per_lane=max_out,
        min_reasoning_effort=min_effort,
        kv_utilization_ratio=ratio,
        use_sliced_specialist=use_sliced_spec,
        specialist_slice_max_chars=spec_max_chars,
        use_sliced_primary=use_sliced_primary,
        primary_slice_max_chars=primary_slice_max_chars,
        rationale=rationale,
    )


def filter_compactable_history_indices(
    messages: Sequence[Mapping[str, Any]],
    *,
    keep_recent_non_system: int = 2,
) -> list[int]:
    """Return ONLY indices of stale historical messages eligible for lossy compaction.

    Zero-Loss Active Input Guard:
    - Never marks system/developer messages as compactable.
    - Never marks the active (last) user message as compactable.
    - For single-turn requests (`<= 1` user message and no multi-turn history), ALWAYS returns `[]`.
    - Never marks any message within the recent active window (`keep_recent_non_system`).
    """
    if not messages:
        return []
    non_sys_indices = [
        idx
        for idx, m in enumerate(messages)
        if isinstance(m, Mapping) and str(m.get("role") or "") not in ("system", "developer")
    ]
    if len(non_sys_indices) <= max(1, keep_recent_non_system):
        return []

    last_user_idx = -1
    for idx in reversed(non_sys_indices):
        if str(messages[idx].get("role") or "") == "user":
            last_user_idx = idx
            break

    protected = set(non_sys_indices[-max(1, keep_recent_non_system) :])
    if last_user_idx >= 0:
        protected.add(last_user_idx)

    compactable: list[int] = []
    for idx in non_sys_indices:
        if idx in protected:
            continue
        if last_user_idx >= 0 and idx >= last_user_idx:
            continue
        compactable.append(idx)
    return compactable


def guard_messages_no_lossy_active_compaction(
    original_messages: Sequence[Mapping[str, Any]],
    candidate_messages: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Verify active single-turn/latest user input was NOT lossily compacted; restore verbatim if mutated."""
    orig = [dict(m) for m in (original_messages or ())]
    cand = [dict(m) for m in (candidate_messages or ())]
    if not orig:
        return cand

    orig_last_user_idx = -1
    for i in range(len(orig) - 1, -1, -1):
        if str(orig[i].get("role") or "") == "user":
            orig_last_user_idx = i
            break
    if orig_last_user_idx < 0:
        return cand

    orig_user_msg = orig[orig_last_user_idx]
    orig_user_text = _extract_text_from_content(orig_user_msg.get("content"))

    cand_last_user_idx = -1
    for i in range(len(cand) - 1, -1, -1):
        if str(cand[i].get("role") or "") == "user":
            cand_last_user_idx = i
            break

    if cand_last_user_idx < 0:
        cand.append(dict(orig_user_msg))
        return cand

    cand_user_text = _extract_text_from_content(cand[cand_last_user_idx].get("content"))
    if orig_user_text and orig_user_text not in cand_user_text:
        cand[cand_last_user_idx] = dict(orig_user_msg)
    return cand


# ---------------------------------------------------------------------------
# 2. Deterministic Structural Index & Multi-Hop Relevance Slicer
# ---------------------------------------------------------------------------

@dataclass
class ContextSegment:
    seg_id: str
    title: str
    kind: str  # "file" | "section" | "code_block" | "log_chunk" | "preamble"
    language: str
    content: str
    body: str
    start_char: int
    end_char: int
    start_line: int
    end_line: int
    char_len: int
    est_tokens: int
    definitions: tuple[str, ...] = ()
    imports: tuple[str, ...] = ()
    calls_and_refs: tuple[str, ...] = ()
    constants: dict[str, str] = field(default_factory=dict)
    numeric_literals: tuple[str, ...] = ()
    error_and_config_keys: tuple[str, ...] = ()
    boilerplate_defs: tuple[str, ...] = ()
    is_likely_boilerplate: bool = False


@dataclass
class ContextIndex:
    prompt: str
    task_instructions: str
    segments: list[ContextSegment]
    segment_by_id: dict[str, ContextSegment]
    symbol_to_segments: dict[str, list[str]]
    symbol_mentions: dict[str, list[str]]
    constant_to_values: dict[str, list[tuple[str, str]]]
    adjacency_out: dict[str, set[str]]
    adjacency_in: dict[str, set[str]]
    all_filenames: set[str]
    all_symbols: set[str]
    all_numeric_values: set[str]
    executable_python_segments: dict[str, str]


@dataclass
class SpecialistSliceResult:
    sliced_prompt: str
    included_segments: list[str]
    omitted_segments: list[str]
    seed_segments: list[str]
    expanded_segments: list[str]
    trimmed_segments: list[str]
    original_chars: int
    sliced_chars: int
    est_sliced_tokens: int
    coverage_notes: list[str] = field(default_factory=list)


_FILE_HEADER_PATTERNS: tuple[re.Pattern[str], ...] = (
    # `# === FILE: path.py ===`, `=== FILE: path.py ===`, `// === path.ts ===`, `=== path.py ===`
    re.compile(
        r"^[ \t]*(?:#|//|--|/\*)?[ \t]*={3,}[ \t]*(?:FILE|MODULE|PATH)?[ \t]*:?[ \t]*"
        r"([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8})[ \t]*={3,}[ \t]*(?:\*/)?[ \t]*$",
        re.IGNORECASE,
    ),
    # `--- path.py ---` or `--- FILE: path.py ---`
    re.compile(
        r"^[ \t]*(?:#|//)?[ \t]*-{3,}[ \t]*(?:FILE|MODULE|PATH)?[ \t]*:?[ \t]*"
        r"([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8})[ \t]*-{3,}[ \t]*$",
        re.IGNORECASE,
    ),
    # `# File: path.py`, `// File: path.js`, `FILE: path.py`, `**File: path.py**`, `### File: `path.py``
    re.compile(
        r"^[ \t]*(?:#{1,4}[ \t]+|//+[ \t]*|\*\*|[ \t]*)(?:FILE|MODULE|PATH)[ \t]*:[ \t]*"
        r"[`'\"]?([A-Za-z0-9_./-]+\.[A-Za-z0-9]{1,8})[`'\"]?(?:\*\*)?[ \t]*$",
        re.IGNORECASE,
    ),
    # `### `path/to/file.py`` or `## path/to/file.py`
    re.compile(
        r"^[ \t]*#{2,4}[ \t]+[`'\"]?([A-Za-z0-9_./-]+\."
        + _CODE_EXT_PATTERN
        + r")[`'\"]?[ \t]*$",
        re.IGNORECASE,
    ),
)

_XML_FILE_START_RE = re.compile(
    r"^[ \t]*<(?:file|document|module)\b[^>]*(?:path|name|filename|id)=['\"]([^'\"]+)['\"][^>]*>[ \t]*$",
    re.IGNORECASE,
)
_XML_FILE_END_RE = re.compile(r"^[ \t]*</(?:file|document|module)>[ \t]*$", re.IGNORECASE)

_SECTION_HEADER_RE = re.compile(
    r"^(?:(#{1,3})[ \t]+([^\n]{2,120})|"
    r"={3,}[ \t]*([^=\n]{2,100})[ \t]*={3,}|"
    r"(?:SECTION|PART|CHAPTER|APPENDIX|DOCUMENT|SPEC)\s+[A-Za-z0-9._-]+[:.\s-][^\n]{1,100})$",
    re.IGNORECASE,
)

_TRAILING_QUESTION_RE = re.compile(
    r"^(?:Question|Task|Audit|Instructions?|Prompt|Return\s+JSON|Output\s+ONLY|"
    r"Find\s+(?:both|all|the)|Evaluate\s+the)\b",
    re.IGNORECASE,
)


def _infer_language_from_name_and_body(name: str, body: str) -> str:
    low = (name or "").lower()
    ext_map = {
        ".py": "python",
        ".js": "javascript",
        ".mjs": "javascript",
        ".cjs": "javascript",
        ".ts": "typescript",
        ".tsx": "typescript",
        ".jsx": "javascript",
        ".json": "json",
        ".yaml": "yaml",
        ".yml": "yaml",
        ".toml": "toml",
        ".sql": "sql",
        ".go": "go",
        ".rs": "rust",
        ".java": "java",
        ".c": "c",
        ".cpp": "cpp",
        ".h": "c",
        ".md": "markdown",
        ".log": "log",
    }
    for ext, lang in ext_map.items():
        if low.endswith(ext):
            return lang
    if re.search(r"^\s*(?:def|class|from\s+\w+\s+import|import\s+\w+)\b", body[:2000], re.MULTILINE):
        return "python"
    if re.search(r"^\s*(?:function\s+\w+|const\s+\w+\s*=|export\s+)", body[:2000], re.MULTILINE):
        return "javascript"
    if len(_LOG_LINE_RE.findall(body[:3000])) >= 5:
        return "log"
    return "text"


def _strip_single_outer_fence(body: str) -> tuple[str, str]:
    """If `body` is wrapped in one fenced code block, return `(inner_code, fence_lang)`."""
    s = body.strip()
    m = re.match(r"^```([A-Za-z0-9_+-]*)[ \t]*\n([\s\S]*?)\n```[ \t]*$", s)
    if m:
        return m.group(2), (m.group(1) or "").strip().lower()
    return body, ""


def _split_trailing_epilogue(body: str, language: str) -> tuple[str, str]:
    """Separate trailing user instructions placed after the final code file if present."""
    if not body or language != "python":
        return body, ""
    try:
        ast.parse(body)
        return body, ""
    except SyntaxError:
        pass
    lines = body.splitlines(keepends=True)
    for idx in range(len(lines) - 1, max(0, len(lines) - 80), -1):
        line = lines[idx].strip()
        if not line:
            continue
        prev_blank = idx == 0 or not lines[idx - 1].strip()
        if prev_blank and _TRAILING_QUESTION_RE.match(line):
            head = "".join(lines[:idx]).rstrip()
            tail = "".join(lines[idx:]).strip()
            if head and tail:
                try:
                    ast.parse(head)
                    return head, tail
                except SyntaxError:
                    continue
    return body, ""


def _line_offsets(text: str) -> list[int]:
    offsets = [0]
    pos = 0
    for ln in text.splitlines(keepends=True):
        pos += len(ln)
        offsets.append(pos)
    return offsets


def _make_segment(
    *,
    seg_id: str,
    title: str,
    kind: str,
    content: str,
    body: str,
    start_char: int,
    end_char: int,
    start_line: int,
    end_line: int,
    lang_hint: str = "",
) -> ContextSegment:
    clean_body, fence_lang = _strip_single_outer_fence(body)
    lang = lang_hint or fence_lang or _infer_language_from_name_and_body(seg_id, clean_body)
    if lang in ("py", "python3"):
        lang = "python"
    elif lang in ("js", "node"):
        lang = "javascript"
    elif lang == "ts":
        lang = "typescript"
    return ContextSegment(
        seg_id=seg_id,
        title=title,
        kind=kind,
        language=lang,
        content=content,
        body=clean_body,
        start_char=start_char,
        end_char=end_char,
        start_line=start_line,
        end_line=end_line,
        char_len=len(content),
        est_tokens=estimate_prompt_tokens(content),
    )


def parse_context_segments(prompt: str) -> list[ContextSegment]:
    """Deterministically split a multi-file, multi-section, or log long context into named segments."""
    if not prompt or not prompt.strip():
        return []

    lines = prompt.splitlines(keepends=True)
    offsets = _line_offsets(prompt)
    n_lines = len(lines)

    # Pass 1: Detect XML <file path="...">...</file> blocks
    xml_blocks: list[tuple[str, str, int, int, int, int]] = []
    i = 0
    while i < n_lines:
        m_xml = _XML_FILE_START_RE.match(lines[i].rstrip("\r\n"))
        if m_xml:
            fname = m_xml.group(1).strip()
            start_l = i
            j = i + 1
            while j < n_lines and not _XML_FILE_END_RE.match(lines[j].rstrip("\r\n")):
                j += 1
            end_l = min(j + 1, n_lines)
            xml_blocks.append((fname, lines[start_l].strip(), start_l, end_l, offsets[start_l], offsets[end_l]))
            i = end_l
            continue
        i += 1

    if len(xml_blocks) >= 2:
        segs: list[ContextSegment] = []
        first_start = xml_blocks[0][4]
        if first_start > 0 and prompt[:first_start].strip():
            pre = prompt[:first_start].strip()
            segs.append(
                _make_segment(
                    seg_id="__preamble__",
                    title="Task Instructions",
                    kind="preamble",
                    content=pre,
                    body=pre,
                    start_char=0,
                    end_char=first_start,
                    start_line=1,
                    end_line=max(1, xml_blocks[0][2]),
                    lang_hint="text",
                )
            )
        used_ids: Counter[str] = Counter()
        for fname, title, sl, el, sc, ec in xml_blocks:
            used_ids[fname] += 1
            sid = fname if used_ids[fname] == 1 else f"{fname}#{used_ids[fname]}"
            raw = prompt[sc:ec]
            inner = "".join(lines[sl + 1 : max(sl + 1, el - 1)]).strip("\n")
            segs.append(
                _make_segment(
                    seg_id=sid,
                    title=title,
                    kind="file",
                    content=raw,
                    body=inner,
                    start_char=sc,
                    end_char=ec,
                    start_line=sl + 1,
                    end_line=el,
                )
            )
        last_end = xml_blocks[-1][5]
        if last_end < len(prompt) and prompt[last_end:].strip():
            epi = prompt[last_end:].strip()
            segs.append(
                _make_segment(
                    seg_id="__epilogue__",
                    title="Trailing Instructions",
                    kind="preamble",
                    content=epi,
                    body=epi,
                    start_char=last_end,
                    end_char=len(prompt),
                    start_line=xml_blocks[-1][3] + 1,
                    end_line=n_lines,
                    lang_hint="text",
                )
            )
        return segs

    # Pass 2: Detect file-header delimited segments (skipping lines inside fenced code blocks)
    file_headers: list[tuple[int, str, str]] = []
    in_fence = False
    for idx, raw_ln in enumerate(lines):
        stripped = raw_ln.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        ln_no_nl = raw_ln.rstrip("\r\n")
        for pat in _FILE_HEADER_PATTERNS:
            m = pat.match(ln_no_nl)
            if m:
                fname = m.group(1).strip()
                if re.search(r"[A-Za-z]", fname):
                    file_headers.append((idx, fname, stripped))
                    break

    if len(file_headers) >= 2:
        segs = []
        first_l = file_headers[0][0]
        if first_l > 0 and prompt[: offsets[first_l]].strip():
            pre = prompt[: offsets[first_l]].strip()
            segs.append(
                _make_segment(
                    seg_id="__preamble__",
                    title="Task Instructions",
                    kind="preamble",
                    content=pre,
                    body=pre,
                    start_char=0,
                    end_char=offsets[first_l],
                    start_line=1,
                    end_line=first_l,
                    lang_hint="text",
                )
            )
        used_ids = Counter()
        for h_i, (line_idx, fname, title) in enumerate(file_headers):
            end_l = file_headers[h_i + 1][0] if h_i + 1 < len(file_headers) else n_lines
            sc, ec = offsets[line_idx], offsets[end_l]
            raw = prompt[sc:ec].rstrip()
            body = "".join(lines[line_idx + 1 : end_l]).strip("\n")
            used_ids[fname] += 1
            sid = fname if used_ids[fname] == 1 else f"{fname}#{used_ids[fname]}"
            epilogue = ""
            if h_i == len(file_headers) - 1:
                lang_guess = _infer_language_from_name_and_body(sid, body)
                body_trimmed, epilogue = _split_trailing_epilogue(body, lang_guess)
                if epilogue:
                    body = body_trimmed
                    raw = lines[line_idx] + body
            segs.append(
                _make_segment(
                    seg_id=sid,
                    title=title,
                    kind="file",
                    content=raw,
                    body=body,
                    start_char=sc,
                    end_char=sc + len(raw),
                    start_line=line_idx + 1,
                    end_line=end_l,
                )
            )
            if epilogue:
                epi_start = prompt.rfind(epilogue, sc, ec)
                segs.append(
                    _make_segment(
                        seg_id="__epilogue__",
                        title="Trailing Instructions",
                        kind="preamble",
                        content=epilogue,
                        body=epilogue,
                        start_char=epi_start if epi_start >= 0 else sc + len(raw),
                        end_char=ec,
                        start_line=end_l,
                        end_line=n_lines,
                        lang_hint="text",
                    )
                )
        return segs

    # Pass 3: Markdown / titled document sections (ignoring lines inside fenced code blocks)
    sec_headers: list[tuple[int, str]] = []
    in_fence = False
    for idx, raw_ln in enumerate(lines):
        stripped = raw_ln.strip()
        if stripped.startswith("```"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        ln_no_nl = raw_ln.rstrip("\r\n")
        m_sec = _SECTION_HEADER_RE.match(ln_no_nl)
        if m_sec:
            title = (m_sec.group(2) or m_sec.group(3) or ln_no_nl).strip()
            if len(title) >= 2:
                sec_headers.append((idx, title))

    if len(sec_headers) >= 2:
        segs = []
        first_l = sec_headers[0][0]
        if first_l > 0 and prompt[: offsets[first_l]].strip():
            pre = prompt[: offsets[first_l]].strip()
            segs.append(
                _make_segment(
                    seg_id="__preamble__",
                    title="Task Instructions",
                    kind="preamble",
                    content=pre,
                    body=pre,
                    start_char=0,
                    end_char=offsets[first_l],
                    start_line=1,
                    end_line=first_l,
                    lang_hint="text",
                )
            )
        used_ids = Counter()
        for h_i, (line_idx, title) in enumerate(sec_headers):
            end_l = sec_headers[h_i + 1][0] if h_i + 1 < len(sec_headers) else n_lines
            sc, ec = offsets[line_idx], offsets[end_l]
            raw = prompt[sc:ec].rstrip()
            body = "".join(lines[line_idx + 1 : end_l]).strip("\n")
            slug = re.sub(r"[^A-Za-z0-9_.-]+", "_", title).strip("_")[:48] or f"section_{h_i + 1}"
            used_ids[slug] += 1
            sid = slug if used_ids[slug] == 1 else f"{slug}_{used_ids[slug]}"
            segs.append(
                _make_segment(
                    seg_id=sid,
                    title=title,
                    kind="section",
                    content=raw,
                    body=body,
                    start_char=sc,
                    end_char=ec,
                    start_line=line_idx + 1,
                    end_line=end_l,
                )
            )
        return segs

    # Pass 4: Multiple fenced code blocks
    fenced_blocks = list(re.finditer(r"```([A-Za-z0-9_+-]*)[ \t]*([^\n]*)\n([\s\S]*?)\n```", prompt))
    if len(fenced_blocks) >= 2:
        segs = []
        first_sc = fenced_blocks[0].start()
        if first_sc > 0 and prompt[:first_sc].strip():
            pre = prompt[:first_sc].strip()
            segs.append(
                _make_segment(
                    seg_id="__preamble__",
                    title="Task Instructions",
                    kind="preamble",
                    content=pre,
                    body=pre,
                    start_char=0,
                    end_char=first_sc,
                    start_line=1,
                    end_line=prompt[:first_sc].count("\n") + 1,
                    lang_hint="text",
                )
            )
        for bi, m in enumerate(fenced_blocks):
            lang = (m.group(1) or "").strip().lower()
            meta = (m.group(2) or "").strip()
            body = m.group(3)
            m_fn = _FILENAME_MENTION_RE.search(meta) or _FILENAME_MENTION_RE.search(body[:200])
            sid = m_fn.group(1) if m_fn else f"code_block_{bi + 1:02d}"
            sl = prompt[: m.start()].count("\n") + 1
            el = prompt[: m.end()].count("\n") + 1
            segs.append(
                _make_segment(
                    seg_id=sid,
                    title=meta or sid,
                    kind="file" if m_fn else "code_block",
                    content=m.group(0),
                    body=body,
                    start_char=m.start(),
                    end_char=m.end(),
                    start_line=sl,
                    end_line=el,
                    lang_hint=lang,
                )
            )
        return segs

    # Pass 5: Long unstructured document / structured log chunking
    if len(prompt) >= 6000:
        is_log = len(_LOG_LINE_RE.findall(prompt[:40000])) >= 12
        chunk_target = 3200
        segs = []
        first_break = prompt.find("\n\n")
        body_start_line = 0
        if 40 <= first_break <= 2200:
            pre = prompt[:first_break].strip()
            pre_lines = prompt[:first_break].count("\n") + 1
            segs.append(
                _make_segment(
                    seg_id="__preamble__",
                    title="Task Instructions",
                    kind="preamble",
                    content=pre,
                    body=pre,
                    start_char=0,
                    end_char=first_break,
                    start_line=1,
                    end_line=pre_lines,
                    lang_hint="text",
                )
            )
            body_start_line = pre_lines
        cur_lines: list[str] = []
        cur_chars = 0
        chunk_start_l = body_start_line
        chunk_idx = 0
        for li in range(body_start_line, n_lines):
            cur_lines.append(lines[li])
            cur_chars += len(lines[li])
            if cur_chars >= chunk_target or li == n_lines - 1:
                chunk_idx += 1
                chunk_txt = "".join(cur_lines).strip("\n")
                if chunk_txt.strip():
                    prefix_name = "log_chunk" if is_log else "doc_chunk"
                    sid = f"{prefix_name}_{chunk_idx:02d}"
                    segs.append(
                        _make_segment(
                            seg_id=sid,
                            title=sid,
                            kind="log_chunk" if is_log else "section",
                            content=chunk_txt,
                            body=chunk_txt,
                            start_char=offsets[chunk_start_l],
                            end_char=offsets[li + 1],
                            start_line=chunk_start_l + 1,
                            end_line=li + 1,
                            lang_hint="log" if is_log else "text",
                        )
                    )
                cur_lines = []
                cur_chars = 0
                chunk_start_l = li + 1
        return segs

    return [
        _make_segment(
            seg_id="document_01",
            title="Document",
            kind="section",
            content=prompt,
            body=prompt,
            start_char=0,
            end_char=len(prompt),
            start_line=1,
            end_line=max(1, n_lines),
        )
    ]


def _const_repr_from_ast(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant):
        if isinstance(node.value, (int, float, bool, str)):
            return repr(node.value) if isinstance(node.value, str) else str(node.value)
        return None
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _const_repr_from_ast(node.operand)
        if inner is not None:
            return f"-{inner}" if isinstance(node.op, ast.USub) else inner
    if isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) <= 8:
        elems = [_const_repr_from_ast(e) for e in node.elts]
        if all(e is not None for e in elems):
            return "(" + ", ".join(str(e) for e in elems) + ")"
    return None


def _detect_boilerplate_def_names(def_names: Sequence[str]) -> tuple[str, ...]:
    """Identify numbered-template boilerplate functions (e.g. `helper_01..helper_30`)."""
    groups: dict[str, list[str]] = defaultdict(list)
    for nm in def_names:
        m = re.match(r"^([A-Za-z_][A-Za-z0-9_]*?)_?(\d+)$", nm)
        if m:
            groups[m.group(1)].append(nm)
    boiler: list[str] = []
    for _stem, items in groups.items():
        if len(items) >= 6:
            boiler.extend(items)
    return tuple(dict.fromkeys(boiler))


def _analyze_python_segment(seg: ContextSegment) -> bool:
    """Populate AST-exact definitions, imports, calls, constants, and literals. Returns True if valid Python."""
    try:
        tree = ast.parse(seg.body)
    except SyntaxError:
        return False

    defs: list[str] = []
    imports: list[str] = []
    calls_refs: list[str] = []
    constants: dict[str, str] = {}
    nums: list[str] = []
    keys: list[str] = []

    def _record_dict_const(base_name: str, dict_node: ast.Dict, depth: int = 0) -> None:
        if depth > 2 or len(dict_node.keys) > 64:
            return
        for k_nd, v_nd in zip(dict_node.keys, dict_node.values):
            if isinstance(k_nd, ast.Constant) and isinstance(k_nd.value, (str, int)):
                k_s = str(k_nd.value)
                keys.append(k_s)
                if isinstance(v_nd, ast.Dict):
                    _record_dict_const(f"{base_name}[{k_s}]", v_nd, depth + 1)
                else:
                    v_s = _const_repr_from_ast(v_nd)
                    if v_s is not None:
                        constants[f"{base_name}[{k_s}]"] = v_s

    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defs.append(node.name)
        elif isinstance(node, ast.ClassDef):
            defs.append(node.name)
            for item in node.body:
                if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    defs.append(item.name)
                    defs.append(f"{node.name}.{item.name}")
                elif isinstance(item, ast.Assign):
                    for tgt in item.targets:
                        if isinstance(tgt, ast.Name):
                            defs.append(tgt.id)
                            v_s = _const_repr_from_ast(item.value)
                            if v_s is not None:
                                constants[f"{node.name}.{tgt.id}"] = v_s
                                constants.setdefault(tgt.id, v_s)
        elif isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    defs.append(tgt.id)
                    if tgt.id.isupper() or "_" in tgt.id:
                        keys.append(tgt.id)
                    if isinstance(node.value, ast.Dict):
                        _record_dict_const(tgt.id, node.value)
                    else:
                        v_s = _const_repr_from_ast(node.value)
                        if v_s is not None:
                            constants[tgt.id] = v_s
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name) and node.value is not None:
            defs.append(node.target.id)
            if isinstance(node.value, ast.Dict):
                _record_dict_const(node.target.id, node.value)
            else:
                v_s = _const_repr_from_ast(node.value)
                if v_s is not None:
                    constants[node.target.id] = v_s

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name:
                    imports.append(alias.name)
                    imports.append(alias.name.split(".")[-1])
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                imports.append(node.module)
                imports.append(node.module.split(".")[-1])
            for alias in node.names:
                if alias.name and alias.name != "*":
                    calls_refs.append(alias.name)
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                calls_refs.append(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                calls_refs.append(node.func.attr)
                if isinstance(node.func.value, ast.Name):
                    calls_refs.append(node.func.value.id)
                    calls_refs.append(f"{node.func.value.id}.{node.func.attr}")
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if len(node.id) >= 3:
                calls_refs.append(node.id)
        elif isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
                nums.append(_normalize_number_str(str(node.value)))
            elif isinstance(node.value, str) and 2 <= len(node.value) <= 64 and "\n" not in node.value:
                if re.match(r"^[A-Za-z0-9_./:-]+$", node.value):
                    keys.append(node.value)

    for fn_m in _FILENAME_MENTION_RE.findall(seg.body):
        calls_refs.append(fn_m)

    top_func_defs = [
        nd.name for nd in tree.body if isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef))
    ]
    boiler = _detect_boilerplate_def_names(top_func_defs)

    seg.definitions = tuple(dict.fromkeys(defs))
    seg.imports = tuple(dict.fromkeys(imports))
    seg.calls_and_refs = tuple(dict.fromkeys(calls_refs))
    seg.constants = constants
    seg.numeric_literals = tuple(dict.fromkeys(nums))
    seg.error_and_config_keys = tuple(dict.fromkeys(keys))
    seg.boilerplate_defs = boiler
    return True


def _analyze_generic_segment(seg: ContextSegment) -> None:
    """Fast regex-based symbol, import, constant, and numeric extractor for non-Python segments."""
    body = seg.body
    defs: list[str] = []
    imports: list[str] = []
    calls_refs: list[str] = []
    constants: dict[str, str] = {}
    keys: list[str] = []

    for m in re.finditer(
        r"\b(?:def|class|function|async\s+function|struct|enum|interface|type|fn|func)\s+([A-Za-z_][A-Za-z0-9_]{1,63})\b",
        body,
    ):
        defs.append(m.group(1))
    for m in re.finditer(r"^\s*(?:export\s+)?(?:const|let|var|val)\s+([A-Za-z_][A-Za-z0-9_]{1,63})\s*=", body, re.MULTILINE):
        defs.append(m.group(1))
    for m in re.finditer(r"^\s*([A-Z][A-Z0-9_]{2,48})\s*[:=]\s*([^\n#;]{1,80})", body, re.MULTILINE):
        k, v = m.group(1).strip(), m.group(2).strip().rstrip(",")
        defs.append(k)
        constants[k] = v
        keys.append(k)
    for m in re.finditer(r"['\"]([A-Za-z_][A-Za-z0-9_.-]{1,48})['\"]\s*:\s*(-?\d[\d_]*(?:\.\d+)?|['\"][^'\"\n]{1,60}['\"]|true|false)", body):
        constants[m.group(1)] = m.group(2).strip()
        keys.append(m.group(1))
    for m in re.finditer(r"\b(?:import|from|require|include)\b[^\n;]{0,120}?['\"]([A-Za-z0-9_./-]+)['\"]", body):
        imp = m.group(1)
        imports.append(imp)
        imports.append(Path(imp).stem)
    for m in re.finditer(r"\b([A-Za-z_][A-Za-z0-9_]{2,63})\s*\(", body):
        calls_refs.append(m.group(1))
    for fn_m in _FILENAME_MENTION_RE.findall(body):
        calls_refs.append(fn_m)
    for uk in _UPPER_CONST_RE.findall(body):
        keys.append(uk)
    for hk in _HYPHEN_ID_RE.findall(body):
        keys.append(hk)
    for qk in _QUOTED_KEY_RE.findall(body):
        keys.append(qk)

    nums = [_normalize_number_str(n) for n in _NUM_LITERAL_RE.findall(body)]
    boiler = _detect_boilerplate_def_names(defs)

    seg.definitions = tuple(dict.fromkeys(defs))
    seg.imports = tuple(dict.fromkeys(imports))
    seg.calls_and_refs = tuple(dict.fromkeys(calls_refs))
    seg.constants = constants
    seg.numeric_literals = tuple(dict.fromkeys(nums))
    seg.error_and_config_keys = tuple(dict.fromkeys(keys))
    seg.boilerplate_defs = boiler


def build_context_index(
    prompt: str,
    segments: list[ContextSegment] | None = None,
) -> ContextIndex:
    """Build a deterministic structural index and bidirectional dependency graph for a long context."""
    segs = list(segments) if segments is not None else parse_context_segments(prompt)

    preamble_parts = [s.body for s in segs if s.kind == "preamble" and s.body.strip()]
    task_instructions = "\n\n".join(preamble_parts).strip()
    if not task_instructions:
        task_instructions = prompt[: min(2500, len(prompt))].strip()

    content_segs = [s for s in segs if s.kind != "preamble"]
    if not content_segs and segs:
        content_segs = list(segs)

    seg_by_id: dict[str, ContextSegment] = {}
    sym_to_segs: dict[str, list[str]] = defaultdict(list)
    sym_mentions: dict[str, list[str]] = defaultdict(list)
    const_to_vals: dict[str, list[tuple[str, str]]] = defaultdict(list)
    all_filenames: set[str] = set()
    all_symbols: set[str] = set()
    all_nums: set[str] = set()
    exec_py: dict[str, str] = {}

    stem_to_seg_ids: dict[str, list[str]] = defaultdict(list)

    for seg in content_segs:
        seg_by_id[seg.seg_id] = seg
        is_py_ok = False
        if seg.language == "python":
            is_py_ok = _analyze_python_segment(seg)
            if is_py_ok:
                exec_py[seg.seg_id] = seg.body
        if not is_py_ok:
            _analyze_generic_segment(seg)

        if seg.kind == "file":
            all_filenames.add(seg.seg_id)
            base_name = Path(seg.seg_id.split("#", 1)[0]).name
            all_filenames.add(base_name)
            stem = Path(base_name).stem
            dotted = seg.seg_id.split("#", 1)[0].replace("/", ".").rsplit(".", 1)[0]
            for alias in (seg.seg_id, base_name, stem, dotted):
                if alias:
                    stem_to_seg_ids[alias].append(seg.seg_id)

        for sym in seg.definitions:
            all_symbols.add(sym)
            if seg.seg_id not in sym_to_segs[sym]:
                sym_to_segs[sym].append(seg.seg_id)
        for ref in seg.calls_and_refs:
            if seg.seg_id not in sym_mentions[ref]:
                sym_mentions[ref].append(seg.seg_id)
        for ck, cv in seg.constants.items():
            const_to_vals[ck].append((seg.seg_id, cv))
            all_symbols.add(ck)
        for ek in seg.error_and_config_keys:
            if seg.seg_id not in sym_mentions[ek]:
                sym_mentions[ek].append(seg.seg_id)
        for num in seg.numeric_literals:
            all_nums.add(num)

    adj_out: dict[str, set[str]] = {s.seg_id: set() for s in content_segs}
    adj_in: dict[str, set[str]] = {s.seg_id: set() for s in content_segs}

    for seg in content_segs:
        sid = seg.seg_id
        for imp in seg.imports:
            for target_id in stem_to_seg_ids.get(imp, ()):
                if target_id != sid:
                    adj_out[sid].add(target_id)
                    adj_in[target_id].add(sid)
            if "." in imp:
                tail = imp.rsplit(".", 1)[-1]
                for target_id in stem_to_seg_ids.get(tail, ()):
                    if target_id != sid:
                        adj_out[sid].add(target_id)
                        adj_in[target_id].add(sid)

        for ref in seg.calls_and_refs:
            if ref in stem_to_seg_ids:
                for target_id in stem_to_seg_ids[ref]:
                    if target_id != sid:
                        adj_out[sid].add(target_id)
                        adj_in[target_id].add(sid)
            def_targets = sym_to_segs.get(ref)
            if def_targets and len(def_targets) <= 4:
                for target_id in def_targets:
                    if target_id != sid:
                        adj_out[sid].add(target_id)
                        adj_in[target_id].add(sid)

    for seg in content_segs:
        total_top_defs = len([d for d in seg.definitions if "." not in d])
        if (
            total_top_defs >= 6
            and len(seg.boilerplate_defs) / max(1, total_top_defs) >= 0.75
            and len(adj_out[seg.seg_id]) == 0
            and len(adj_in[seg.seg_id]) == 0
        ):
            seg.is_likely_boilerplate = True

    return ContextIndex(
        prompt=prompt,
        task_instructions=task_instructions,
        segments=content_segs,
        segment_by_id=seg_by_id,
        symbol_to_segments=dict(sym_to_segs),
        symbol_mentions=dict(sym_mentions),
        constant_to_values=dict(const_to_vals),
        adjacency_out=adj_out,
        adjacency_in=adj_in,
        all_filenames=all_filenames,
        all_symbols=all_symbols,
        all_numeric_values=all_nums,
        executable_python_segments=exec_py,
    )


def _trim_python_boilerplate_defs(
    seg: ContextSegment,
    *,
    keep_symbols: set[str],
) -> tuple[str, bool]:
    """Surgically omit unreferenced numbered-boilerplate helper defs inside an oversized Python file."""
    if seg.language != "python" or not seg.boilerplate_defs:
        return seg.content, False
    boiler_set = set(seg.boilerplate_defs) - keep_symbols
    if not boiler_set:
        return seg.content, False
    try:
        tree = ast.parse(seg.body)
    except SyntaxError:
        return seg.content, False

    lines = seg.body.splitlines(keepends=True)
    drop_ranges: list[tuple[int, int]] = []
    omitted_count = 0
    for nd in tree.body:
        if (
            isinstance(nd, (ast.FunctionDef, ast.AsyncFunctionDef))
            and nd.name in boiler_set
            and getattr(nd, "lineno", None) is not None
            and getattr(nd, "end_lineno", None) is not None
        ):
            drop_ranges.append((int(nd.lineno), int(nd.end_lineno)))
            omitted_count += 1

    if not drop_ranges:
        return seg.content, False

    drop_ranges.sort()
    kept_parts: list[str] = []
    cur_line = 1
    for start_l, end_l in drop_ranges:
        if cur_line < start_l:
            kept_parts.append("".join(lines[cur_line - 1 : start_l - 1]))
        cur_line = max(cur_line, end_l + 1)
    if cur_line <= len(lines):
        kept_parts.append("".join(lines[cur_line - 1 :]))

    trimmed_body = "".join(kept_parts).strip()
    header_line = seg.content.splitlines()[0] if seg.content.splitlines() else f"# === FILE: {seg.seg_id} ==="
    notice = f"# ... [{omitted_count} unrelated repetitive helper functions omitted] ..."
    return f"{header_line}\n{trimmed_body}\n{notice}", True


def _extract_query_tokens(text: str) -> tuple[set[str], set[str], set[str], set[str]]:
    """Extract (filenames, explicit_symbols, quoted_keys, rare_keywords) from a question or candidate."""
    filenames = set(_FILENAME_MENTION_RE.findall(text or ""))
    basenames = {Path(f).name for f in filenames}
    filenames |= basenames

    explicit_syms: set[str] = set()
    for bt in _BACKTICK_TOKEN_RE.findall(text or ""):
        bt_s = bt.strip()
        if re.match(r"^[A-Za-z_][A-Za-z0-9_.]{1,80}$", bt_s):
            explicit_syms.add(bt_s)
            if "." in bt_s:
                explicit_syms.add(bt_s.rsplit(".", 1)[-1])
        else:
            for sub in _SNAKE_OR_CAMEL_RE.findall(bt_s):
                explicit_syms.add(sub)
            for fn in _FILENAME_MENTION_RE.findall(bt_s):
                filenames.add(fn)
                filenames.add(Path(fn).name)
    for sc in _SNAKE_OR_CAMEL_RE.findall(text or ""):
        explicit_syms.add(sc)
    for uc in _UPPER_CONST_RE.findall(text or ""):
        explicit_syms.add(uc)

    quoted_keys = set(_QUOTED_KEY_RE.findall(text or "")) | set(_HYPHEN_ID_RE.findall(text or ""))

    keywords: set[str] = set()
    for w in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,40}", (text or "").lower()):
        if w not in _STOPWORDS:
            keywords.add(w)
            if "_" in w:
                for part in w.split("_"):
                    if len(part) >= 3 and part not in _STOPWORDS:
                        keywords.add(part)

    return filenames, explicit_syms, quoted_keys, keywords


def _build_compact_index_map(index: ContextIndex, *, max_chars: int = 2400) -> str:
    """Build a compact deterministic directory/topology map of the full corpus."""
    lines = ["[Deterministic Repository / Context Index Map]"]
    total = len(lines[0]) + 1
    for seg in index.segments:
        non_boiler = [
            d for d in seg.definitions
            if "." not in d and d not in seg.boilerplate_defs
        ]
        defs_preview = ", ".join(non_boiler[:6])
        if len(non_boiler) > 6:
            defs_preview += f" (+{len(non_boiler) - 6})"
        elif not defs_preview and seg.boilerplate_defs:
            defs_preview = f"{len(seg.boilerplate_defs)} repetitive helpers"
        deps = sorted(index.adjacency_out.get(seg.seg_id, ()))
        deps_str = f" -> imports[{', '.join(deps[:4])}]" if deps else ""
        tag = " [boilerplate]" if seg.is_likely_boilerplate else ""
        entry = f"- {seg.seg_id} ({seg.est_tokens} tok){tag}: {defs_preview}{deps_str}"
        if total + len(entry) + 1 > max_chars:
            lines.append(f"- ... ({len(index.segments) - len(lines) + 1} more segments)")
            break
        lines.append(entry)
        total += len(entry) + 1
    return "\n".join(lines)


def slice_relevant_segments_for_specialist(
    prompt_or_index: str | ContextIndex,
    question: str = "",
    *,
    candidate_texts: Sequence[str] = (),
    max_chars: int = 42000,
    max_hops: int = 2,
    include_index_map: bool = True,
) -> SpecialistSliceResult:
    """Extract a focused, verbatim high-recall multi-hop slice fitting inside specialist context.

    Uses deterministic filename/symbol/key/IDF seeding from BOTH the user question AND
    optional Wave-1 candidate hypotheses, then expands 1-2 hops along both outgoing
    (callees/imports) and incoming (callers/consumers) dependency edges.
    """
    index = (
        prompt_or_index
        if isinstance(prompt_or_index, ContextIndex)
        else build_context_index(prompt_or_index)
    )
    eff_question = (question or index.task_instructions or "").strip()
    orig_chars = len(index.prompt)

    if orig_chars <= max_chars:
        all_ids = [s.seg_id for s in index.segments]
        return SpecialistSliceResult(
            sliced_prompt=index.prompt,
            included_segments=all_ids,
            omitted_segments=[],
            seed_segments=all_ids,
            expanded_segments=[],
            trimmed_segments=[],
            original_chars=orig_chars,
            sliced_chars=orig_chars,
            est_sliced_tokens=estimate_prompt_tokens(index.prompt),
            coverage_notes=["full_prompt_fits_within_budget"],
        )

    q_files, q_syms, q_keys, q_kws = _extract_query_tokens(eff_question)
    cand_files: set[str] = set()
    cand_syms: set[str] = set()
    cand_keys: set[str] = set()
    for ct in candidate_texts or ():
        if not ct:
            continue
        cf, cs, ck, _ = _extract_query_tokens(ct)
        cand_files |= cf
        cand_syms |= cs
        cand_keys |= ck
        parsed = _extract_json_dict(ct)
        if isinstance(parsed, dict):
            for k, v in parsed.items():
                if isinstance(v, str) and v.strip():
                    vs = v.strip()
                    if any(tok in k.lower() for tok in ("file", "path", "module")):
                        cand_files.add(vs)
                        cand_files.add(Path(vs).name)
                    elif any(tok in k.lower() for tok in ("func", "symbol", "method", "class")):
                        cand_syms.add(vs)

    all_seed_files = q_files | cand_files
    all_seed_syms = q_syms | cand_syms
    all_seed_keys = q_keys | cand_keys

    n_segs = max(1, len(index.segments))
    kw_df: Counter[str] = Counter()
    seg_body_low: dict[str, str] = {}
    for seg in index.segments:
        low = seg.body.lower()
        seg_body_low[seg.seg_id] = low
        for kw in q_kws:
            if kw in low:
                kw_df[kw] += 1

    direct_scores: dict[str, float] = {}
    for seg in index.segments:
        sid = seg.seg_id
        base_name = Path(sid.split("#", 1)[0]).name
        score = 0.0

        if sid in q_files or base_name in q_files:
            score += 24.0
        if sid in cand_files or base_name in cand_files:
            score += 18.0

        def_set = set(seg.definitions)
        for sym in all_seed_syms:
            if sym in def_set:
                score += 14.0 if sym in q_syms else 12.0
            elif sid in index.symbol_mentions.get(sym, ()):
                score += 4.5

        key_set = set(seg.error_and_config_keys) | set(seg.constants.keys())
        for qk in all_seed_keys:
            if qk in key_set or (len(qk) >= 3 and qk in seg.body):
                df = max(1, len(index.symbol_mentions.get(qk, ())) or 1)
                idf = math.log(1.0 + n_segs / float(df))
                score += min(10.0, 3.5 * idf)

        kw_score = 0.0
        low = seg_body_low[sid]
        for kw in q_kws:
            df = kw_df.get(kw, 0)
            if df > 0 and kw in low:
                idf = math.log(1.0 + n_segs / float(df))
                kw_score += idf
        score += min(12.0, kw_score * 1.4)

        if seg.is_likely_boilerplate and score < 15.0:
            score *= 0.20

        if score > 0.0:
            direct_scores[sid] = score

    sorted_direct = sorted(direct_scores.items(), key=lambda kv: kv[1], reverse=True)
    seed_ids = [sid for sid, sc in sorted_direct if sc >= 4.0]
    if not seed_ids and sorted_direct:
        seed_ids = [sid for sid, _ in sorted_direct[:3]]
    seed_set = set(seed_ids)

    combined_scores: dict[str, float] = dict(direct_scores)
    expanded_set: set[str] = set()
    queue: deque[tuple[str, int, float]] = deque(
        (sid, 0, max(6.0, combined_scores.get(sid, 6.0))) for sid in seed_ids
    )
    best_depth: dict[str, int] = {sid: 0 for sid in seed_ids}

    while queue:
        cur_id, depth, cur_score = queue.popleft()
        if depth >= max(0, int(max_hops)):
            continue
        next_depth = depth + 1
        for nxt in index.adjacency_out.get(cur_id, ()):
            propagated = cur_score * (0.72 if next_depth == 1 else 0.50)
            if propagated > combined_scores.get(nxt, 0.0):
                combined_scores[nxt] = max(combined_scores.get(nxt, 0.0), propagated)
            else:
                combined_scores[nxt] = combined_scores.get(nxt, 0.0) + propagated * 0.25
            if nxt not in seed_set:
                expanded_set.add(nxt)
            if next_depth < best_depth.get(nxt, 99):
                best_depth[nxt] = next_depth
                queue.append((nxt, next_depth, propagated))
        for prv in index.adjacency_in.get(cur_id, ()):
            propagated = cur_score * (0.68 if next_depth == 1 else 0.45)
            if propagated > combined_scores.get(prv, 0.0):
                combined_scores[prv] = max(combined_scores.get(prv, 0.0), propagated)
            else:
                combined_scores[prv] = combined_scores.get(prv, 0.0) + propagated * 0.25
            if prv not in seed_set:
                expanded_set.add(prv)
            if next_depth < best_depth.get(prv, 99):
                best_depth[prv] = next_depth
                queue.append((prv, next_depth, propagated))

    orig_order = {s.seg_id: idx for idx, s in enumerate(index.segments)}
    ranked_segs = sorted(
        index.segments,
        key=lambda s: (
            round(combined_scores.get(s.seg_id, 0.0), 4),
            not s.is_likely_boilerplate,
            -orig_order[s.seg_id],
        ),
        reverse=True,
    )

    header_parts: list[str] = [eff_question]
    if include_index_map and len(index.segments) >= 2:
        map_budget = min(2400, max(600, max_chars // 10))
        header_parts.append(_build_compact_index_map(index, max_chars=map_budget))
    header_parts.append(
        "[Verbatim High-Recall Context Slice — includes direct matches + 1-2 hop dependency neighbors]"
    )
    prefix_blob = "\n\n".join(p for p in header_parts if p).strip()
    remaining_chars = max_chars - len(prefix_blob) - 4

    selected_blocks: list[tuple[int, str, str]] = []
    trimmed_ids: list[str] = []
    coverage_notes: list[str] = []
    keep_syms = all_seed_syms | all_seed_keys

    if remaining_chars <= 200:
        coverage_notes.append("instructions_near_budget_limit")
        sliced_prompt = prefix_blob[:max_chars]
        return SpecialistSliceResult(
            sliced_prompt=sliced_prompt,
            included_segments=[],
            omitted_segments=[s.seg_id for s in index.segments],
            seed_segments=sorted(seed_set),
            expanded_segments=sorted(expanded_set),
            trimmed_segments=[],
            original_chars=orig_chars,
            sliced_chars=len(sliced_prompt),
            est_sliced_tokens=estimate_prompt_tokens(sliced_prompt),
            coverage_notes=coverage_notes,
        )

    for seg in ranked_segs:
        sc = combined_scores.get(seg.seg_id, 0.0)
        if seg.is_likely_boilerplate and sc < 15.0 and selected_blocks:
            continue
        candidate_text = seg.content
        was_trimmed = False
        if len(candidate_text) + 2 > remaining_chars:
            trimmed_text, did_trim = _trim_python_boilerplate_defs(seg, keep_symbols=keep_syms)
            if did_trim and len(trimmed_text) + 2 <= remaining_chars:
                candidate_text = trimmed_text
                was_trimmed = True
            else:
                continue
        selected_blocks.append((orig_order[seg.seg_id], seg.seg_id, candidate_text))
        remaining_chars -= len(candidate_text) + 2
        if was_trimmed:
            trimmed_ids.append(seg.seg_id)

    selected_blocks.sort(key=lambda item: item[0])
    included_ids = [sid for _, sid, _ in selected_blocks]
    included_set = set(included_ids)
    omitted_ids = [s.seg_id for s in index.segments if s.seg_id not in included_set]

    if selected_blocks:
        sliced_prompt = prefix_blob + "\n\n" + "\n\n".join(txt for _, _, txt in selected_blocks)
    else:
        top_seg = ranked_segs[0]
        trimmed_text, did_trim = _trim_python_boilerplate_defs(top_seg, keep_symbols=keep_syms)
        snippet = trimmed_text if did_trim else top_seg.content
        if len(snippet) > remaining_chars:
            half = max(200, (remaining_chars - 60) // 2)
            snippet = snippet[:half] + "\n# ... [trimmed to fit specialist window] ...\n" + snippet[-half:]
            trimmed_ids.append(top_seg.seg_id)
        included_ids = [top_seg.seg_id]
        omitted_ids = [s.seg_id for s in index.segments if s.seg_id != top_seg.seg_id]
        sliced_prompt = prefix_blob + "\n\n" + snippet

    if omitted_ids:
        coverage_notes.append(f"included={len(included_ids)}/{len(index.segments)} segments")
    if trimmed_ids:
        coverage_notes.append(f"boilerplate_trimmed={','.join(trimmed_ids)}")

    return SpecialistSliceResult(
        sliced_prompt=sliced_prompt,
        included_segments=included_ids,
        omitted_segments=omitted_ids,
        seed_segments=[s for s in included_ids if s in seed_set] or sorted(seed_set),
        expanded_segments=[s for s in included_ids if s in expanded_set],
        trimmed_segments=trimmed_ids,
        original_chars=orig_chars,
        sliced_chars=len(sliced_prompt),
        est_sliced_tokens=estimate_prompt_tokens(sliced_prompt),
        coverage_notes=coverage_notes,
    )


def slice_for_context_window(
    prompt_or_index: str | ContextIndex,
    max_context: int,
    *,
    question: str = "",
    candidate_texts: Sequence[str] = (),
    min_completion: int = 2048,
    safety_margin: int = 1024,
    max_hops: int = 2,
) -> SpecialistSliceResult:
    """Convenience wrapper sizing a verbatim high-recall slice cleanly for any `max_context`."""
    input_tok_budget = max(2048, int(max_context) - max(1024, int(min_completion)) - max(512, int(safety_margin)))
    max_chars = max(6000, int(input_tok_budget * 2.15))
    return slice_relevant_segments_for_specialist(
        prompt_or_index,
        question=question,
        candidate_texts=candidate_texts,
        max_chars=max_chars,
        max_hops=max_hops,
        include_index_map=True,
    )


# ---------------------------------------------------------------------------
# 3. Programmatic Evidence Grounding, Prompt Equations & Sandbox Probe
# ---------------------------------------------------------------------------

def extract_prompt_input_bindings(task_instructions: str) -> dict[str, Any]:
    """Generically extract concrete `param=literal` test inputs from task instructions."""
    bindings: dict[str, Any] = {}
    if not task_instructions:
        return bindings
    pat = re.compile(
        r"(?:[`(\s,]|^)([A-Za-z_][A-Za-z0-9_]{1,40})\s*=\s*"
        r"(?:'([^'\n]{1,64})'|\"([^\"\n]{1,64})\"|(-?\d[\d_]*(?:\.\d+)?|True|False|None)\b)"
    )
    for m in pat.finditer(task_instructions):
        k = m.group(1)
        if k.lower() in ("return", "json", "http", "https"):
            continue
        if m.group(2) is not None:
            bindings[k] = m.group(2)
        elif m.group(3) is not None:
            bindings[k] = m.group(3)
        elif m.group(4) is not None:
            try:
                bindings[k] = ast.literal_eval(m.group(4))
            except Exception:
                continue
    return bindings


def extract_prompt_equations(task_instructions: str) -> list[tuple[str, str]]:
    """Generically extract explicit algebraic equations like `net = amount - fee - penalty`."""
    equations: list[tuple[str, str]] = []
    if not task_instructions:
        return equations
    seen: set[tuple[str, str]] = set()
    candidates = _BACKTICK_TOKEN_RE.findall(task_instructions)
    for ln in task_instructions.splitlines():
        if "=" in ln and any(op in ln for op in ("+", "-", "*", "/")):
            candidates.append(ln.strip())
    eq_re = re.compile(
        r"\b([A-Za-z_][A-Za-z0-9_]{1,48})\s*=\s*([A-Za-z0-9_.\s+\-*/%()]{3,140})"
    )
    for chunk in candidates:
        for m in eq_re.finditer(chunk):
            lhs = m.group(1).strip()
            rhs = m.group(2).strip().rstrip(".,;:")
            if not any(op in rhs for op in ("+", "-", "*", "/")):
                continue
            try:
                expr_ast = ast.parse(rhs, mode="eval")
            except SyntaxError:
                continue
            names_in_rhs = [nd.id for nd in ast.walk(expr_ast) if isinstance(nd, ast.Name)]
            if not names_in_rhs:
                continue
            if lhs in names_in_rhs:
                continue
            key = (lhs, rhs)
            if key not in seen:
                seen.add(key)
                equations.append(key)
    return equations


def _safe_eval_arithmetic_expr(expr: str, env: Mapping[str, Any]) -> float | int | None:
    """Safely evaluate a pure arithmetic AST expression against numeric bindings."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    _safe_funcs = {"min": min, "max": max, "abs": abs, "round": round}

    def _eval(node: ast.AST) -> float | int:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return node.value
        if isinstance(node, ast.Name):
            if node.id not in env:
                raise KeyError(node.id)
            v = env[node.id]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise TypeError(node.id)
            return v
        if isinstance(node, ast.UnaryOp):
            v = _eval(node.operand)
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.USub):
                return -v
            raise ValueError("unsupported unary op")
        if isinstance(node, ast.BinOp):
            left = _eval(node.left)
            right = _eval(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                return left / right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
            if isinstance(node.op, ast.Mod):
                return left % right
            if isinstance(node.op, ast.Pow):
                if abs(right) > 32:
                    raise ValueError("exponent too large")
                return left ** right
            raise ValueError("unsupported binop")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _safe_funcs:
            args = [_eval(a) for a in node.args]
            return _safe_funcs[node.func.id](*args)
        raise ValueError("unsupported ast node")

    try:
        res = _eval(tree)
        if isinstance(res, float) and not math.isfinite(res):
            return None
        return res
    except Exception:
        return None


def extract_expected_json_keys(task_instructions: str) -> list[str]:
    """Extract explicitly requested JSON schema keys from prompt instructions (if specified)."""
    if not task_instructions:
        return []
    keys: list[str] = []
    for m in re.finditer(r"\{[^{}\n]{8,600}\}", task_instructions):
        blob = m.group(0)
        found = re.findall(r'"([A-Za-z_][A-Za-z0-9_]{1,48})"\s*:', blob)
        if len(found) >= 2:
            for k in found:
                if k not in keys:
                    keys.append(k)
    if keys:
        return keys
    if re.search(r"\b(?:keys?|fields?|schema)\b", task_instructions, re.IGNORECASE):
        for m in re.finditer(r"^[ \t]*[-*][ \t]+`([A-Za-z_][A-Za-z0-9_]{1,48})`\s*:", task_instructions, re.MULTILINE):
            if m.group(1) not in keys:
                keys.append(m.group(1))
    return keys


@dataclass
class CandidateEvidenceReport:
    candidate_id: str
    source_family: str
    parsed_json: dict[str, Any] | None
    verified_files: list[str] = field(default_factory=list)
    hallucinated_files: list[str] = field(default_factory=list)
    verified_symbols: list[str] = field(default_factory=list)
    hallucinated_symbols: list[str] = field(default_factory=list)
    verified_colocations: list[tuple[str, str]] = field(default_factory=list)
    file_symbol_mismatches: list[tuple[str, str]] = field(default_factory=list)
    verified_quotes: list[str] = field(default_factory=list)
    unverified_quotes: list[str] = field(default_factory=list)
    arithmetic_checks_passed: list[str] = field(default_factory=list)
    arithmetic_checks_failed: list[str] = field(default_factory=list)
    constant_mismatches: list[str] = field(default_factory=list)
    schema_issues: list[str] = field(default_factory=list)
    grounding_score: float = 0.5
    issues: list[str] = field(default_factory=list)

    @property
    def critical_issue_count(self) -> int:
        return (
            len(self.hallucinated_files)
            + len(self.hallucinated_symbols)
            + len(self.file_symbol_mismatches)
            + len(self.arithmetic_checks_failed)
            + len(self.constant_mismatches)
            + len(self.schema_issues)
        )


def _resolve_segment_for_filename(index: ContextIndex, filename: str) -> ContextSegment | None:
    fn = (filename or "").strip().strip("`'\"")
    if not fn:
        return None
    if fn in index.segment_by_id:
        return index.segment_by_id[fn]
    base = Path(fn).name
    for seg in index.segments:
        if seg.seg_id == fn or Path(seg.seg_id.split("#", 1)[0]).name == base:
            return seg
        if seg.seg_id.endswith("/" + fn) or fn.endswith("/" + seg.seg_id):
            return seg
    return None


def verify_candidate_claims_against_context(
    candidate_text: str,
    prompt_or_index: str | ContextIndex,
    *,
    parsed_json: dict[str, Any] | None = None,
    candidate_id: str = "",
    source_family: str = "primary",
) -> CandidateEvidenceReport:
    """Deterministically verify a candidate's cited files, symbols, quotes, constants, and arithmetic."""
    index = (
        prompt_or_index
        if isinstance(prompt_or_index, ContextIndex)
        else build_context_index(prompt_or_index)
    )
    text = (candidate_text or "").strip()
    obj = parsed_json if isinstance(parsed_json, dict) else _extract_json_dict(text)
    report = CandidateEvidenceReport(
        candidate_id=candidate_id,
        source_family=source_family,
        parsed_json=obj,
    )

    if not text:
        report.grounding_score = 0.0
        report.issues.append("empty_candidate")
        return report

    corpus_text = "\n".join(s.content for s in index.segments)
    corpus_norm_ws = re.sub(r"\s+", " ", corpus_text)
    instr_files = set(_FILENAME_MENTION_RE.findall(index.task_instructions))
    instr_files |= {Path(f).name for f in instr_files}

    claimed_files: list[str] = []
    claimed_symbols: list[str] = []
    file_sym_pairs: list[tuple[str, str]] = []

    if isinstance(obj, dict):
        expected_keys = extract_expected_json_keys(index.task_instructions)
        for ek in expected_keys:
            if ek not in obj:
                report.schema_issues.append(f"missing_key:{ek}")
            else:
                val = obj[ek]
                if val is None or (isinstance(val, str) and val.strip().lower() in _PLACEHOLDER_VALUES):
                    report.schema_issues.append(f"placeholder_or_empty:{ek}")

        def _inspect_dict(d: Mapping[str, Any]) -> None:
            local_files: dict[str, str] = {}
            local_syms: dict[str, str] = {}
            for k, v in d.items():
                kl = str(k).lower()
                if isinstance(v, str) and v.strip():
                    vs = v.strip()
                    if any(tok in kl for tok in ("file", "path", "module")):
                        claimed_files.append(vs)
                        pref = re.sub(r"_?(?:file|filepath|filename|path|module)$", "", kl)
                        local_files[pref] = vs
                    elif any(tok in kl for tok in ("func", "function", "symbol", "method", "class")):
                        claimed_symbols.append(vs)
                        pref = re.sub(r"_?(?:func|function|symbol|method|class)$", "", kl)
                        local_syms[pref] = vs
                elif isinstance(v, dict):
                    _inspect_dict(v)
                elif isinstance(v, list):
                    for item in v:
                        if isinstance(item, dict):
                            _inspect_dict(item)
            for pref, fval in local_files.items():
                if pref in local_syms:
                    file_sym_pairs.append((fval, local_syms[pref]))

        _inspect_dict(obj)

        prompt_bindings = extract_prompt_input_bindings(index.task_instructions)
        equations = extract_prompt_equations(index.task_instructions)
        eval_env: dict[str, Any] = dict(prompt_bindings)
        for k, v in obj.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                eval_env[k] = v
        for lhs, rhs in equations:
            if lhs in obj and isinstance(obj[lhs], (int, float)) and not isinstance(obj[lhs], bool):
                expected = _safe_eval_arithmetic_expr(rhs, eval_env)
                if expected is not None:
                    actual = obj[lhs]
                    ok = (
                        actual == expected
                        if isinstance(actual, int) and isinstance(expected, int)
                        else abs(float(actual) - float(expected)) <= 1e-6 * max(1.0, abs(float(expected)))
                    )
                    if ok:
                        report.arithmetic_checks_passed.append(f"{lhs}=={rhs} ({actual})")
                    else:
                        report.arithmetic_checks_failed.append(
                            f"{lhs}={actual} violates `{lhs} = {rhs}` (expected {expected})"
                        )

    for fn in _FILENAME_MENTION_RE.findall(text):
        claimed_files.append(fn)

    for m in re.finditer(
        rf"([A-Za-z0-9_./-]+\.{_CODE_EXT_PATTERN})(?::|::|\s+in\s+function\s+)([A-Za-z_][A-Za-z0-9_]{2,63})\b",
        text,
    ):
        file_sym_pairs.append((m.group(1), m.group(2)))
        claimed_symbols.append(m.group(2))
    for m in re.finditer(
        rf"`([A-Za-z_][A-Za-z0-9_]{{2,63}})`\s+(?:(?:is|was|lives|defined|located|found)\s+)?(?:in|inside|from)\s+`?([A-Za-z0-9_./-]+\.{_CODE_EXT_PATTERN})`?",
        text,
    ):
        file_sym_pairs.append((m.group(2), m.group(1)))
        claimed_symbols.append(m.group(1))

    for bt in _BACKTICK_TOKEN_RE.findall(text):
        bt_s = bt.strip()
        if re.match(r"^[A-Za-z_][A-Za-z0-9_]{2,63}$", bt_s):
            if "_" in bt_s or re.search(r"[a-z][A-Z]", bt_s):
                if bt_s not in (obj.keys() if isinstance(obj, dict) else ()):
                    claimed_symbols.append(bt_s)
        elif len(bt_s) >= 14 and any(ch in bt_s for ch in ("(", "=", "[", "return ", "if ", "def ")):
            norm_q = re.sub(r"\s+", " ", bt_s)
            if norm_q in corpus_norm_ws or bt_s in corpus_text or bt_s in index.task_instructions:
                report.verified_quotes.append(bt_s[:100])
            else:
                pos_q = text.find(bt_s)
                ctx_before = text[max(0, pos_q - 45) : pos_q].lower() if pos_q >= 0 else ""
                if not any(w in ctx_before for w in ("fix", "correct", "should be", "replace", "instead of")):
                    report.unverified_quotes.append(bt_s[:100])

    for fn in dict.fromkeys(claimed_files):
        base = Path(fn).name
        if fn in index.all_filenames or base in index.all_filenames or _resolve_segment_for_filename(index, fn) is not None:
            report.verified_files.append(fn)
        elif fn not in instr_files and base not in instr_files and index.all_filenames:
            report.hallucinated_files.append(fn)

    for sym in dict.fromkeys(claimed_symbols):
        if sym in index.all_symbols or re.search(rf"\b{re.escape(sym)}\b", corpus_text):
            report.verified_symbols.append(sym)
        elif not re.search(rf"\b{re.escape(sym)}\b", index.task_instructions):
            report.hallucinated_symbols.append(sym)

    seen_pairs: set[tuple[str, str]] = set()
    for fn, sym in file_sym_pairs:
        pair = (fn, sym)
        if pair in seen_pairs:
            continue
        seen_pairs.add(pair)
        seg = _resolve_segment_for_filename(index, fn)
        if seg is None:
            if index.all_filenames:
                report.file_symbol_mismatches.append((fn, sym))
            continue
        if sym in seg.definitions or re.search(rf"\b{re.escape(sym)}\b", seg.body):
            report.verified_colocations.append((fn, sym))
        else:
            report.file_symbol_mismatches.append((fn, sym))

    for m in re.finditer(r"\b([A-Z][A-Z0-9_]{2,48})\s*(?:==|=|:)\s*(-?\d[\d_]*(?:\.\d+)?)\b", text):
        cname, claimed_val = m.group(1), _normalize_number_str(m.group(2))
        known = index.constant_to_values.get(cname)
        if known:
            known_vals = {_normalize_number_str(v) for _, v in known}
            if claimed_val not in known_vals:
                report.constant_mismatches.append(
                    f"{cname}={claimed_val} contradicts source ({','.join(sorted(known_vals))})"
                )

    has_claims = bool(
        report.verified_files
        or report.hallucinated_files
        or report.verified_symbols
        or report.hallucinated_symbols
        or report.verified_colocations
        or report.file_symbol_mismatches
        or report.arithmetic_checks_passed
        or report.arithmetic_checks_failed
    )
    score = 0.65 if has_claims else 0.55

    tot_files = len(report.verified_files) + len(report.hallucinated_files)
    if tot_files > 0:
        score += 0.12 * (len(report.verified_files) / tot_files)
    tot_syms = len(report.verified_symbols) + len(report.hallucinated_symbols)
    if tot_syms > 0:
        score += 0.12 * (len(report.verified_symbols) / tot_syms)
    tot_coloc = len(report.verified_colocations) + len(report.file_symbol_mismatches)
    if tot_coloc > 0:
        score += 0.08 * (len(report.verified_colocations) / tot_coloc)
    if report.verified_quotes and not report.unverified_quotes:
        score += 0.04
    if report.arithmetic_checks_passed and not report.arithmetic_checks_failed:
        score += 0.07
    if isinstance(obj, dict) and not report.schema_issues:
        score += 0.04

    score -= 0.28 * len(report.hallucinated_files)
    score -= 0.24 * len(report.hallucinated_symbols)
    score -= 0.26 * len(report.file_symbol_mismatches)
    score -= 0.32 * len(report.arithmetic_checks_failed)
    score -= 0.22 * len(report.constant_mismatches)
    score -= 0.18 * len(report.schema_issues)
    score -= min(0.20, 0.07 * len(report.unverified_quotes))

    report.grounding_score = round(max(0.0, min(1.0, score)), 4)

    for hf in report.hallucinated_files:
        report.issues.append(f"hallucinated_file:{hf}")
    for hs in report.hallucinated_symbols:
        report.issues.append(f"hallucinated_symbol:{hs}")
    for fn, sym in report.file_symbol_mismatches:
        report.issues.append(f"file_symbol_mismatch:{sym} not in {fn}")
    for af in report.arithmetic_checks_failed:
        report.issues.append(f"arithmetic_error:{af}")
    for cm in report.constant_mismatches:
        report.issues.append(f"constant_mismatch:{cm}")
    for si in report.schema_issues:
        report.issues.append(f"schema:{si}")
    for uq in report.unverified_quotes[:3]:
        report.issues.append(f"unverified_quote:{uq}")

    return report


# ---------------------------------------------------------------------------
# 4. Sandboxed Verification Python REPL Probe
# ---------------------------------------------------------------------------

@dataclass
class SandboxProbeResult:
    ok: bool
    loaded_modules: list[str] = field(default_factory=list)
    failed_modules: dict[str, str] = field(default_factory=dict)
    observed_calls: list[dict[str, Any]] = field(default_factory=list)
    custom_stdout: str = ""
    custom_json: dict[str, Any] | None = None
    stderr: str = ""
    summary_text: str = ""


def _topological_python_modules(index: ContextIndex) -> list[tuple[str, str, str]]:
    """Return `[(seg_id, mod_name, source), ...]` sorted so dependencies load before importers."""
    py_ids = [s.seg_id for s in index.segments if s.seg_id in index.executable_python_segments]
    py_set = set(py_ids)
    orig_rank = {sid: i for i, sid in enumerate(py_ids)}

    indeg: dict[str, int] = {sid: 0 for sid in py_ids}
    dependents: dict[str, list[str]] = defaultdict(list)
    for sid in py_ids:
        for dep in index.adjacency_out.get(sid, ()):
            if dep in py_set and dep != sid:
                indeg[sid] += 1
                dependents[dep].append(sid)

    ready = sorted([sid for sid in py_ids if indeg[sid] == 0], key=lambda x: orig_rank[x])
    ordered: list[str] = []
    while ready:
        cur = ready.pop(0)
        ordered.append(cur)
        for nxt in dependents.get(cur, ()):
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                ready.append(nxt)
                ready.sort(key=lambda x: orig_rank[x])

    seen = set(ordered)
    for sid in py_ids:
        if sid not in seen:
            ordered.append(sid)

    out: list[tuple[str, str, str]] = []
    for sid in ordered:
        base = Path(sid.split("#", 1)[0]).stem
        mod_name = re.sub(r"[^A-Za-z0-9_]", "_", base)
        out.append((sid, mod_name, index.executable_python_segments[sid]))
    return out


def build_verification_probe_code(
    index: ContextIndex,
    *,
    input_bindings: Mapping[str, Any] | None = None,
    target_seg_ids: Sequence[str] | None = None,
    extra_script: str = "",
) -> str:
    """Build a standalone sandbox Python script mounting parsed modules in `sys.modules`."""
    ordered_mods = _topological_python_modules(index)
    bindings = dict(input_bindings) if input_bindings is not None else extract_prompt_input_bindings(index.task_instructions)
    target_set = set(target_seg_ids) if target_seg_ids is not None else {
        s.seg_id for s in index.segments if not s.is_likely_boilerplate
    }
    # Include target_set plus transitive imports (skip unrelated isolated boilerplate to keep probe fast & compact)
    mount_set = set(target_set)
    if not extra_script.strip():
        stack = list(mount_set)
        while stack:
            cur = stack.pop()
            for dep in index.adjacency_out.get(cur, ()):
                if dep not in mount_set:
                    mount_set.add(dep)
                    stack.append(dep)
    else:
        mount_set = {sid for sid, _, _ in ordered_mods}

    payload_mods = [
        {
            "seg_id": sid,
            "mod_name": mod_name,
            "source": src,
            "boiler": list(index.segment_by_id[sid].boilerplate_defs) if sid in index.segment_by_id else [],
            "probe_calls": sid in target_set,
        }
        for sid, mod_name, src in ordered_mods
        if sid in mount_set
    ]

    mods_json_lit = repr(json.dumps(payload_mods, ensure_ascii=False))
    bindings_json_lit = repr(json.dumps(bindings, ensure_ascii=False))
    extra_lit = repr(extra_script or "")

    return (
        "import inspect, io, json, sys, types\n"
        f"_MODS = json.loads({mods_json_lit})\n"
        f"_BINDINGS = json.loads({bindings_json_lit})\n"
        f"_EXTRA_SCRIPT = {extra_lit}\n"
        "_loaded = []\n"
        "_failed = {}\n"
        "_observed = []\n"
        "_mod_objs = {}\n"
        "for _item in _MODS:\n"
        "    _mn = _item['mod_name']\n"
        "    _m = types.ModuleType(_mn)\n"
        "    _m.__file__ = _item['seg_id']\n"
        "    sys.modules[_mn] = _m\n"
        "    _raw_path = _item['seg_id'].split('#', 1)[0]\n"
        "    if '/' in _raw_path:\n"
        "        _dotted = _raw_path.rsplit('.', 1)[0].replace('/', '.').strip('.')\n"
        "        _parts = [pt for pt in _dotted.split('.') if pt.isidentifier()]\n"
        "        if len(_parts) >= 2:\n"
        "            for _pi in range(1, len(_parts)):\n"
        "                _pkg_name = '.'.join(_parts[:_pi])\n"
        "                if _pkg_name not in sys.modules:\n"
        "                    _pkg_m = types.ModuleType(_pkg_name)\n"
        "                    _pkg_m.__path__ = []\n"
        "                    sys.modules[_pkg_name] = _pkg_m\n"
        "            _full_name = '.'.join(_parts)\n"
        "            sys.modules[_full_name] = _m\n"
        "            setattr(sys.modules['.'.join(_parts[:-1])], _parts[-1], _m)\n"
        "    try:\n"
        "        exec(compile(_item['source'], _item['seg_id'], 'exec'), _m.__dict__)\n"
        "        _loaded.append(_item['seg_id'])\n"
        "        _mod_objs[_item['seg_id']] = (_mn, _m, set(_item['boiler']), bool(_item['probe_calls']))\n"
        "    except Exception as _exc:\n"
        "        _failed[_item['seg_id']] = f'{type(_exc).__name__}: {_exc}'\n"
        "if _BINDINGS:\n"
        "    for _sid, (_mn, _m, _boiler, _do_probe) in _mod_objs.items():\n"
        "        if not _do_probe:\n"
        "            continue\n"
        "        for _fname, _fn in list(_m.__dict__.items()):\n"
        "            if _fname.startswith('_') or _fname in _boiler:\n"
        "                continue\n"
        "            if not inspect.isfunction(_fn) or getattr(_fn, '__module__', None) != _mn:\n"
        "                continue\n"
        "            try:\n"
        "                _sig = inspect.signature(_fn)\n"
        "            except Exception:\n"
        "                continue\n"
        "            _kw = {}\n"
        "            _ok_sig = True\n"
        "            for _pn, _param in _sig.parameters.items():\n"
        "                if _param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):\n"
        "                    continue\n"
        "                if _pn in _BINDINGS:\n"
        "                    _kw[_pn] = _BINDINGS[_pn]\n"
        "                elif _param.default is inspect.Parameter.empty:\n"
        "                    _ok_sig = False\n"
        "                    break\n"
        "            if _ok_sig and _kw:\n"
        "                try:\n"
        "                    _val = _fn(**_kw)\n"
        "                    _observed.append({\n"
        "                        'file': _sid,\n"
        "                        'module': _mn,\n"
        "                        'function': _fname,\n"
        "                        'kwargs': _kw,\n"
        "                        'result': (_val if (isinstance(_val, (int, float, bool, type(None))) or (isinstance(_val, (str, list, dict)) and len(repr(_val)) <= 300)) else repr(_val)[:300]),\n"
        "                        'error': '',\n"
        "                    })\n"
        "                except Exception as _exc:\n"
        "                    _observed.append({\n"
        "                        'file': _sid,\n"
        "                        'module': _mn,\n"
        "                        'function': _fname,\n"
        "                        'kwargs': _kw,\n"
        "                        'result': None,\n"
        "                        'error': f'{type(_exc).__name__}: {_exc}',\n"
        "                    })\n"
        "_custom_stdout = ''\n"
        "if _EXTRA_SCRIPT.strip():\n"
        "    _buf = io.StringIO()\n"
        "    _old_out = sys.stdout\n"
        "    sys.stdout = _buf\n"
        "    try:\n"
        "        exec(compile(_EXTRA_SCRIPT, '<apex_probe>', 'exec'), {'__name__': '__main__'})\n"
        "    except Exception as _exc:\n"
        "        _failed['<extra_script>'] = f'{type(_exc).__name__}: {_exc}'\n"
        "    finally:\n"
        "        sys.stdout = _old_out\n"
        "    _custom_stdout = _buf.getvalue()\n"
        "print('APEX_PROBE_JSON:' + json.dumps({\n"
        "    'loaded_modules': _loaded,\n"
        "    'failed_modules': _failed,\n"
        "    'observed_calls': _observed[:40],\n"
        "    'custom_stdout': _custom_stdout[:8000],\n"
        "}, default=str))\n"
    )


def run_context_verification_probe(
    prompt_or_index: str | ContextIndex,
    *,
    candidate_texts: Sequence[str] = (),
    extra_script: str = "",
    timeout: int = 5,
    sandbox_executor: Callable[..., Any] | None = None,
) -> SandboxProbeResult:
    """Execute parsed Python modules & optional verification script inside `apex_sandbox`."""
    index = (
        prompt_or_index
        if isinstance(prompt_or_index, ContextIndex)
        else build_context_index(prompt_or_index)
    )
    if not index.executable_python_segments and not extra_script.strip():
        return SandboxProbeResult(ok=False, summary_text="")

    target_ids: set[str] = {s.seg_id for s in index.segments if not s.is_likely_boilerplate}
    for ct in candidate_texts or ():
        cf, _, _, _ = _extract_query_tokens(ct)
        for fn in cf:
            seg = _resolve_segment_for_filename(index, fn)
            if seg is not None:
                target_ids.add(seg.seg_id)

    probe_code = build_verification_probe_code(
        index,
        target_seg_ids=sorted(target_ids),
        extra_script=extra_script,
    )

    executor = sandbox_executor or (apex_sandbox.execute if apex_sandbox is not None else None)
    if executor is None:
        return SandboxProbeResult(ok=False, stderr="sandbox_unavailable")

    try:
        proc = executor(probe_code, timeout=timeout)
    except Exception as exc:
        return SandboxProbeResult(ok=False, stderr=f"{type(exc).__name__}: {exc}")

    stdout = getattr(proc, "stdout", "") or ""
    stderr = getattr(proc, "stderr", "") or ""
    rc = int(getattr(proc, "returncode", -1))

    marker = "APEX_PROBE_JSON:"
    pos = stdout.rfind(marker)
    if rc != 0 or pos < 0:
        return SandboxProbeResult(
            ok=False,
            custom_stdout=stdout[-2000:],
            stderr=stderr[-1000:],
        )

    try:
        payload = json.loads(stdout[pos + len(marker) :].strip().splitlines()[0])
    except Exception as exc:
        return SandboxProbeResult(ok=False, stderr=f"probe_json_parse_error: {exc}")

    loaded = list(payload.get("loaded_modules") or [])
    failed = dict(payload.get("failed_modules") or {})
    observed = list(payload.get("observed_calls") or [])
    c_stdout = str(payload.get("custom_stdout") or "")
    c_json = _extract_json_dict(c_stdout) if c_stdout.strip() else None

    summary_lines: list[str] = []
    if observed:
        summary_lines.append("[Sandbox-Verified Live Module Execution on Prompt Inputs]")
        for call in observed[:25]:
            kw_s = ", ".join(f"{k}={v!r}" for k, v in (call.get("kwargs") or {}).items())
            if call.get("error"):
                summary_lines.append(f"- {call['file']}::{call['function']}({kw_s}) -> ERROR: {call['error']}")
            else:
                summary_lines.append(f"- {call['file']}::{call['function']}({kw_s}) -> {call['result']!r}")
    if c_stdout.strip():
        summary_lines.append("[Sandbox Custom Probe Output]")
        summary_lines.append(c_stdout.strip()[:2000])

    return SandboxProbeResult(
        ok=bool(loaded or c_stdout.strip()),
        loaded_modules=loaded,
        failed_modules=failed,
        observed_calls=observed,
        custom_stdout=c_stdout,
        custom_json=c_json,
        stderr=stderr[-1000:],
        summary_text="\n".join(summary_lines),
    )


# ---------------------------------------------------------------------------
# 5. Candidate Ranking (Grounding x Cross-Family Consilience x Sandbox)
# ---------------------------------------------------------------------------

@dataclass
class CandidateEntry:
    candidate_id: str
    text: str
    source_family: str = "primary"  # "primary" | "specialist" | "accent" | "repl"
    parsed_json: dict[str, Any] | None = None
    consilience_weight: float = 1.0
    finish_reason: str = "stop"


@dataclass
class RankedCandidateCluster:
    canonical_key: str
    representative: CandidateEntry
    representative_report: CandidateEvidenceReport
    members: list[CandidateEntry]
    families: list[str]
    vote_count: int
    cross_family_count: int
    avg_grounding_score: float
    sandbox_consistency_factor: float
    combined_score: float


@dataclass
class CandidateRankingResult:
    clusters: list[RankedCandidateCluster]
    reports: dict[str, CandidateEvidenceReport]
    winner: RankedCandidateCluster | None
    has_conflict: bool
    disagreed_fields: list[str]
    confidence_margin: float


def _canonical_candidate_key(entry: CandidateEntry) -> str:
    obj = entry.parsed_json if isinstance(entry.parsed_json, dict) else _extract_json_dict(entry.text)
    if isinstance(obj, dict):
        return "JSON:" + json.dumps(obj, sort_keys=True, ensure_ascii=False)
    norm = re.sub(r"\s+", " ", (entry.text or "").strip())
    return "TEXT:" + norm[:400]


def _clusters_equivalent(key_a: str, key_b: str) -> bool:
    if key_a == key_b:
        return True
    if key_a.startswith("JSON:") and key_b.startswith("JSON:") and apex_verify_guards is not None:
        try:
            return bool(apex_verify_guards.answers_equivalent(key_a[5:], key_b[5:]))
        except Exception:
            return False
    return False


def _sandbox_consistency_for_candidate(
    report: CandidateEvidenceReport,
    sandbox_probe: SandboxProbeResult | None,
) -> float:
    """Compute numeric/sandbox consistency multiplier in [0.50, 1.30]."""
    factor = 1.0
    if report.arithmetic_checks_failed:
        factor *= 0.60
    elif report.arithmetic_checks_passed:
        factor *= 1.12

    if sandbox_probe is None or not sandbox_probe.ok:
        return round(factor, 4)

    if isinstance(sandbox_probe.custom_json, dict) and isinstance(report.parsed_json, dict):
        if sandbox_probe.custom_json == report.parsed_json:
            factor *= 1.20
        else:
            overlap = set(sandbox_probe.custom_json.keys()) & set(report.parsed_json.keys())
            if overlap:
                matches = sum(1 for k in overlap if sandbox_probe.custom_json[k] == report.parsed_json[k])
                ratio = matches / len(overlap)
                factor *= 0.75 + 0.40 * ratio

    return round(max(0.50, min(1.30, factor)), 4)


def rank_long_context_candidates(
    candidates: Sequence[CandidateEntry | Mapping[str, Any] | str],
    prompt_or_index: str | ContextIndex,
    *,
    sandbox_probe: SandboxProbeResult | None = None,
) -> CandidateRankingResult:
    """Rank candidates by (evidence grounding x cross-family consilience x sandbox consistency)."""
    index = (
        prompt_or_index
        if isinstance(prompt_or_index, ContextIndex)
        else build_context_index(prompt_or_index)
    )

    entries: list[CandidateEntry] = []
    for idx, raw in enumerate(candidates or ()):
        if isinstance(raw, CandidateEntry):
            e = raw
        elif isinstance(raw, Mapping):
            e = CandidateEntry(
                candidate_id=str(raw.get("candidate_id") or f"cand_{idx + 1}"),
                text=str(raw.get("text") or ""),
                source_family=str(raw.get("source_family") or "primary"),
                parsed_json=raw.get("parsed_json") if isinstance(raw.get("parsed_json"), dict) else None,
                consilience_weight=float(raw.get("consilience_weight") or 1.0),
                finish_reason=str(raw.get("finish_reason") or "stop"),
            )
        else:
            e = CandidateEntry(candidate_id=f"cand_{idx + 1}", text=str(raw or ""))
        if not e.text.strip():
            continue
        if e.parsed_json is None:
            e.parsed_json = _extract_json_dict(e.text)
        entries.append(e)

    reports: dict[str, CandidateEvidenceReport] = {}
    for e in entries:
        reports[e.candidate_id] = verify_candidate_claims_against_context(
            e.text,
            index,
            parsed_json=e.parsed_json,
            candidate_id=e.candidate_id,
            source_family=e.source_family,
        )

    grouped: list[tuple[str, list[CandidateEntry]]] = []
    for e in entries:
        ck = _canonical_candidate_key(e)
        placed = False
        for g_key, g_members in grouped:
            if _clusters_equivalent(g_key, ck):
                g_members.append(e)
                placed = True
                break
        if not placed:
            grouped.append((ck, [e]))

    clusters: list[RankedCandidateCluster] = []
    for g_key, members in grouped:
        members_sorted = sorted(
            members,
            key=lambda m: (
                m.finish_reason != "length",
                reports[m.candidate_id].grounding_score,
                -reports[m.candidate_id].critical_issue_count,
                m.consilience_weight,
            ),
            reverse=True,
        )
        rep = members_sorted[0]
        rep_report = reports[rep.candidate_id]

        families = sorted({m.source_family for m in members})
        cross_family_cnt = len(families)
        avg_grounding = sum(reports[m.candidate_id].grounding_score for m in members) / len(members)
        sb_factor = _sandbox_consistency_for_candidate(rep_report, sandbox_probe)

        if cross_family_cnt >= 2 and rep_report.critical_issue_count == 0:
            family_factor = 1.0 + 0.35 * (cross_family_cnt - 1)
        elif cross_family_cnt >= 2:
            family_factor = 1.10
        else:
            family_factor = 1.0

        eff_weight = sum(
            max(0.5, min(2.0, m.consilience_weight)) * (0.75 if m.finish_reason == "length" else 1.0)
            for m in members
        )
        vote_factor = 1.0 + 0.22 * math.log1p(max(0.0, eff_weight - 1.0))

        crit_penalty = 0.45 ** rep_report.critical_issue_count if rep_report.critical_issue_count > 0 else 1.0

        combined = round(avg_grounding * family_factor * sb_factor * vote_factor * crit_penalty, 6)
        clusters.append(
            RankedCandidateCluster(
                canonical_key=g_key,
                representative=rep,
                representative_report=rep_report,
                members=members_sorted,
                families=families,
                vote_count=len(members),
                cross_family_count=cross_family_cnt,
                avg_grounding_score=round(avg_grounding, 4),
                sandbox_consistency_factor=sb_factor,
                combined_score=combined,
            )
        )

    clusters.sort(
        key=lambda c: (
            c.combined_score,
            c.representative_report.critical_issue_count == 0,
            c.cross_family_count,
            c.avg_grounding_score,
            c.vote_count,
        ),
        reverse=True,
    )

    winner = clusters[0] if clusters else None
    has_conflict = len(clusters) >= 2
    disagreed_fields: list[str] = []
    if len(clusters) >= 2:
        top_a = clusters[0].representative.parsed_json
        top_b = clusters[1].representative.parsed_json
        if isinstance(top_a, dict) and isinstance(top_b, dict):
            all_k = sorted(set(top_a.keys()) | set(top_b.keys()))
            for k in all_k:
                if top_a.get(k) != top_b.get(k):
                    disagreed_fields.append(k)

    if len(clusters) >= 2:
        margin = round(clusters[0].combined_score - clusters[1].combined_score, 4)
    elif len(clusters) == 1:
        margin = round(clusters[0].combined_score, 4)
    else:
        margin = 0.0

    return CandidateRankingResult(
        clusters=clusters,
        reports=reports,
        winner=winner,
        has_conflict=has_conflict,
        disagreed_fields=disagreed_fields,
        confidence_margin=margin,
    )


# ---------------------------------------------------------------------------
# 6. Evidence-Grounded Anti-Red-Herring Synthesis Prompt Builder
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class SynthesisPromptBundle:
    system: str
    user: str
    included_segments: list[str]
    disagreed_fields: list[str]
    est_tokens: int


def build_evidence_grounded_synthesis_prompt(
    prompt_or_index: str | ContextIndex,
    candidates: Sequence[CandidateEntry | Mapping[str, Any] | str],
    *,
    ranking: CandidateRankingResult | None = None,
    sandbox_probe: SandboxProbeResult | None = None,
    max_chars: int = 48000,
    require_json: bool = False,
) -> SynthesisPromptBundle:
    """Build an anti-red-herring, verbatim-grounded verification & synthesis prompt.

    Eliminates naive `prompt[:16000]` truncation by pairing the full task instructions
    with the verbatim multi-hop source slice of every file/segment cited by any candidate,
    deterministic grounding audit diagnostics, sandbox runtime evidence, and explicit
    conflict-resolution checks for disputed hops or numeric facts.
    """
    index = (
        prompt_or_index
        if isinstance(prompt_or_index, ContextIndex)
        else build_context_index(prompt_or_index)
    )
    rank = ranking or rank_long_context_candidates(candidates, index, sandbox_probe=sandbox_probe)

    cand_texts = [c.representative.text for c in rank.clusters[:4]]
    meta_reserve = min(14000, max(4500, max_chars // 3))
    slice_budget = max(8000, max_chars - meta_reserve)
    sl = slice_relevant_segments_for_specialist(
        index,
        question=index.task_instructions,
        candidate_texts=cand_texts,
        max_chars=slice_budget,
        max_hops=2,
        include_index_map=True,
    )

    cand_blocks: list[str] = []
    for idx_c, cl in enumerate(rank.clusters[:4], 1):
        rep = cl.representative
        rr = cl.representative_report
        fam_s = "+".join(cl.families)
        issues_s = "; ".join(rr.issues[:6]) if rr.issues else "NONE (all cited files/symbols/equations verified)"
        cand_blocks.append(
            f"--- Candidate Cluster #{idx_c} "
            f"(votes={cl.vote_count}, families={fam_s}, grounding={cl.avg_grounding_score:.2f}, "
            f"score={cl.combined_score:.3f}) ---\n"
            f"Deterministic Audit: {issues_s}\n"
            f"Answer:\n{rep.text[:3500]}"
        )

    conflict_lines: list[str] = []
    if rank.has_conflict:
        conflict_lines.append("[ANTI-RED-HERRING DISAGREEMENT CHECKLIST]")
        if rank.disagreed_fields:
            conflict_lines.append("Disputed fields across candidates: " + ", ".join(rank.disagreed_fields))
            if len(rank.clusters) >= 2:
                a_obj = rank.clusters[0].representative.parsed_json or {}
                b_obj = rank.clusters[1].representative.parsed_json or {}
                for k in rank.disagreed_fields[:12]:
                    conflict_lines.append(f"  - `{k}`: Cluster #1={a_obj.get(k)!r} vs Cluster #2={b_obj.get(k)!r}")
        conflict_lines.append(
            "Verify EVERY disputed hop directly against the verbatim source code/text above:\n"
            "1. Reject any red-herring module whose live implementation ALREADY obeys the spec/reference.\n"
            "2. Check exact unit conversions, divisor scales, tier/threshold caps, and inclusive vs exclusive inequalities (`<` vs `<=`, `>` vs `>=`).\n"
            "3. Reject any candidate with hallucinated files, mismatched file-symbol pairs, or equation violations.\n"
            "4. Recompute every derived integer/numeric field step-by-step from the exact constants in the verbatim slice."
        )

    sb_block = ""
    if sandbox_probe is not None and sandbox_probe.summary_text.strip():
        sb_block = "\n\n" + sandbox_probe.summary_text.strip()[:4000]

    format_rule = (
        "Output ONLY a single strictly valid JSON object matching the exact requested schema — no markdown prose outside the JSON."
        if require_json
        else "Preserve any exact output format requested by the user (JSON, exact option letter, exact counts, or structured findings)."
    )

    system_msg = (
        "You are a forensic multi-hop audit verifier and synthesizer. "
        "Base EVERY conclusion strictly on the verbatim source segments and verified sandbox runtime observations. "
        "Never trust an unverified claim or red herring just because a candidate states it fluently. "
        + format_rule
    )

    user_parts = [
        sl.sliced_prompt,
        "\n\n".join(cand_blocks),
    ]
    if sb_block:
        user_parts.append(sb_block.strip())
    if conflict_lines:
        user_parts.append("\n".join(conflict_lines))
    user_parts.append("Produce the final 100%-verified answer now:")

    user_msg = "\n\n".join(p for p in user_parts if p).strip()
    if len(user_msg) > max_chars:
        overflow = len(user_msg) - max_chars
        trimmed_slice = sl.sliced_prompt[: max(4000, len(sl.sliced_prompt) - overflow - 80)]
        user_parts[0] = trimmed_slice + "\n... [slice trimmed to synthesis cap]"
        user_msg = "\n\n".join(p for p in user_parts if p).strip()

    return SynthesisPromptBundle(
        system=system_msg,
        user=user_msg,
        included_segments=list(sl.included_segments),
        disagreed_fields=list(rank.disagreed_fields),
        est_tokens=estimate_prompt_tokens(system_msg + "\n" + user_msg),
    )


# ---------------------------------------------------------------------------
# 7. End-to-End Async Long-Context Audit Orchestrator (Clean Hook for Swarm/Server)
# ---------------------------------------------------------------------------

LONGCTX_AUDIT_ANGLES: tuple[str, ...] = (
    "Trace every cross-file dependency, constant, unit conversion, and ceiling/cap hop-by-hop verbatim from source; reject red-herring modules that already obey the spec.",
    "Audit every boundary inequality (< vs <=, > vs >=), off-by-one condition, default/grace value, and arithmetic formula independently from first principles.",
    "Work backwards from each requested output field, citing the exact defining file, function name, and line-level logic before computing final numbers.",
    "Adversarial red-herring filter: list every suspicious module, test whether its live behavior actually violates the spec, and verify only confirmed defects.",
)


@dataclass
class LongContextAuditResult:
    final_answer: str
    profile: LongContextAuditProfile
    budget: KVSafeLaneBudget
    ranking: CandidateRankingResult
    slice_result: SpecialistSliceResult | None
    sandbox_probe: SandboxProbeResult | None
    used_synthesis: bool
    monotonic_fallback: bool
    trace: list[dict[str, Any]] = field(default_factory=list)


async def run_long_context_audit_swarm(
    prompt: str,
    *,
    contract: str = "",
    primary_fn: Callable[[str, int, str, str], Awaitable[str]],
    specialist_fn: Callable[[str, str], Awaitable[str]] | None = None,
    synth_fn: Callable[[str, str], Awaitable[str]] | None = None,
    warm_prefix_fn: Callable[[], Awaitable[bool]] | None = None,
    primary_max_context: int = 65536,
    specialist_max_context: int = 24576,
    requested_lanes: int = 4,
    sandbox_executor: Callable[..., Any] | None = None,
    on_progress: Callable[[str], Awaitable[None]] | None = None,
) -> LongContextAuditResult:
    """Execute a complete KV-safe, multi-hop sliced, evidence-grounded long-context audit.

    Callback signatures:
      - `primary_fn(prompt_text, lane_idx, angle_instruction, min_effort) -> str`
      - `specialist_fn(sliced_prompt_text, angle_instruction) -> str`
      - `synth_fn(system_prompt, user_prompt) -> str`
      - `warm_prefix_fn() -> bool`
    """
    trace: list[dict[str, Any]] = []
    profile = detect_long_context_audit(prompt, contract=contract)
    index = build_context_index(prompt)
    budget = compute_kv_safe_lane_budget(
        profile.est_tokens,
        max_context=primary_max_context,
        requested_lanes=requested_lanes,
        specialist_max_context=specialist_max_context,
    )
    trace.append({"stage": "longctx_profile", "profile": profile.to_dict(), "budget": budget.to_dict()})

    async def _prog(msg: str) -> None:
        if on_progress is not None:
            res = on_progress(msg)
            if asyncio.iscoroutine(res):
                await res

    if budget.warm_prefix_first and warm_prefix_fn is not None:
        try:
            warmed = await warm_prefix_fn()
            trace.append({"stage": "longctx_warm_prefix", "ok": bool(warmed)})
        except Exception as exc:
            trace.append({"stage": "longctx_warm_prefix_err", "error": str(exc)[:200]})

    wave1_count = max(1, min(budget.total_wave_lanes, 2 if specialist_fn is not None else 3))
    await _prog(
        f"[ApexSwarm · LongCtx] Running {wave1_count} KV-safe primary lane(s) "
        f"(max_parallel={budget.safe_parallel_lanes}, effort={budget.min_reasoning_effort})...\n"
    )

    primary_prompt = prompt
    if budget.use_sliced_primary and budget.primary_slice_max_chars > 0:
        prim_slice = slice_relevant_segments_for_specialist(
            index,
            question=index.task_instructions,
            max_chars=budget.primary_slice_max_chars,
            max_hops=2,
            include_index_map=True,
        )
        primary_prompt = prim_slice.sliced_prompt
        trace.append(
            {
                "stage": "longctx_primary_ctx_slice",
                "orig_chars": prim_slice.original_chars,
                "sliced_chars": prim_slice.sliced_chars,
                "included": len(prim_slice.included_segments),
                "total": len(index.segments),
            }
        )

    candidates: list[CandidateEntry] = []
    idx_cursor = 0
    while idx_cursor < wave1_count:
        batch_end = min(wave1_count, idx_cursor + budget.safe_parallel_lanes)
        batch_coros = [
            primary_fn(
                primary_prompt,
                li,
                LONGCTX_AUDIT_ANGLES[li % len(LONGCTX_AUDIT_ANGLES)],
                budget.min_reasoning_effort,
            )
            for li in range(idx_cursor, batch_end)
        ]
        batch_outs = await asyncio.gather(*batch_coros, return_exceptions=True)
        for offset, out in enumerate(batch_outs):
            li = idx_cursor + offset
            if isinstance(out, str) and out.strip():
                candidates.append(
                    CandidateEntry(
                        candidate_id=f"primary_{li}",
                        text=out.strip(),
                        source_family="primary",
                    )
                )
        idx_cursor = batch_end

    sandbox_probe: SandboxProbeResult | None = None
    if profile.has_executable_code and index.executable_python_segments:
        sandbox_probe = await asyncio.to_thread(
            run_context_verification_probe,
            index,
            candidate_texts=[c.text for c in candidates],
            sandbox_executor=sandbox_executor,
        )
        trace.append(
            {
                "stage": "longctx_sandbox_probe",
                "ok": sandbox_probe.ok,
                "loaded_count": len(sandbox_probe.loaded_modules),
                "observed_calls": len(sandbox_probe.observed_calls),
            }
        )

    slice_res: SpecialistSliceResult | None = None
    if specialist_fn is not None:
        sb_appendix = ""
        if sandbox_probe is not None and sandbox_probe.ok and sandbox_probe.summary_text.strip():
            sb_appendix = (
                "\n\n[Deterministic Runtime Observations of Unmodified Modules — Ground Truth]\n"
                + sandbox_probe.summary_text.strip()[:2800]
            )
        spec_slice_cap = max(6000, budget.specialist_slice_max_chars - len(sb_appendix))
        slice_res = slice_relevant_segments_for_specialist(
            index,
            question=index.task_instructions,
            candidate_texts=[c.text for c in candidates],
            max_chars=spec_slice_cap,
            max_hops=2,
            include_index_map=True,
        )
        spec_prompt_payload = slice_res.sliced_prompt + sb_appendix
        await _prog(
            f"[ApexSwarm · LongCtx Specialist] Clean-room verifying {len(slice_res.included_segments)}/"
            f"{len(index.segments)} verbatim segments ({estimate_prompt_tokens(spec_prompt_payload)} est tok)...\n"
        )
        try:
            spec_out = await specialist_fn(
                spec_prompt_payload,
                LONGCTX_AUDIT_ANGLES[0],
            )
            if isinstance(spec_out, str) and spec_out.strip():
                candidates.append(
                    CandidateEntry(
                        candidate_id="specialist_0",
                        text=spec_out.strip(),
                        source_family="specialist",
                    )
                )
        except Exception as exc:
            trace.append({"stage": "longctx_specialist_err", "error": str(exc)[:200]})

    ranking = rank_long_context_candidates(candidates, index, sandbox_probe=sandbox_probe)
    trace.append(
        {
            "stage": "longctx_ranking",
            "clusters": len(ranking.clusters),
            "has_conflict": ranking.has_conflict,
            "disagreed_fields": ranking.disagreed_fields,
            "winner_score": ranking.winner.combined_score if ranking.winner else 0.0,
            "winner_families": ranking.winner.families if ranking.winner else [],
        }
    )

    if ranking.winner is None:
        return LongContextAuditResult(
            final_answer="",
            profile=profile,
            budget=budget,
            ranking=ranking,
            slice_result=slice_res,
            sandbox_probe=sandbox_probe,
            used_synthesis=False,
            monotonic_fallback=False,
            trace=trace,
        )

    win = ranking.winner
    strong_cross_family_hit = (
        win.cross_family_count >= 2
        and win.representative_report.critical_issue_count == 0
        and win.avg_grounding_score >= 0.80
        and (not ranking.has_conflict or ranking.confidence_margin >= 0.20)
    )
    unanimous_grounded_hit = (
        not ranking.has_conflict
        and win.vote_count >= 2
        and win.representative_report.critical_issue_count == 0
        and win.avg_grounding_score >= 0.82
    )

    if strong_cross_family_hit or unanimous_grounded_hit or synth_fn is None:
        trace.append({"stage": "longctx_grounded_winner_selected", "winner": win.representative.candidate_id})
        return LongContextAuditResult(
            final_answer=win.representative.text,
            profile=profile,
            budget=budget,
            ranking=ranking,
            slice_result=slice_res,
            sandbox_probe=sandbox_probe,
            used_synthesis=False,
            monotonic_fallback=False,
            trace=trace,
        )

    synth_bundle = build_evidence_grounded_synthesis_prompt(
        index,
        candidates,
        ranking=ranking,
        sandbox_probe=sandbox_probe,
        max_chars=min(48000, max(16000, int(primary_max_context * 2.2))),
        require_json=profile.requires_json_output,
    )
    await _prog(
        f"[ApexSwarm · LongCtx Verifier] Resolving {len(ranking.disagreed_fields)} disputed field(s) "
        f"with verbatim {len(synth_bundle.included_segments)}-segment evidence...\n"
    )
    synth_text = ""
    try:
        synth_text = (await synth_fn(synth_bundle.system, synth_bundle.user) or "").strip()
    except Exception as exc:
        trace.append({"stage": "longctx_synth_err", "error": str(exc)[:200]})

    if not synth_text:
        return LongContextAuditResult(
            final_answer=win.representative.text,
            profile=profile,
            budget=budget,
            ranking=ranking,
            slice_result=slice_res,
            sandbox_probe=sandbox_probe,
            used_synthesis=False,
            monotonic_fallback=True,
            trace=trace,
        )

    synth_report = verify_candidate_claims_against_context(
        synth_text,
        index,
        candidate_id="synthesizer",
        source_family="synthesizer",
    )
    win_rep = win.representative_report
    synth_degraded = (
        synth_report.critical_issue_count > win_rep.critical_issue_count
        or (
            synth_report.critical_issue_count == win_rep.critical_issue_count
            and synth_report.grounding_score + 0.05 < win_rep.grounding_score
        )
        or (profile.requires_json_output and synth_report.parsed_json is None and win_rep.parsed_json is not None)
    )
    if synth_degraded:
        trace.append(
            {
                "stage": "longctx_monotonic_guard_fallback",
                "synth_issues": synth_report.issues,
                "synth_score": synth_report.grounding_score,
                "winner_score": win_rep.grounding_score,
            }
        )
        return LongContextAuditResult(
            final_answer=win.representative.text,
            profile=profile,
            budget=budget,
            ranking=ranking,
            slice_result=slice_res,
            sandbox_probe=sandbox_probe,
            used_synthesis=True,
            monotonic_fallback=True,
            trace=trace,
        )

    trace.append({"stage": "longctx_synth_accepted", "synth_score": synth_report.grounding_score})
    return LongContextAuditResult(
        final_answer=synth_text,
        profile=profile,
        budget=budget,
        ranking=ranking,
        slice_result=slice_res,
        sandbox_probe=sandbox_probe,
        used_synthesis=True,
        monotonic_fallback=False,
        trace=trace,
    )
