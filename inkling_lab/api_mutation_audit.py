"""Reversibility-Aware Pre-Mutation Compliance & Calculation Audit (ApexSwarm v6.5 Lab).

Separates reversible code/shell sandboxes from irreversible API/SaaS/MCP workflows strictly
by inspecting the OpenAI JSON tool schema:

  - Reversible code/shell harnesses (`bash`, `run_command`, `edit_file`, `write_file`, etc.):
    Bypassed completely (preserves 100% Pass@1 Terminal-Bench 4.1 execution flow).
  - Irreversible API/SaaS/MCP toolsets (REST/CRM/email/ticketing/billing/calendar/etc.):
    Fires a bounded 1-shot orthogonal Pre-Mutation Compliance & Calculation Audit right
    BEFORE the FIRST mutating tool call (`POST`/`PUT`/`PATCH`/`DELETE` or create/send/update/
    delete/charge/refund/approve verb) while world state is still 100% untouched — and NEVER
    runs destructive post-hoc mutations once a mutating call has already executed.

All critic requests use `compact_messages_for_critic` (stripping older assistant reasoning
blocks without mutating Tier-0 messages) plus passive 0ms L0 failure harvesting so prefix
KV cache stays byte-identical on the primary lane.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import time
from typing import Any, Awaitable, Callable

from inkling_lab.blackboard import (
    WorkingBlackboard,
    compact_messages_for_critic,
    harvest_tool_errors_from_messages,
)
from inkling_lab.routing import validate_tool_calls


def is_pre_mutation_audit_enabled() -> bool:
    """Default ON in ApexSwarm v6.5 Lab (opt-out via APEX_PRE_MUTATION_AUDIT=0)."""
    return os.environ.get("APEX_PRE_MUTATION_AUDIT", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


_CODE_OR_SHELL_TOOL_RE = re.compile(
    r"(?:^|[._-])(?:bash|shell|sh|zsh|cmd|command|run_command|exec|execute_command|"
    r"terminal|run_tests|pytest|python|run_python|edit_file|write_file|patch_file|"
    r"str_replace|apply_patch|multi_edit|replace_file|create_file|notebook_edit|"
    r"git_diff|compile|build_project)(?:$|[._-])",
    re.I,
)

_READONLY_API_VERB_RE = re.compile(
    r"(?:^|[._-])(?:get|list|search|find|fetch|read|query|lookup|describe|count|"
    r"check|view|inspect|show|preview|validate|dry_run|estimate|ping|health|status)(?:$|[._-])",
    re.I,
)

_MUTATING_API_VERB_RE = re.compile(
    r"(?:^|[._-])(?:create|send|post|put|patch|update|delete|remove|cancel|refund|"
    r"charge|transfer|approve|reject|assign|close|reopen|submit|publish|invite|"
    r"revoke|book|schedule|reschedule|archive|trigger|upsert|set|add|modify|"
    r"enroll|unenroll|issue|pay|void|emit|notify|dispatch|reply|comment|escalate|"
    r"merge|promote|disable|enable|lock|unlock|grant)(?:$|[._-])",
    re.I,
)

_MUTATING_HTTP_METHODS = frozenset({"POST", "PUT", "PATCH", "DELETE"})


def _tool_names_from_spec(tools_spec: list[dict[str, Any]] | None) -> list[str]:
    names: list[str] = []
    for t in tools_spec or []:
        if not isinstance(t, dict):
            continue
        fn = t.get("function") if isinstance(t.get("function"), dict) else t
        name = str((fn or {}).get("name") or "").strip()
        if name:
            names.append(name)
    return names


def has_code_or_shell_tools(tools_spec: list[dict[str, Any]] | None) -> bool:
    """Return True iff the JSON tool schema exposes reversible code-editing or shell tools."""
    return any(_CODE_OR_SHELL_TOOL_RE.search(name) for name in _tool_names_from_spec(tools_spec))


def _single_call_is_mutating(tc: dict[str, Any]) -> bool:
    fn = tc.get("function") if isinstance(tc, dict) else None
    if not isinstance(fn, dict):
        return False
    name = str(fn.get("name") or "").strip()
    if not name:
        return False
    raw_args = fn.get("arguments") or "{}"
    args: dict[str, Any] = {}
    if isinstance(raw_args, dict):
        args = raw_args
    elif isinstance(raw_args, str) and raw_args.strip():
        try:
            parsed = json.loads(raw_args)
            if isinstance(parsed, dict):
                args = parsed
        except Exception:
            args = {}
    # 1. Explicit HTTP method parameter takes precedence (generic REST tools like `http_request` / `api_call`)
    for mk in ("method", "http_method", "verb"):
        mv = args.get(mk)
        if isinstance(mv, str) and mv.strip():
            m_up = mv.strip().upper()
            if m_up in _MUTATING_HTTP_METHODS:
                return True
            if m_up in ("GET", "HEAD", "OPTIONS"):
                return False
    # 2. Explicit dry_run=True is non-mutating
    if args.get("dry_run") is True or args.get("preview") is True:
        return False
    # 3. Tool-name verb heuristic (read-only prefix wins unless explicitly mutating)
    if _MUTATING_API_VERB_RE.search(name):
        # Guard against compound names like `get_created_orders` or `list_sent_emails`
        first_tok = re.split(r"[._-]+", name.lower())[0]
        if first_tok in ("get", "list", "search", "find", "fetch", "read", "query", "lookup", "count", "check", "view", "show", "describe"):
            return False
        return True
    if _READONLY_API_VERB_RE.search(name):
        return False
    return False


def is_mutating_api_tool_call(
    tool_calls: list[dict[str, Any]] | None,
    tools_spec: list[dict[str, Any]] | None,
) -> bool:
    """True iff toolset is an irreversible API/MCP harness AND candidate calls mutate external state."""
    if not tool_calls or not tools_spec:
        return False
    if has_code_or_shell_tools(tools_spec):
        return False
    return any(_single_call_is_mutating(tc) for tc in tool_calls if isinstance(tc, dict))


def has_prior_mutating_api_call(
    messages: list[dict[str, Any]] | None,
    tools_spec: list[dict[str, Any]] | None,
) -> bool:
    """True iff an earlier assistant turn already emitted a mutating API/MCP tool call."""
    if not messages or not tools_spec or has_code_or_shell_tools(tools_spec):
        return False
    for m in messages:
        if not isinstance(m, dict) or m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        if tcs and any(_single_call_is_mutating(tc) for tc in tcs if isinstance(tc, dict)):
            return True
    return False


def _parse_audit_json(raw: str) -> dict[str, Any] | None:
    txt = (raw or "").strip()
    if not txt:
        return None
    m = re.search(r"\{[\s\S]*\}", txt)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def _summarize_proposed_calls(tool_calls: list[dict[str, Any]]) -> str:
    items = []
    for tc in tool_calls:
        fn = (tc.get("function") or {}) if isinstance(tc, dict) else {}
        items.append({"name": fn.get("name"), "arguments": fn.get("arguments")})
    return json.dumps(items, ensure_ascii=False, indent=2)


async def run_pre_mutation_audit(
    *,
    messages: list[dict[str, Any]],
    tools_spec: list[dict[str, Any]],
    proposed_message: dict[str, Any],
    critic_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    critic_model: str,
    regenerate_fn: Callable[[str], Awaitable[dict[str, Any]]],
    timeout_sec: float = 20.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run a 1-shot orthogonal Pre-Mutation Compliance & Calculation Audit before the 1st mutation.

    Returns `(final_message, audit_meta)`. Always fail-open: any timeout, parse failure,
    or invalid revised schema safely falls back to `proposed_message`.
    """
    t0 = time.perf_counter()
    proposed_tcs = proposed_message.get("tool_calls") or []
    meta: dict[str, Any] = {
        "ran": True,
        "verdict": "APPROVE",
        "revised": False,
        "issues": [],
        "sec": 0.0,
    }
    if not is_mutating_api_tool_call(proposed_tcs, tools_spec):
        meta["ran"] = False
        return proposed_message, meta

    compacted = compact_messages_for_critic(messages, keep_last_reasoning=0, max_tool_chars=2400)
    bb = WorkingBlackboard()
    n_err = harvest_tool_errors_from_messages(messages, bb, max_items=6)
    l0_block = ""
    if n_err > 0:
        l0_txt = bb.render_compact(max_chars=550, slots=("failed_tools",))
        if l0_txt:
            l0_block = f"\n\n[PRIOR SESSION TOOL ERRORS (L0)]\n{l0_txt}"

    # Build a compact, crystal-clear audit request (strictly JSON output)
    transcript_lines: list[str] = []
    for m in compacted[-18:]:
        role = str(m.get("role") or "")
        name = str(m.get("name") or "")
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(str(x.get("text") or "") for x in content if isinstance(x, dict))
        cstr = str(content or "").strip()
        if len(cstr) > 1600:
            cstr = cstr[:800] + "\n...[trimmed]...\n" + cstr[-700:]
        tcs = m.get("tool_calls") or []
        tc_note = ""
        if tcs:
            tc_note = " | tool_calls=" + _summarize_proposed_calls(tcs)[:700]
        lbl = f"{role}({name})" if name else role
        transcript_lines.append(f"[{lbl}]: {cstr}{tc_note}")

    audit_prompt = (
        "You are a strict Pre-Mutation Compliance & Calculation Auditor reviewing an AI agent's "
        "FIRST irreversible external API/SaaS tool call BEFORE execution.\n"
        "Inspect the transcript and proposed tool call(s) ONLY for concrete, verifiable errors:\n"
        "  1. Hallucinated or mismatched entity IDs, emails, channels, dates, or field values vs prior tool outputs.\n"
        "  2. Exact arithmetic, totals, discounts, taxes, proration, or currency/unit mistakes.\n"
        "  3. Violation of explicit user policy rules, approval thresholds, or missing required actions.\n"
        "  4. Unintended destructive target or wrong payload fields.\n"
        "Do NOT nitpick style or phrasing. If the proposed call is accurate and compliant, reply APPROVE.\n"
        'Return ONLY compact JSON: {"verdict":"APPROVE"|"REVISE","issues":["..."],"fix_guidance":"..."}\n\n'
        "=== SESSION TRANSCRIPT ===\n"
        + "\n".join(transcript_lines)
        + l0_block
        + "\n\n=== PROPOSED MUTATING TOOL CALL(S) ===\n"
        + _summarize_proposed_calls(proposed_tcs)
    )

    critic_payload: dict[str, Any] = {
        "model": critic_model,
        "messages": [
            {"role": "system", "content": "Return compact valid JSON only. Be precise and conservative."},
            {"role": "user", "content": audit_prompt},
        ],
        "max_tokens": 512,
        "temperature": 0.0,
        "stream": False,
        "reasoning_effort": "none",
        "chat_template_kwargs": {"enable_thinking": False},
    }

    try:
        cres = await asyncio.wait_for(critic_chat(critic_payload), timeout=timeout_sec)
        craw = str((((cres.get("choices") or [{}])[0].get("message") or {}).get("content") or "")).strip()
        parsed = _parse_audit_json(craw)
    except Exception:
        parsed = None

    if not parsed:
        meta["sec"] = round(time.perf_counter() - t0, 3)
        return proposed_message, meta

    verdict = str(parsed.get("verdict") or "APPROVE").strip().upper()
    issues = [str(x).strip() for x in (parsed.get("issues") or []) if str(x).strip()]
    guidance = str(parsed.get("fix_guidance") or "").strip()
    meta["verdict"] = verdict
    meta["issues"] = issues[:5]

    if verdict != "REVISE" or not issues:
        meta["sec"] = round(time.perf_counter() - t0, 3)
        return proposed_message, meta

    # 1 bounded regeneration with Zone-4 compliance feedback (primary prior messages stay untouched!)
    feedback_block = (
        "[PRE-MUTATION COMPLIANCE & CALCULATION AUDIT — FIX BEFORE EXECUTING]\n"
        "An independent auditor flagged concrete issues in your proposed mutating tool call:\n"
        + "\n".join(f"- {iss}" for iss in issues[:5])
        + (f"\nFix guidance: {guidance}" if guidance else "")
        + "\nRe-check the exact tool outputs above and emit the corrected tool call now."
    )
    try:
        rev_msg = await asyncio.wait_for(regenerate_fn(feedback_block), timeout=max(30.0, timeout_sec * 2.5))
    except Exception:
        meta["sec"] = round(time.perf_counter() - t0, 3)
        return proposed_message, meta

    if isinstance(rev_msg, dict):
        rev_tcs = rev_msg.get("tool_calls") or []
        ok_rev, _, _ = validate_tool_calls(rev_tcs, tools_spec, messages=messages)
        if ok_rev and (rev_tcs or str(rev_msg.get("content") or "").strip()):
            meta["revised"] = True
            meta["sec"] = round(time.perf_counter() - t0, 3)
            return rev_msg, meta

    meta["sec"] = round(time.perf_counter() - t0, 3)
    return proposed_message, meta
