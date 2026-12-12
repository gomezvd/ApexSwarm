"""Reversible Code/Terminal Pre-Submit Verification Gate & Takeover Continuity (ApexSwarm v6.6 Lab).

Complement to `api_mutation_audit.py` for reversible code/shell sandboxes (`bash`, `run_command`,
`edit_file`, `write_file`, etc.):

  1. Strictly scoped to reversible code/shell harnesses (`has_code_or_shell_tools(tools) == True`)
     ONLY when the agent attempts to terminate with a final prose response (`tool_calls == []`)
     after having performed mutating edits or shell commands.
  2. 0ms Deterministic Pre-Checks (zero false positives):
     - Unverified file edit after the most recent test/build run (`pytest`, `make`, `unittest`, etc.).
     - Unresolved non-zero exit code / traceback / test failure in the most recent tool output.
  3. Dual-Brain Orthogonal Confirmation (calibrated for local 35B/27B critics):
     - Fast orthogonal critic (`Qwen4-35B`, ~0.25s) checks Check #4 (untested concurrency/ordering/
       boundary edge cases), leftover temp/debug artifact leaks, and unmet explicit requirements.
     - If Critic 1 says `APPROVE` -> instant pass-through (~0.25s).
     - If Critic 1 says `REVISE` -> orthogonal Critic 2 (`Qwen3.8-27B`) MUST independently confirm
       before triggering regeneration (eliminates single-30B-critic false positives!).
  4. Session-Scoped 1-Shot Cap + `presubmit_followup` Takeover Continuity (`_apex_active_takeover`):
     - Tracked strictly in-memory by `(system_hash, first_user_hash)` (zero external harness changes,
       100% byte-identical Tier-0 KV prefix!).
     - Fires AT MOST ONCE per task; grants up to 3 `presubmit_followup` turns where even an
       adversarial test returning `rc=1` stays cleanly on Tier-0 without false death-spiral rescue.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import time
from typing import Any, Awaitable, Callable

from inkling_lab.api_mutation_audit import has_code_or_shell_tools
from inkling_lab.blackboard import (
    WorkingBlackboard,
    compact_messages_for_critic,
    harvest_tool_errors_from_messages,
)
from inkling_lab.routing import validate_tool_calls


def is_code_presubmit_gate_enabled() -> bool:
    """Default ON in ApexSwarm v6.6 Lab (opt-out via APEX_CODE_PRESUBMIT_GATE=0)."""
    return os.environ.get("APEX_CODE_PRESUBMIT_GATE", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


# In-memory bounded session state keyed by (system_prompt_hash, first_user_hash)
# Value: {"fired": bool, "followup_turns_left": int, "active_takeover": bool, "ts": float}
_PRESUBMIT_STATE: dict[str, dict[str, Any]] = {}
_PRESUBMIT_TTL_SEC = 1800.0
_PRESUBMIT_MAX_ENTRIES = 256

_EDIT_TOOL_NAME_RE = re.compile(
    r"(?:edit|write|patch|replace|create_file|apply_patch|str_replace|multi_edit|save)",
    re.I,
)
_SHELL_TOOL_NAME_RE = re.compile(
    r"(?:run_command|bash|shell|exec|terminal|command|run_tests)",
    re.I,
)
_MUTATING_SHELL_CMD_RE = re.compile(
    r"(?:>>?|\brm\b|\bmv\b|\bcp\b|\bchmod\b|\bgit\s+(?:add|commit|merge|rebase|cherry-pick|checkout|reset)\b|"
    r"\bsed\s+-i|\bcat\s+<<|\bmkdir\b|\btouch\b|\bmake\b|\bclang\b|\bgcc\b|\bpython3?\s+-c\b.*write_)",
    re.I,
)
_TEST_OR_VERIFY_CMD_RE = re.compile(
    r"(?:\bpytest\b|\bunittest\b|\bmake\s+(?:clean\s+)?test\b|\bmake\s+check\b|\bcargo\s+test\b|"
    r"\bnpm\s+test\b|\bgo\s+test\b|\bctest\b|\bpython3?\s+.*test|\./test|\bverify\b|\bcheck\b|\bgit\s+status\b)",
    re.I,
)
_HARD_FAIL_OUT_RE = re.compile(
    r"(?:<returncode>\s*[1-9]\d*\s*</returncode>|\bexit(?:_code|\s+code|\s+status)?\s*[:=]\s*[1-9]\d*\b|"
    r"Traceback \(most recent call last\)|^FAILED\b|\b\d+\s+failed\b|AssertionError|Segmentation fault|"
    r"AddressSanitizer|UndefinedBehaviorSanitizer|error:\s+[^\n]+)",
    re.I | re.M,
)


def _text_of(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
    return str(content or "")


def session_key_from_messages(messages: list[dict[str, Any]] | None) -> str:
    """Stable zero-mutation session fingerprint derived from system + first user message."""
    sys_txt = ""
    first_u = ""
    for m in messages or []:
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "system" and not sys_txt:
            sys_txt = _text_of(m.get("content"))[:600]
        elif role == "user" and not first_u:
            first_u = _text_of(m.get("content"))[:1000]
            break
    if not first_u:
        return ""
    raw = f"{sys_txt}\x00{first_u}".encode("utf-8", errors="replace")
    return hashlib.sha256(raw).hexdigest()[:20]


def _prune_state(now: float) -> None:
    stale = [k for k, v in _PRESUBMIT_STATE.items() if (now - float(v.get("ts") or 0.0)) > _PRESUBMIT_TTL_SEC]
    for k in stale:
        _PRESUBMIT_STATE.pop(k, None)
    if len(_PRESUBMIT_STATE) > _PRESUBMIT_MAX_ENTRIES:
        oldest = sorted(_PRESUBMIT_STATE.items(), key=lambda kv: float(kv[1].get("ts") or 0.0))
        for k, _ in oldest[: len(_PRESUBMIT_STATE) - _PRESUBMIT_MAX_ENTRIES]:
            _PRESUBMIT_STATE.pop(k, None)


def clear_presubmit_state(session_key: str | None = None) -> None:
    """Test/reset helper to clear tracked pre-submit state."""
    if session_key is None:
        _PRESUBMIT_STATE.clear()
    else:
        _PRESUBMIT_STATE.pop(session_key, None)


def is_active_presubmit_takeover(
    messages: list[dict[str, Any]] | None,
    *,
    consume_turn: bool = False,
) -> bool:
    """True iff this session is inside a bounded Pre-Submit followup takeover window (up to 3 turns).

    Keeps `classify_turn` on Tier-0 even if an adversarial verification command returns `rc=1`,
    avoiding false death-spiral escalations while the agent fixes the issue caught by Pre-Submit.
    """
    skey = session_key_from_messages(messages)
    if not skey:
        return False
    now = time.time()
    _prune_state(now)
    st = _PRESUBMIT_STATE.get(skey)
    if not st or not st.get("active_takeover"):
        return False
    left = int(st.get("followup_turns_left") or 0)
    if left <= 0:
        st["active_takeover"] = False
        return False
    if consume_turn:
        st["followup_turns_left"] = left - 1
        st["ts"] = now
        if st["followup_turns_left"] <= 0:
            st["active_takeover"] = False
    return True


def mark_presubmit_takeover(messages: list[dict[str, Any]] | None, *, followup_turns: int = 3) -> None:
    skey = session_key_from_messages(messages)
    if not skey:
        return
    now = time.time()
    _prune_state(now)
    _PRESUBMIT_STATE[skey] = {
        "fired": True,
        "followup_turns_left": max(0, int(followup_turns)),
        "active_takeover": followup_turns > 0,
        "ts": now,
    }


def _has_presubmit_already_fired(messages: list[dict[str, Any]] | None) -> bool:
    skey = session_key_from_messages(messages)
    if not skey:
        return False
    now = time.time()
    _prune_state(now)
    st = _PRESUBMIT_STATE.get(skey)
    return bool(st and st.get("fired"))


def _extract_cmd_and_path(tc: dict[str, Any]) -> tuple[str, str, str]:
    fn = tc.get("function") if isinstance(tc, dict) else None
    if not isinstance(fn, dict):
        return "", "", ""
    name = str(fn.get("name") or "").strip()
    raw_a = fn.get("arguments") or "{}"
    args: dict[str, Any] = {}
    if isinstance(raw_a, dict):
        args = raw_a
    elif isinstance(raw_a, str) and raw_a.strip():
        try:
            parsed = json.loads(raw_a)
            if isinstance(parsed, dict):
                args = parsed
        except Exception:
            args = {}
    cmd = str(args.get("command") or args.get("cmd") or "").strip()
    path = str(args.get("path") or args.get("file_path") or args.get("filename") or "").strip()
    return name, cmd, path


def deterministic_presubmit_checks(messages: list[dict[str, Any]] | None) -> tuple[bool, list[str], bool]:
    """Run 0ms deterministic code-session verification checks.

    Returns `(had_mutating_work, issues, last_tool_failed)`:
      - `had_mutating_work`: True iff at least 1 edit/write or mutating shell command occurred.
      - `issues`: concrete 0ms defects (edited file after last test run, or unresolved failure).
      - `last_tool_failed`: True iff the most recent tool output shows an unresolved failure.
    """
    if not messages:
        return False, [], False

    had_mutating_work = False
    last_edit_idx = -1
    last_edit_path = ""
    last_verify_idx = -1
    last_tool_idx = -1
    last_tool_failed = False

    # Map tool_call_id -> (name, cmd, path) so we know whether a tool output came from a test/build cmd
    tc_meta: dict[str, tuple[str, str, str]] = {}
    for idx, m in enumerate(messages):
        if not isinstance(m, dict):
            continue
        role = m.get("role")
        if role == "assistant":
            for tc in m.get("tool_calls") or []:
                if not isinstance(tc, dict):
                    continue
                name, cmd, path = _extract_cmd_and_path(tc)
                tcid = str(tc.get("id") or "")
                if tcid:
                    tc_meta[tcid] = (name, cmd, path)
                if _EDIT_TOOL_NAME_RE.search(name):
                    had_mutating_work = True
                    last_edit_idx = idx
                    if path:
                        last_edit_path = path
                elif _SHELL_TOOL_NAME_RE.search(name) and cmd:
                    if _MUTATING_SHELL_CMD_RE.search(cmd):
                        had_mutating_work = True
        elif role == "tool":
            last_tool_idx = idx
            txt = _text_of(m.get("content"))
            tname = str(m.get("name") or "")
            tcid = str(m.get("tool_call_id") or "")
            m_name, m_cmd, _ = tc_meta.get(tcid, (tname, "", ""))
            failed = bool(_HARD_FAIL_OUT_RE.search(txt))
            last_tool_failed = failed
            if not failed and (_TEST_OR_VERIFY_CMD_RE.search(m_cmd) or "test" in m_name.lower()):
                last_verify_idx = idx
            # Also treat any clean shell run after an edit as verification if it ran python/node/binary directly
            if not failed and _SHELL_TOOL_NAME_RE.search(m_name) and m_cmd and re.search(r"\b(?:python3?|node|make|pytest|./\w+)\b", m_cmd):
                last_verify_idx = idx

    issues: list[str] = []
    if had_mutating_work and last_tool_idx >= 0 and last_tool_failed:
        issues.append(
            "The most recent tool output still contains an unresolved error/failure. "
            "Fix the failure and re-run verification before concluding."
        )
    elif had_mutating_work and last_edit_idx >= 0 and last_edit_idx > last_verify_idx:
        lbl = f"`{last_edit_path}`" if last_edit_path else "a file"
        issues.append(
            f"You edited {lbl} after your last passing verification/test run. "
            "Run the relevant test/build command now to confirm the final code passes cleanly."
        )
    return had_mutating_work, issues, last_tool_failed


def should_run_code_presubmit_gate(
    *,
    messages: list[dict[str, Any]] | None,
    tools_spec: list[dict[str, Any]] | None,
    proposed_message: dict[str, Any] | None,
) -> bool:
    """True iff this is a reversible code/shell session attempting a final prose close after mutating work."""
    if not is_code_presubmit_gate_enabled():
        return False
    if not messages or not tools_spec or not isinstance(proposed_message, dict):
        return False
    if not has_code_or_shell_tools(tools_spec):
        return False
    # Only gate final prose submission (no tool calls emitted)
    if proposed_message.get("tool_calls"):
        return False
    if not str(proposed_message.get("content") or "").strip():
        return False
    if _has_presubmit_already_fired(messages):
        return False
    had_work, _, _ = deterministic_presubmit_checks(messages)
    return had_work


def _parse_gate_json(raw: str) -> dict[str, Any] | None:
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


async def run_code_presubmit_gate(
    *,
    messages: list[dict[str, Any]],
    tools_spec: list[dict[str, Any]],
    proposed_message: dict[str, Any],
    critic1_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None,
    critic1_model: str,
    critic2_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]] | None,
    critic2_model: str,
    regenerate_fn: Callable[[str], Awaitable[dict[str, Any]]],
    timeout_sec: float = 12.0,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run deterministic + dual-brain orthogonal Pre-Submit Verification Gate before final code submission.

    Always fail-open and capped at 1 gate per task session. When `REVISE` triggers, arms
    `presubmit_followup` takeover continuity (`followup_turns=3`) so adversarial verification
    commands returning `rc=1` stay cleanly on Tier-0.
    """
    t0 = time.perf_counter()
    meta: dict[str, Any] = {
        "ran": True,
        "verdict": "APPROVE",
        "source": "clean",
        "revised": False,
        "issues": [],
        "sec": 0.0,
    }
    if not should_run_code_presubmit_gate(
        messages=messages, tools_spec=tools_spec, proposed_message=proposed_message
    ):
        meta["ran"] = False
        return proposed_message, meta

    # Mark gate fired immediately so a task can NEVER enter an infinite pre-submit loop
    mark_presubmit_takeover(messages, followup_turns=0)

    _, det_issues, _ = deterministic_presubmit_checks(messages)
    confirmed_issues: list[str] = []
    fix_guidance = ""

    if det_issues:
        confirmed_issues = det_issues
        meta["source"] = "deterministic_0ms"
        fix_guidance = "Execute the verification/test command via tool call and inspect output before summarizing."
    elif critic1_chat is not None and critic1_model:
        compacted = compact_messages_for_critic(messages, keep_last_reasoning=0, max_tool_chars=1800)
        bb = WorkingBlackboard()
        n_err = harvest_tool_errors_from_messages(messages, bb, max_items=6)
        l0_txt = bb.render_compact(max_chars=500, slots=("failed_tools",)) if n_err > 0 else ""

        lines: list[str] = []
        for m in compacted[-16:]:
            role = str(m.get("role") or "")
            name = str(m.get("name") or "")
            cstr = _text_of(m.get("content")).strip()
            if len(cstr) > 1200:
                cstr = cstr[:600] + "\n...[trimmed]...\n" + cstr[-500:]
            tcs = m.get("tool_calls") or []
            tc_s = ""
            if tcs:
                tc_s = " | calls=" + ",".join(
                    f"{(tc.get('function') or {}).get('name')}({str((tc.get('function') or {}).get('arguments') or '')[:140]})"
                    for tc in tcs if isinstance(tc, dict)
                )
            lbl = f"{role}({name})" if name else role
            lines.append(f"[{lbl}]: {cstr}{tc_s}")

        final_prose = _text_of(proposed_message.get("content")).strip()[:1600]
        prompt = (
            "You are a strict Pre-Submit Code Verification Gate auditing an AI engineer's FINAL answer "
            "BEFORE submission on a real shell/repository task.\n"
            "Flag REVISE ONLY for concrete, high-confidence defects clearly evidenced in the transcript:\n"
            "  1. An explicit requirement from the user prompt (file, flag, permission bit, edge case, "
            "concurrency/ordering check) was NEVER verified or clearly missed.\n"
            "  2. A leftover temporary/debug file created by the agent was not cleaned up (dirty git tree/artifact leak).\n"
            "  3. The agent claims tests passed without actually running them after its final edit.\n"
            "Do NOT nitpick style, wording, or ask for redundant re-runs if tests already passed cleanly.\n"
            'Return ONLY compact JSON: {"verdict":"APPROVE"|"REVISE","issues":["..."],"fix_guidance":"..."}\n\n'
            "=== TRANSCRIPT ===\n"
            + "\n".join(lines)
            + (f"\n\n=== L0 PRIOR ERRORS ===\n{l0_txt}" if l0_txt else "")
            + f"\n\n=== PROPOSED FINAL SUBMISSION ===\n{final_prose}"
        )

        async def _ask_critic(fn, model_id: str) -> dict[str, Any] | None:
            pl = {
                "model": model_id,
                "messages": [
                    {"role": "system", "content": "Return compact valid JSON only. Approve unless a concrete defect is proven."},
                    {"role": "user", "content": prompt},
                ],
                "max_tokens": 384,
                "temperature": 0.0,
                "stream": False,
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
            }
            try:
                res = await asyncio.wait_for(fn(pl), timeout=timeout_sec)
                raw = str((((res.get("choices") or [{}])[0].get("message") or {}).get("content") or "")).strip()
                return _parse_gate_json(raw)
            except Exception:
                return None

        c1 = await _ask_critic(critic1_chat, critic1_model)
        if c1 and str(c1.get("verdict") or "").strip().upper() == "REVISE":
            c1_issues = [str(x).strip() for x in (c1.get("issues") or []) if str(x).strip()]
            if c1_issues:
                # Dual-brain confirmation: if Critic 2 is available, require orthogonal agreement
                # to prevent single-30B false positives on passing tasks!
                if critic2_chat is not None and critic2_model:
                    c2 = await _ask_critic(critic2_chat, critic2_model)
                    c2_rev = bool(c2 and str(c2.get("verdict") or "").strip().upper() == "REVISE")
                    if c2_rev:
                        c2_issues = [str(x).strip() for x in (c2.get("issues") or []) if str(x).strip()]
                        confirmed_issues = (c1_issues[:2] + c2_issues[:2])[:3]
                        fix_guidance = str(c1.get("fix_guidance") or c2.get("fix_guidance") or "").strip()
                        meta["source"] = "dual_brain_confirmed"
                    else:
                        meta["source"] = "single_critic_vetoed"
                else:
                    confirmed_issues = c1_issues[:3]
                    fix_guidance = str(c1.get("fix_guidance") or "").strip()
                    meta["source"] = "single_critic"

    if not confirmed_issues:
        meta["sec"] = round(time.perf_counter() - t0, 3)
        return proposed_message, meta

    meta["verdict"] = "REVISE"
    meta["issues"] = confirmed_issues[:4]
    # Arm 3-turn active takeover continuity BEFORE regeneration so rc=1 on follow-up tests stays on Tier-0!
    mark_presubmit_takeover(messages, followup_turns=3)

    feedback = (
        "[PRE-SUBMIT VERIFICATION GATE — CHECK BEFORE FINALIZING]\n"
        "Before closing this task, verify and resolve the following concrete check(s) using a tool call:\n"
        + "\n".join(f"- {iss}" for iss in confirmed_issues[:4])
        + (f"\nSuggested check: {fix_guidance}" if fix_guidance else "")
        + "\nEmit the necessary tool call now (or only finalize if you can prove all checks already passed)."
    )
    try:
        rev_msg = await asyncio.wait_for(regenerate_fn(feedback), timeout=max(30.0, timeout_sec * 3.0))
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
