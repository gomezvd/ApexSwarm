"""Tier 1 parallel Tool-Swarm and multi-turn Python REPL verifier lanes.

Extracted from `inkling_lab.apex_server` as part of Phase 3 modularization.
Shares 100% of conversation + tools prefix via Zero-Copy KV and selects verified
actions through schema/syntax gating, early consensus, and position-swapped SPCT judging.
"""

from __future__ import annotations

import ast
import asyncio
from collections import Counter
import json
import os
import re
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import apex_sandbox  # noqa: E402
import apex_swarm  # noqa: E402
from apex_utils import extract_code_block  # noqa: E402
from inkling_lab import design_craft, research_pipeline, tool_opt  # noqa: E402
from inkling_lab.blackboard import (
    WorkingBlackboard,
    compact_messages_for_critic,
    harvest_tool_errors_from_messages,
)  # noqa: E402
from inkling_lab.routing import (  # noqa: E402
    _RUN_PYTHON_TOOL,
    _add_swarm_usage,
    _candidate_signature,
    _extract_reasoning_text,
    _inject_death_spiral_backtrack,
    _last_user_text,
    _text_of,
    detect_death_spiral,
    is_research_tool_session,
    validate_tool_calls,
)


def _maybe_inject_frontend_craft(body: dict[str, Any]) -> dict[str, Any]:
    """Inject a shared-KV-prefix `[DESIGN & VISUAL CRAFT]` system/developer hint on frontend tool turns only."""
    messages = body.get("messages") or []
    tools = body.get("tools") or []
    if not design_craft.is_frontend_tool_turn(messages, tools):
        return body

    for msg in messages:
        if msg.get("role") in ("system", "developer") and design_craft.CRAFT_HINT_HEADER in _text_of(msg.get("content")):
            return body

    user_prompt = design_craft.extract_active_user_prompt(messages)
    fe_domain = design_craft.infer_frontend_domain(user_prompt)
    craft_hint = design_craft.build_web_craft_guidance(user_prompt, domain=fe_domain)

    new_msgs = list(messages)
    if new_msgs and new_msgs[0].get("role") in ("system", "developer"):
        lead = dict(new_msgs[0])
        lead_content = lead.get("content")
        if isinstance(lead_content, str):
            sep = "\n\n" if lead_content.strip() else ""
            lead["content"] = lead_content.rstrip() + sep + craft_hint
        elif isinstance(lead_content, list):
            lead["content"] = list(lead_content) + [{"type": "text", "text": "\n\n" + craft_hint}]
        else:
            lead["content"] = craft_hint
        new_msgs[0] = lead
    else:
        new_msgs.insert(0, {"role": "system", "content": craft_hint})

    out = dict(body)
    out["messages"] = new_msgs
    return out


def _maybe_inject_research_guidance(body: dict[str, Any]) -> dict[str, Any]:
    """Inject a shared-KV-prefix `[DEEP RESEARCH METHODOLOGY]` hint on research harness tool turns only."""
    messages = body.get("messages") or []
    tools = body.get("tools") or []
    if not is_research_tool_session(messages, tools):
        return body

    for msg in messages:
        if msg.get("role") in ("system", "developer") and research_pipeline.RESEARCH_GUIDANCE_HEADER in _text_of(msg.get("content")):
            return body

    guidance = research_pipeline.RESEARCH_TOOL_GUIDANCE
    new_msgs = list(messages)
    if new_msgs and new_msgs[0].get("role") in ("system", "developer"):
        lead = dict(new_msgs[0])
        lead_content = lead.get("content")
        if isinstance(lead_content, str):
            sep = "\n\n" if lead_content.strip() else ""
            lead["content"] = lead_content.rstrip() + sep + guidance
        elif isinstance(lead_content, list):
            lead["content"] = list(lead_content) + [{"type": "text", "text": "\n\n" + guidance}]
        else:
            lead["content"] = guidance
        new_msgs[0] = lead
    else:
        new_msgs.insert(0, {"role": "system", "content": guidance})

    out = dict(body)
    out["messages"] = new_msgs
    return out


def _append_zone4_blackboard_hint(body: dict[str, Any], hint: str) -> dict[str, Any]:
    if not hint:
        return body
    out = dict(body)
    out["messages"] = [*list(body.get("messages") or []), {"role": "user", "content": hint}]
    return out


def _tool_calls_label(tcs: Any) -> str:
    names = [
        str(((tc.get("function") or {}).get("name")) or "unknown")
        for tc in (tcs or [])
        if isinstance(tc, dict)
    ]
    return ",".join(names[:3]) if names else "tool_call"


_READONLY_TOOL_HINTS = ("read", "view", "cat", "grep", "rg", "search", "glob", "ls", "list", "find", "stat", "inspect")
_CMD_TOOL_HINTS = ("run_command", "bash", "shell", "exec", "terminal", "command")
_MUTATING_SHELL_RE = re.compile(
    r"(?:>>?|\brm\b|\bmv\b|\bcp\b|\bchmod\b|\bchown\b|\btee\b|\bsed\s+-i|\bperl\s+-i|"
    r"\bgit\s+(?:add|commit|checkout|merge|rebase|reset|cherry-pick|push|stash|clean|rm)\b|"
    r"\bpython3?\s+-c\b.*(?:write_text|write_bytes|open\([^)]*[\x27\x22][wa])|"
    r"\bcat\s+<<|\bdd\b|\bmkdir\b|\btouch\b)",
    re.I,
)


def _is_readonly_explore_tool_calls(tcs: Any) -> bool:
    """True iff tool_calls is non-empty and every call is strictly read-only / diagnostic inspection."""
    if not tcs or not isinstance(tcs, list):
        return False
    for tc in tcs:
        if not isinstance(tc, dict):
            return False
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip().lower()
        if not name:
            return False
        if any(name == h or name.startswith(f"{h}_") or name.endswith(f"_{h}") for h in _READONLY_TOOL_HINTS):
            continue
        if any(h in name for h in _CMD_TOOL_HINTS):
            raw_a = fn.get("arguments") or "{}"
            try:
                aobj = json.loads(raw_a) if isinstance(raw_a, str) else (raw_a if isinstance(raw_a, dict) else {})
            except Exception:
                return False
            cmd = str(aobj.get("command") or aobj.get("cmd") or "").strip()
            if not cmd or _MUTATING_SHELL_RE.search(cmd):
                return False
            continue
        return False
    return True


def _edit_target_paths(tcs: Any) -> tuple[str, ...]:
    """Extract sorted unique file paths mutated by edit_file/write_file tool calls."""
    paths: set[str] = set()
    for tc in tcs or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip().lower()
        if not any(w in name for w in ("edit", "write", "patch", "replace", "create")):
            continue
        raw_a = fn.get("arguments") or "{}"
        try:
            aobj = json.loads(raw_a) if isinstance(raw_a, str) else (raw_a if isinstance(raw_a, dict) else {})
        except Exception:
            continue
        fp = str(aobj.get("path") or aobj.get("file_path") or aobj.get("filename") or "").strip()
        if fp:
            paths.add(fp)
    return tuple(sorted(paths))


def _check_written_file_syntax(tcs: Any) -> bool:
    """Reject write_file calls containing broken Python or JSON syntax."""
    for tc in tcs or []:
        if not isinstance(tc, dict):
            continue
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "").strip().lower()
        if not any(w in name for w in ("write", "create")):
            continue
        raw_a = fn.get("arguments") or "{}"
        try:
            aobj = json.loads(raw_a) if isinstance(raw_a, str) else (raw_a if isinstance(raw_a, dict) else {})
        except Exception:
            return False
        fp = str(aobj.get("path") or aobj.get("file_path") or "").strip().lower()
        content = aobj.get("content")
        if not isinstance(content, str) or not content.strip():
            return False
        if fp.endswith(".py"):
            try:
                ast.parse(content)
            except SyntaxError:
                return False
        elif fp.endswith(".json"):
            try:
                json.loads(content)
            except Exception:
                return False
    return True


def _compact_error_line(raw: str, max_len: int = 160) -> str:
    txt = str(raw or "").replace("```", " ").strip()
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    line = lines[-1] if lines else txt
    line = " ".join(line.split())
    return line[:max_len]


def _record_oracle_lesson_safe(
    memory_store: Any,
    memory_namespace: str,
    *,
    error_signature: str,
    guardrail: str,
    scope_pattern: str,
    session_id: str = "",
    repo_root: str | None = None,
) -> None:
    if memory_store is None or not memory_namespace:
        return
    try:
        memory_store.record_oracle_lesson(
            memory_namespace,
            error_signature=error_signature[:180],
            guardrail=guardrail[:240],
            scope_pattern=scope_pattern[:120],
            session_id=session_id,
            verified_by="deterministic_oracle",
            repo_root=repo_root,
        )
    except Exception:
        pass


def _grade_playbooks_safe(memory_store: Any, playbook_ids: list[str], success: bool) -> None:
    if memory_store is None or not playbook_ids:
        return
    for pb_id in playbook_ids:
        if not pb_id:
            continue
        try:
            memory_store.record_playbook_outcome(pb_id, bool(success), source="deterministic_oracle")
        except Exception:
            pass


async def run_tool_swarm(
    proxy: Any,
    body: dict[str, Any],
    lanes: int,
    on_progress,
    route_reason: str = "",
    blackboard: WorkingBlackboard | None = None,
    memory_store: Any = None,
    memory_namespace: str = "",
) -> tuple[dict[str, Any], str, dict[str, int]]:
    """Tier 1: Parallel Tool-Swarm sharing 100% of conversation + tools prefix via Zero-Copy KV."""
    messages = body.get("messages") or []
    tools = body.get("tools") or []
    max_tokens = int(body.get("max_tokens") or body.get("max_completion_tokens") or 4096)

    base_body = _maybe_inject_research_guidance(_maybe_inject_frontend_craft(body))
    # T4C: Specialize by Subtraction (arXiv:2612.08852) — Zone-1 KV-safe workload tool pruning
    if (
        os.environ.get("APEX_TOOL_SUBTRACT_PRUNE", "1").strip().lower() not in ("0", "false", "no", "off")
        and len(tools) >= 8
    ):
        pruned_tools, prune_meta = tool_opt.prune_tools_by_workload(tools, messages)
        if prune_meta.get("applied"):
            tools = pruned_tools
            base_body = {**base_body, "tools": tools}
            await on_progress(
                f"[ApexSwarm · Tool Subtraction] Profile={prune_meta['profile']} pruned "
                f"{prune_meta['before_count']}->{prune_meta['after_count']} tools "
                f"(-{prune_meta['saved_tokens']} tok / -{prune_meta['reduction_pct']:.1f}%).\n"
            )

    loaded_files = tool_opt.extract_loaded_files_from_messages(messages)
    _last_user_low = _last_user_text(messages).lower()
    _has_shell_exec_tool = any(
        any(
            h in str(((t.get("function") if isinstance(t, dict) and isinstance(t.get("function"), dict) else t) or {}).get("name", "")).lower()
            for h in ("run_command", "bash", "shell", "exec", "terminal", "run_tests")
        )
        for t in tools
        if isinstance(t, dict)
    )
    # Single-shot synthetic Python sandbox verification applies strictly when the agent has NO live shell/test runner
    # (e.g. IDE read_file+edit_file single-turn fix). When a real shell tool (`run_command`/`bash`) is present,
    # interactive Terminal-Agent Upgrade C verifies edits cross-family in ~3-5s and lets real pytest/make validate!
    is_py_bugfix_turn = (
        (not _has_shell_exec_tool)
        and bool(loaded_files)
        and any(str(p).lower().endswith(".py") for p in loaded_files)
        and any(k in _last_user_low for k in ("pytest", "bug", "fix", "failed", "1)", "2)", "error"))
    )
    bb = blackboard if blackboard is not None else WorkingBlackboard()
    harvest_tool_errors_from_messages(messages, bb, max_items=6)
    _ts_session_id = str(body.get("apex_session_id") or body.get("session_id") or "").strip()
    _ts_repo_root = str(body.get("apex_memory_repo_root") or "").strip() or None
    _ts_pb_ids = [
        str(x).strip()
        for x in (body.get("apex_memory_playbook_ids") or [])
        if str(x).strip()
    ]
    _recorded_bug_catcher_lesson = False
    _bug_catcher_ran = False
    is_spiral, err_streak, err_excerpt = detect_death_spiral(messages)
    rescue_body = _inject_death_spiral_backtrack(base_body, err_streak, err_excerpt) if is_spiral else base_body
    _prior_bb_hint = ""
    if blackboard is not None and not blackboard.is_empty():
        _tail_ctx = "\n".join(_text_of(m.get("content")) for m in (rescue_body.get("messages") or [])[-3:])
        _rendered_prior = blackboard.render_compact(
            max_chars=600,
            slots=("failed_tools", "nogoods", "bugs", "invariants", "contracts"),
            exclude_text=_tail_ctx,
        )
        if _rendered_prior:
            _prior_bb_hint = (
                "[L0 WORKING BLACKBOARD — avoid repeating prior failed tool calls and honor verified constraints]\n"
                + _rendered_prior
            )
            rescue_body = _append_zone4_blackboard_hint(rescue_body, _prior_bb_hint)
    _has_prior_bb = bool(_prior_bb_hint)
    n_clean_rescue = max(1, lanes // 3) if (is_spiral and lanes >= 3) else 0
    _strong_fast_moe_ok = bool(
        os.environ.get("APEX_FAST_TOOL_CASCADE", "1").strip().lower() not in ("0", "false", "no", "off")
        and getattr(proxy, "is_hybrid", False)
        and getattr(proxy, "fast_backend_url", None)
        and getattr(proxy, "fast_backend_model", None)
        and not bool(
            re.search(
                r"(?<![a-z0-9])(?:0\.5b|1\.5b|3b|4b|7b|8b|9b)(?![a-z0-9])",
                str(getattr(proxy, "fast_backend_model", "") or "").lower(),
            )
        )
    )
    _has_spec_backend = bool(
        getattr(proxy, "specialist_backend_url", None) and getattr(proxy, "specialist_backend_model", None)
    )
    _route_l = str(route_reason or "").strip().lower()

    # Upgrade A (v6.2 Terminal-Agent): Turn-1 Fast Exploration Probe (<1s vs ~4-20s 6-lane Inkling).
    # On initial user turns with tools (not explicit /apex max or spiral), fire 2 fast Qwen4 lanes;
    # close immediately if BOTH return schema-valid, strictly read-only workspace exploration calls!
    if (
        _strong_fast_moe_ok
        and (not is_spiral)
        and (not is_py_bugfix_turn)
        and messages
        and messages[-1].get("role") == "user"
        and _route_l not in ("explicit_max_with_tools", "explicit_research_with_tools")
    ):
        async def _t1_explore_lane(tv: float):
            sub = dict(rescue_body if _has_prior_bb else base_body)
            sub["model"] = proxy.fast_backend_model
            sub["stream"] = False
            sub["max_tokens"] = min(max_tokens, 2048)
            sub["temperature"] = tv
            ctk = dict(sub.get("chat_template_kwargs") or {})
            ctk["enable_thinking"] = False
            sub["chat_template_kwargs"] = ctk
            sub.pop("reasoning_effort", None)
            sub.pop("thinking_token_budget", None)
            sub.pop("thinking_budget", None)
            try:
                return await proxy._backend_chat(sub, use_fast=True)
            except Exception as exc:
                return {"_error": str(exc)}

        _e0, _e1 = await asyncio.gather(_t1_explore_lane(0.0), _t1_explore_lane(0.2))
        _exp_ok: list[tuple[dict[str, Any], str, int, int, int]] = []
        _exp_sw_tok = 0
        for _er in (_e0, _e1):
            if not isinstance(_er, dict) or "_error" in _er:
                continue
            _eu = _er.get("usage") or {}
            _ept = int(_eu.get("prompt_tokens") or 0)
            _ect = int(_eu.get("completion_tokens") or 0)
            _exp_sw_tok += int(_eu.get("total_tokens") or (_ept + _ect))
            _ech = (_er.get("choices") or [{}])[0]
            _efin = str(_ech.get("finish_reason") or "stop")
            _emsg = _ech.get("message") or {}
            _etcs = _emsg.get("tool_calls") or []
            if _efin == "length" or not _etcs:
                continue
            _vok, _, _ = validate_tool_calls(_etcs, tools, messages=messages)
            if _vok and _is_readonly_explore_tool_calls(_etcs):
                _exp_ok.append((_emsg, _efin, _ept, _ect, len(_etcs)))
        if len(_exp_ok) == 2:
            # Prefer lane with richer parallel read batching (or deterministic lane 0 on tie)
            _w_msg, _w_fin, _w_pt, _w_ct, _ = max(_exp_ok, key=lambda x: x[4])
            await on_progress(
                f"[ApexSwarm · Terminal-Agent v6.2 Fast-Explore] 2/2 read-only exploration lanes verified ({_tool_calls_label(_w_msg.get('tool_calls'))}) -> instant close!\n"
            )
            return (
                _w_msg,
                _w_fin,
                {
                    "prompt_tokens": _w_pt,
                    "completion_tokens": _w_ct,
                    "total_tokens": _w_pt + _w_ct,
                    "swarm_total_tokens": _exp_sw_tok,
                },
            )

    # Tri-Brain Fast Verified Tool-Swarm Wave 1 (Lab v6.0):
    # On non-spiral Python bugfix turns when Fast (Qwen4-35B) + Specialist (Qwen3.8-27B) are both co-resident,
    # run 0-UMA-contention sequential fast cross-family patch synthesis + dual orthogonal bug-catcher sandbox
    # verification (~6-12s vs ~93s for 6x Inkling high-thinking lanes!). Escalate cleanly on any miss.
    _fast_tool_cascade_on = (
        os.environ.get("APEX_FAST_TOOL_CASCADE", "1").strip().lower() not in ("0", "false", "no", "off")
        and is_py_bugfix_turn
        and (not is_spiral)
        and getattr(proxy, "is_hybrid", False)
        and getattr(proxy, "fast_backend_url", None)
        and getattr(proxy, "fast_backend_model", None)
        and getattr(proxy, "specialist_backend_url", None)
        and getattr(proxy, "specialist_backend_model", None)
        and not bool(
            re.search(
                r"(?<![a-z0-9])(?:0\.5b|1\.5b|3b|4b|7b|8b|9b)(?![a-z0-9])",
                str(getattr(proxy, "fast_backend_model", "") or "").lower(),
            )
        )
    )
    if _fast_tool_cascade_on:
        _py_loaded = [p for p in loaded_files if p.lower().endswith(".py")]
        _ft_target = next((p for p in _py_loaded if not os.path.basename(p).lower().startswith("test_")), _py_loaded[0] if _py_loaded else "")
        if _ft_target:
            _ft_orig = loaded_files[_ft_target]
            await on_progress(
                f"[ApexSwarm · Tri-Brain Tool Wave 1] Fast {proxy.fast_backend_model} + Clean-Room "
                f"{proxy.specialist_backend_model} with dual orthogonal bug-catcher sandbox verification...\n"
            )
            _ft_req_prompt = (
                f"User bug requirements:\n{_last_user_text(messages)[:1800]}\n\n"
                f"Original buggy `{_ft_target}`:\n```python\n{_ft_orig[:3200]}\n```\n"
                "Write a COMPACT standalone Python 3 assert script (<= 30 lines, no comments, no prose, code only) "
                "verifying EVERY SINGLE numbered/listed bug requirement independently with deterministic clocks/inputs:"
            )

            async def _ft_fast_lane(temp_v: float):
                sub = dict(rescue_body if _has_prior_bb else base_body)
                sub["model"] = proxy.fast_backend_model
                sub["stream"] = False
                sub["max_tokens"] = min(max_tokens, 8192)
                sub["temperature"] = temp_v
                ctk = dict(sub.get("chat_template_kwargs") or {})
                ctk["enable_thinking"] = False
                sub["chat_template_kwargs"] = ctk
                sub.pop("reasoning_effort", None)
                sub.pop("thinking_token_budget", None)
                sub.pop("thinking_budget", None)
                try:
                    return await proxy._backend_chat(sub, use_fast=True)
                except Exception as exc:
                    return {"_error": str(exc)}

            async def _ft_fast_test():
                req_t = {
                    "model": proxy.fast_backend_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Return ONLY pure assert statements (DO NOT import the module file and DO NOT redefine any class/def from it; "
                            "no prose) that independently asserts EVERY single bug requirement stated by the user "
                            "against the classes/functions already defined in globals().",
                        },
                        {"role": "user", "content": _ft_req_prompt},
                    ],
                    "max_tokens": 1536,
                    "temperature": 0.0,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                try:
                    return await proxy._backend_chat(req_t, use_fast=True)
                except Exception:
                    return None

            _ft_probe_prompt = (
                f"User bug requirements:\n{_last_user_text(messages)[:1600]}\n\n"
                f"Original buggy `{_ft_target}` (already loaded in globals() above your snippet):\n"
                f"```python\n{_ft_orig[:2800]}\n```\n"
                "Write a COMPACT standalone Python 3 behavioral stress probe (<= 35 lines, NO `assert` statements, "
                "NO `import` of the target module, do NOT redefine any class/def from it) that runs 6-10 deterministic "
                "edge-case scenarios exercising EVERY numbered bug requirement with explicit deterministic clocks/inputs "
                "and prints one line per case: `print(f'CASE {i}: {val!r}')` (wrapping each call in try/except Exception as e: "
                "print(f'CASE {i}: ERR:{type(e).__name__}')). Output ONLY Python code:"
            )

            async def _ft_fast_probe():
                req_p = {
                    "model": proxy.fast_backend_model,
                    "messages": [
                        {"role": "system", "content": "Return ONLY executable Python code with NO assert statements and NO prose."},
                        {"role": "user", "content": _ft_probe_prompt},
                    ],
                    "max_tokens": 1200,
                    "temperature": 0.15,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                try:
                    return await proxy._backend_chat(req_p, use_fast=True)
                except Exception:
                    return None

            # Wave 1A: 100% fast-brain GPU bandwidth (2 edit lanes + 1 bug-catcher test + 1 assertion-free probe in parallel)
            _f1_0, _f1_1, _f1_test_res, _f1_probe_res = await asyncio.gather(
                _ft_fast_lane(0.0), _ft_fast_lane(0.25), _ft_fast_test(), _ft_fast_probe()
            )

            # Wave 1B: 100% specialist GPU bandwidth (1 clean-room edit lane + 1 orthogonal bug-catcher test)
            async def _ft_spec_lane():
                sub = dict(rescue_body if _has_prior_bb else base_body)
                if isinstance(sub.get("messages"), list):
                    sub["messages"] = compact_messages_for_critic(sub["messages"], keep_last_reasoning=0)
                sub["model"] = proxy.specialist_backend_model
                sub["stream"] = False
                sub["max_tokens"] = min(max_tokens, 8192)
                sub["temperature"] = 0.15
                sub["reasoning_effort"] = "none"
                ctk = dict(sub.get("chat_template_kwargs") or {})
                ctk["enable_thinking"] = False
                sub["chat_template_kwargs"] = ctk
                try:
                    return await proxy._backend_specialist_chat(sub)
                except Exception as exc:
                    return {"_error": str(exc)}

            async def _ft_spec_test():
                req_t = {
                    "model": proxy.specialist_backend_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Return ONLY pure assert statements (DO NOT import the module file and DO NOT redefine any class/def from it; "
                            "no prose) testing EVERY numbered/listed bug requirement plus boundary edge cases "
                            "against the code already defined in globals().",
                        },
                        {"role": "user", "content": _ft_req_prompt},
                    ],
                    "max_tokens": 1536,
                    "temperature": 0.1,
                    "reasoning_effort": "none",
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                try:
                    return await proxy._backend_specialist_chat(req_t)
                except Exception:
                    return None

            async def _ft_spec_probe():
                req_p = {
                    "model": proxy.specialist_backend_model,
                    "messages": [
                        {"role": "system", "content": "Return ONLY executable Python code with NO assert statements and NO prose."},
                        {"role": "user", "content": _ft_probe_prompt},
                    ],
                    "max_tokens": 1200,
                    "temperature": 0.1,
                    "reasoning_effort": "none",
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                try:
                    return await proxy._backend_specialist_chat(req_p)
                except Exception:
                    return None

            _s1_edit_res = await _ft_spec_lane()
            _s1_test_res = await _ft_spec_test()
            _s1_probe_res = await _ft_spec_probe()

            # Validate bug-catcher suites with strict AST hygiene:
            # 1) strip self-imports (`from <stem> import ...`) since target module is in globals(),
            # 2) reject suites that redefine target classes/functions (which would shadow patched code!),
            # 3) require genuine AssertionError on original buggy code (never ModuleNotFoundError/NameError!).
            _orig_top_defs: set[str] = set()
            try:
                _orig_ast = ast.parse(_ft_orig)
                _orig_top_defs = {
                    n.name for n in _orig_ast.body if isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                }
            except SyntaxError:
                pass
            _mod_stem = os.path.splitext(os.path.basename(_ft_target))[0]
            _self_imp_re = re.compile(
                rf"^\s*(?:from\s+{re.escape(_mod_stem)}\s+import\b.*|import\s+{re.escape(_mod_stem)}\b.*)$",
                re.M,
            )

            _ft_suites: list[tuple[str, str]] = []  # (origin_fam, code)
            for _fam_lbl, _tres in (("fast", _f1_test_res), ("specialist", _s1_test_res)):
                if not isinstance(_tres, dict):
                    continue
                _traw = ((_tres.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                _tcode = extract_code_block(_traw, "python") or _traw.strip()
                if not _tcode or "assert" not in _tcode:
                    continue
                _tcode = _self_imp_re.sub("", _tcode).strip()
                if not _tcode or any(s == _tcode for _, s in _ft_suites):
                    continue
                try:
                    _t_ast = ast.parse(_tcode)
                except SyntaxError:
                    continue
                if _orig_top_defs and any(
                    isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in _orig_top_defs
                    for n in _t_ast.body
                ):
                    continue
                _orig_p = await asyncio.to_thread(
                    apex_sandbox.execute, _ft_orig + "\n\n" + _tcode, node=None, timeout=4
                )
                if _orig_p.returncode != 0 and "AssertionError" in (_orig_p.stderr or ""):
                    _ft_suites.append((_fam_lbl, _tcode))

            # Evaluate candidate tool calls
            _ft_cands: list[tuple[str, dict[str, Any], str, float, str, int, str]] = []  # (fam, msg, fin, bonus, patched, ctok, sig)
            _ft_prompt_tok = 0
            _ft_swarm_tok = 0
            for _cfam, _cres in (("fast", _f1_0), ("fast", _f1_1), ("specialist", _s1_edit_res)):
                if not isinstance(_cres, dict) or "_error" in _cres:
                    continue
                _u = _cres.get("usage") or {}
                _pt = int(_u.get("prompt_tokens") or 0)
                _ct = int(_u.get("completion_tokens") or 0)
                _ft_prompt_tok = max(_ft_prompt_tok, _pt)
                _ft_swarm_tok += int(_u.get("total_tokens") or (_pt + _ct))
                _ch = (_cres.get("choices") or [{}])[0]
                _msg = _ch.get("message") or {}
                _fin = _ch.get("finish_reason") or "stop"
                if _fin == "length":
                    continue
                _tcs = _msg.get("tool_calls") or []
                _ok_s, _, _bon_s = validate_tool_calls(_tcs, tools, messages=messages)
                if not _ok_s or not _tcs:
                    continue
                _e_ok, _ed, _eb, _ep, _is_red = tool_opt.verify_edit_tool_against_messages(
                    _tcs, messages, tools_spec=tools, allow_fuzzy_salvage=False
                )
                if not _e_ok or _is_red or _ft_target not in (_ep or {}):
                    continue
                _ft_cands.append((_cfam, _msg, _fin, _bon_s + _eb, _ep[_ft_target], _ct, _candidate_signature(_msg)))

            def _coalesce_single_file_edit(msg_in: dict[str, Any], orig_s: str, patched_s: str, fpath: str) -> dict[str, Any]:
                """Deterministically coalesce multiple valid edit_file calls on the same file into 1 minimal atomic edit."""
                tcs_in = msg_in.get("tool_calls") or []
                if len(tcs_in) <= 1 or patched_s == orig_s:
                    return msg_in
                o_lines = orig_s.splitlines(keepends=True)
                p_lines = patched_s.splitlines(keepends=True)
                i0 = 0
                while i0 < len(o_lines) and i0 < len(p_lines) and o_lines[i0] == p_lines[i0]:
                    i0 += 1
                o_end, p_end = len(o_lines), len(p_lines)
                while o_end > i0 and p_end > i0 and o_lines[o_end - 1] == p_lines[p_end - 1]:
                    o_end -= 1
                    p_end -= 1
                # Include 1 line of context if needed for unique verbatim substring match
                c0 = max(0, i0 - 1)
                c1_o = min(len(o_lines), o_end + 1)
                c1_p = min(len(p_lines), p_end + 1)
                old_span = "".join(o_lines[c0:c1_o])
                new_span = "".join(p_lines[c0:c1_p])
                if not old_span or orig_s.count(old_span) != 1 or orig_s.replace(old_span, new_span, 1) != patched_s:
                    old_span = orig_s
                    new_span = patched_s
                if orig_s.replace(old_span, new_span, 1) != patched_s:
                    return msg_in
                first_tc = dict(tcs_in[0])
                fn_obj = dict(first_tc.get("function") or {})
                try:
                    base_args = json.loads(fn_obj.get("arguments") or "{}")
                except Exception:
                    base_args = {}
                old_k = next((k for k in ("old_text", "old_str", "old_string") if k in base_args), "old_text")
                new_k = next((k for k in ("new_text", "new_str", "new_string") if k in base_args), "new_text")
                path_k = next((k for k in ("path", "file_path", "filename") if k in base_args), "path")
                merged_args = {**base_args, path_k: base_args.get(path_k) or fpath, old_k: old_span, new_k: new_span}
                fn_obj["arguments"] = json.dumps(merged_args, ensure_ascii=False)
                first_tc["function"] = fn_obj
                return {**msg_in, "tool_calls": [first_tc]}

            async def _ft_eval_all(cands_in):
                passing: dict[str, list[tuple[dict[str, Any], str, float, int]]] = {}
                best_fail_score = -1
                first_err = ""
                first_suite = _ft_suites[0][1] if _ft_suites else ""
                first_patched = ""
                for _cfam, _msg, _fin, _bon, _patched, _ct, _sig in cands_in:
                    _passed_n = 0
                    _cand_err = ""
                    _cand_suite = ""
                    for _, _sc in _ft_suites:
                        _pp = await asyncio.to_thread(
                            apex_sandbox.execute, _patched + "\n\n" + _sc, node=None, timeout=4
                        )
                        if _pp.returncode == 0:
                            _passed_n += 1
                        elif not _cand_err:
                            _cand_err = (_pp.stderr or _pp.stdout or "AssertionError").strip()[-360:]
                            _cand_suite = _sc
                    if _passed_n == len(_ft_suites):
                        _atomic_msg = _coalesce_single_file_edit(_msg, _ft_orig, _patched, _ft_target)
                        passing.setdefault(_cfam, []).append((_atomic_msg, _fin, _bon, _ct))
                    elif _cand_err and (_passed_n > best_fail_score or (_passed_n == best_fail_score and _cfam == "specialist")):
                        best_fail_score = _passed_n
                        first_err = _cand_err
                        first_suite = _cand_suite
                        first_patched = _patched
                return passing, first_err, first_suite, first_patched

            if _ft_suites and _ft_cands:
                _passing_by_fam, _ft_err1, _ft_fail_sc, _ft_fail_patched = await _ft_eval_all(_ft_cands)
                _suite_fams = {f for f, _ in _ft_suites}
                _cross_cand_ok = ("fast" in _passing_by_fam) and ("specialist" in _passing_by_fam)
                _dual_suite_ok = len(_suite_fams) >= 2 and bool(_passing_by_fam)

                # Wave 1C: 1 ultra-fast sandbox-feedback repair (~1-4s) on Fast + Specialist before paying 90s Inkling escalation!
                if not (_cross_cand_ok or _dual_suite_ok) and _ft_err1:
                    await on_progress(
                        "[ApexSwarm · Tri-Brain Tool Wave 1C] Bug-catcher caught partial/split edit -> running 1 fast sandbox-feedback repair...\n"
                    )
                    _prev_patched_sample = _ft_fail_patched or next((c[4] for c in reversed(_ft_cands) if c[4]), "")
                    _rep_msg_note = (
                        f"[SANDBOX VERIFICATION FEEDBACK] The previous patched `{_ft_target}` FAILED a bug-catcher verification test.\n"
                        f"Previous patched `{_ft_target}` (FAILED):\n```python\n{_prev_patched_sample[:2200]}\n```\n"
                        f"Failing verification test:\n```python\n{_ft_fail_sc[:1400]}\n```\n"
                        f"Error: {_ft_err1}\n"
                        "Inspect the exact cause of that AssertionError (check BOTH get() and set() eviction/expiration/LRU logic). "
                        "Emit EXACTLY ONE single atomic `edit_file` tool call whose `old_text` is an exact verbatim block "
                        f"from the ORIGINAL `{_ft_target}` loaded in the tool output above and whose `new_text` fixes ALL bugs so the test passes 100%."
                    )
                    _rep_base = dict(base_body)
                    _rep_base["messages"] = [*list(base_body.get("messages") or []), {"role": "user", "content": _rep_msg_note}]

                    async def _ft_rep_fast():
                        sub = dict(_rep_base)
                        sub["model"] = proxy.fast_backend_model
                        sub["stream"] = False
                        sub["max_tokens"] = min(max_tokens, 8192)
                        sub["temperature"] = 0.05
                        sub["chat_template_kwargs"] = {"enable_thinking": False}
                        sub.pop("reasoning_effort", None)
                        try:
                            return await proxy._backend_chat(sub, use_fast=True)
                        except Exception as exc:
                            return {"_error": str(exc)}

                    async def _ft_rep_spec():
                        sub = dict(_rep_base)
                        sub["model"] = proxy.specialist_backend_model
                        sub["stream"] = False
                        sub["max_tokens"] = min(max_tokens, 8192)
                        sub["temperature"] = 0.1
                        sub["reasoning_effort"] = "none"
                        sub["chat_template_kwargs"] = {"enable_thinking": False}
                        try:
                            return await proxy._backend_specialist_chat(sub)
                        except Exception as exc:
                            return {"_error": str(exc)}

                    _r_fast = await _ft_rep_fast()
                    _r_spec = await _ft_rep_spec()
                    for _cfam, _cres in (("fast", _r_fast), ("specialist", _r_spec)):
                        if not isinstance(_cres, dict) or "_error" in _cres:
                            continue
                        _u = _cres.get("usage") or {}
                        _pt = int(_u.get("prompt_tokens") or 0)
                        _ct = int(_u.get("completion_tokens") or 0)
                        _ft_prompt_tok = max(_ft_prompt_tok, _pt)
                        _ft_swarm_tok += int(_u.get("total_tokens") or (_pt + _ct))
                        _ch = (_cres.get("choices") or [{}])[0]
                        _msg = _ch.get("message") or {}
                        _fin = _ch.get("finish_reason") or "stop"
                        if _fin == "length":
                            continue
                        _tcs = _msg.get("tool_calls") or []
                        _ok_s, _, _bon_s = validate_tool_calls(_tcs, tools, messages=messages)
                        if not _ok_s or not _tcs:
                            continue
                        _e_ok, _ed, _eb, _ep, _is_red = tool_opt.verify_edit_tool_against_messages(
                            _tcs, messages, tools_spec=tools, allow_fuzzy_salvage=False
                        )
                        if not _e_ok or _is_red or _ft_target not in (_ep or {}):
                            continue
                        _ft_cands.append((_cfam, _msg, _fin, _bon_s + _eb + 0.25, _ep[_ft_target], _ct, _candidate_signature(_msg)))

                    _passing_by_fam, _, _, _ = await _ft_eval_all(_ft_cands)
                    _cross_cand_ok = ("fast" in _passing_by_fam) and ("specialist" in _passing_by_fam)
                    _dual_suite_ok = len(_suite_fams) >= 2 and bool(_passing_by_fam)

                # Differential Behavioral Stress Consensus fallback (v6.2):
                # LLM-written assertion suites occasionally contain impossible hand-calc bugs (0% pass across ALL candidates!).
                # Verify cross-family behavioral consensus on assertion-free probes + require output != buggy original!
                _diff_win = None
                if not (_cross_cand_ok or _dual_suite_ok):
                    _ft_probes: list[str] = []
                    for _pres in (_f1_probe_res, _s1_probe_res):
                        if not isinstance(_pres, dict):
                            continue
                        _praw = ((_pres.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                        _pcode = extract_code_block(_praw, "python") or _praw.strip()
                        _pcode = _self_imp_re.sub("", _pcode).strip()
                        if not _pcode or "print(" not in _pcode:
                            continue
                        try:
                            _past = ast.parse(_pcode)
                        except SyntaxError:
                            continue
                        if _orig_top_defs and any(
                            isinstance(n, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)) and n.name in _orig_top_defs
                            for n in _past.body
                        ):
                            continue
                        if _pcode not in _ft_probes:
                            _ft_probes.append(_pcode)

                    # Keep only non-degenerate assertion suites (suites that pass >= 1 candidate)
                    _active_suites: list[str] = []
                    for _, _sc in _ft_suites:
                        for _, _, _, _, _patched_c, _, _ in _ft_cands:
                            _pp = await asyncio.to_thread(
                                apex_sandbox.execute, _patched_c + "\n\n" + _sc, node=None, timeout=4
                            )
                            if _pp.returncode == 0:
                                _active_suites.append(_sc)
                                break

                    if _ft_probes and any(c[0] == "fast" for c in _ft_cands) and any(c[0] == "specialist" for c in _ft_cands):
                        _orig_p_outs: list[str] = []
                        for _pr in _ft_probes:
                            _op = await asyncio.to_thread(apex_sandbox.execute, _ft_orig + "\n\n" + _pr, node=None, timeout=4)
                            _orig_p_outs.append((_op.stdout or "").strip() if _op.returncode == 0 else f"__RC_{_op.returncode}__")

                        _sig_fams: dict[tuple[str, ...], dict[str, list[tuple[dict[str, Any], str, float, int]]]] = {}
                        for _cfam, _msg, _fin, _bon, _patched, _ct, _ in _ft_cands:
                            # Must pass all non-degenerate assertion suites
                            _ok_act = True
                            for _asc in _active_suites:
                                _ap = await asyncio.to_thread(apex_sandbox.execute, _patched + "\n\n" + _asc, node=None, timeout=4)
                                if _ap.returncode != 0:
                                    _ok_act = False
                                    break
                            if not _ok_act:
                                continue
                            _outs: list[str] = []
                            _non_err_cases = 0
                            _changed_from_orig = False
                            _probe_ok = True
                            for _pi, _pr in enumerate(_ft_probes):
                                _cp = await asyncio.to_thread(apex_sandbox.execute, _patched + "\n\n" + _pr, node=None, timeout=4)
                                if _cp.returncode != 0:
                                    _probe_ok = False
                                    break
                                _so = (_cp.stdout or "").strip()
                                if "ERR:SyntaxError" in _so or "ERR:NameError" in _so:
                                    _probe_ok = False
                                    break
                                _clines = [ln for ln in _so.splitlines() if ln.strip().startswith("CASE")]
                                _non_err_cases += sum(1 for ln in _clines if "ERR:" not in ln)
                                if _so != _orig_p_outs[_pi]:
                                    _changed_from_orig = True
                                _outs.append(_so)
                            if _probe_ok and _changed_from_orig and _non_err_cases >= 4:
                                _k_out = tuple(_outs)
                                _atomic_msg = _coalesce_single_file_edit(_msg, _ft_orig, _patched, _ft_target)
                                _sig_fams.setdefault(_k_out, {}).setdefault(_cfam, []).append((_atomic_msg, _fin, _bon, _ct))

                        for _k_out, _fmap in _sig_fams.items():
                            if "fast" in _fmap and "specialist" in _fmap:
                                _diff_win = max(_fmap["specialist"], key=lambda x: x[2])
                                break

                if _cross_cand_ok or _dual_suite_ok or _diff_win is not None:
                    # Prefer clean-room specialist edit when both pass, else best passing fast edit
                    if _diff_win is not None:
                        _win_msg, _win_fin, _, _win_ct = _diff_win
                        _hit_note = f"differential behavioral consensus across fast+specialist ({len(_ft_probes)} probe(s))"
                    else:
                        _win_pool = _passing_by_fam.get("specialist") or _passing_by_fam.get("fast")
                        _win_msg, _win_fin, _, _win_ct = max(_win_pool, key=lambda x: x[2])
                        _hit_note = f"{len(_ft_suites)}/{len(_ft_suites)} bug-catcher suite(s) across {sorted(_passing_by_fam.keys())}"
                    proxy.stats.sandbox_verified_count += 1
                    await on_progress(
                        f"[ApexSwarm · Tri-Brain Tool Fast-Hit] Verified edit passed {_hit_note} -> instant close!\n"
                    )
                    return (
                        _win_msg,
                        _win_fin,
                        {
                            "prompt_tokens": _ft_prompt_tok,
                            "completion_tokens": _win_ct,
                            "total_tokens": _ft_prompt_tok + _win_ct,
                            "swarm_total_tokens": _ft_swarm_tok,
                        },
                    )
            await on_progress(
                "[ApexSwarm · Tri-Brain Tool Wave 1] No cross-family sandbox consensus -> escalating to full Tier 1 Tool-Swarm...\n"
            )

    if is_spiral:
        proxy.stats.death_spiral_rescues += 1
        await on_progress(
            f"[ApexSwarm · Death-Spiral Rescue (B={lanes})] Detected {err_streak} consecutive tool failures -> "
            f"launching {lanes - n_clean_rescue} clean-context backtrack + {n_clean_rescue} unanchored lanes...\n"
        )
    else:
        await on_progress(
            f"[ApexSwarm · Tier 1 Tool-Swarm] Launching {lanes} parallel lanes over Zero-Copy shared prefix...\n"
        )

    # On Splash use light sampling + low/medium efforts on routine turns, but elevate to medium/high on
    # death-spirals AND multi-requirement Python bugfix turns so low-budget partial patches do not dominate.
    efforts = ["medium", "high", "medium", "high", "medium", "high"] if (is_spiral or is_py_bugfix_turn) else ["low", "medium", "low", "medium", "low", "medium", "low", "medium"]
    budgets = [512, 768, 384, 1024, 512, 768] if (is_spiral or is_py_bugfix_turn) else [256, 512, 192, 640, 384, 512, 256, 768]
    is_splash = proxy.resolved_engine == "splash"
    is_clover = proxy.resolved_engine == "clover"
    temps = (0.4, 0.55, 0.65, 0.5, 0.6, 0.7) if is_clover else ((0.2, 0.35, 0.5, 0.25, 0.4, 0.55) if is_splash else (0.0, 0.2, 0.35, 0.15, 0.3, 0.45))

    is_qwen_primary = "qwen" in str(proxy.backend_model or "").lower()

    async def _one_lane(idx: int):
        use_rescue = (is_spiral and idx < (lanes - n_clean_rescue)) or (not is_spiral and _has_prior_bb)
        sub = dict(rescue_body if use_rescue else base_body)
        sub["model"] = proxy.backend_model
        sub["stream"] = False
        sub["max_tokens"] = min(max_tokens, 24576)
        sub["temperature"] = temps[idx % len(temps)]
        if is_qwen_primary:
            ctk = dict(sub.get("chat_template_kwargs") or {})
            ctk["enable_thinking"] = False
            sub["chat_template_kwargs"] = ctk
            sub.pop("reasoning_effort", None)
            sub.pop("thinking_token_budget", None)
            sub.pop("thinking_budget", None)
        else:
            sub["reasoning_effort"] = efforts[idx % len(efforts)]
            sub["thinking_token_budget"] = budgets[idx % len(budgets)]
        try:
            return await proxy._backend_chat(sub)
        except Exception as exc:
            return {"_error": str(exc)}

    min_quorum = max(2, lanes - 1) if lanes >= 3 else lanes
    _allow_early_tool_cons = (
        os.environ.get("APEX_TOOL_EARLY_CONSENSUS", "1").strip().lower() not in ("0", "false", "no")
        and lanes >= 3
        # Assay Stop-and-Ship Guard (arXiv:2612.10099): never early-ship homogeneous partial patches on py bugfix turns
        and not is_py_bugfix_turn
    )
    if _allow_early_tool_cons:
        def _extract_tool_sig(res: Any) -> tuple[bool, str | None]:
            if not isinstance(res, dict) or "_error" in res:
                return False, None
            ch = (res.get("choices") or [{}])[0]
            if (ch.get("finish_reason") or "stop") == "length":
                return False, None
            msg = ch.get("message") or {}
            tcs = msg.get("tool_calls") or []
            ok_s, _errs_s, _b = validate_tool_calls(tcs, tools, messages=messages)
            if not ok_s or (not tcs and not (msg.get("content") or "").strip()):
                return False, None
            e_ok, _ed, _eb, _ep, is_red = tool_opt.verify_edit_tool_against_messages(
                tcs, messages, tools_spec=tools, allow_fuzzy_salvage=False
            )
            if not e_ok or is_red:
                return False, None
            return True, _candidate_signature(msg)

        raw_outs = await tool_opt.gather_tool_consensus(
            [_one_lane(i) for i in range(lanes)],
            extract_sig=_extract_tool_sig,
            consensus_k=2,
            min_done=min_quorum,
            grace_sec=10.0,
        )
    else:
        _bugfix_spec_task = None
        if (
            is_py_bugfix_turn
            and os.environ.get("APEX_TOOL_STATE_VERIFY", "1").strip().lower() not in ("0", "false", "no", "off")
            and getattr(proxy, "specialist_backend_url", None)
            and getattr(proxy, "specialist_backend_model", None)
        ):
            async def _one_bugfix_specialist():
                spec_sub = dict(base_body)
                spec_sub["model"] = proxy.specialist_backend_model
                spec_sub["stream"] = False
                spec_sub["max_tokens"] = min(max_tokens, 16384)
                spec_sub["temperature"] = 0.15
                spec_sub["reasoning_effort"] = "none"
                try:
                    return await proxy._backend_specialist_chat(spec_sub)
                except Exception as exc:
                    return {"_error": str(exc)}
            _bugfix_spec_task = asyncio.create_task(_one_bugfix_specialist())
        raw_outs = await apex_swarm.gather_with_quorum([_one_lane(i) for i in range(lanes)], min_done=min_quorum, grace_sec=12.0)
        if _bugfix_spec_task is not None:
            try:
                _spec_bugfix_res = await asyncio.wait_for(_bugfix_spec_task, timeout=25.0)
                if isinstance(_spec_bugfix_res, dict) and "_error" not in _spec_bugfix_res:
                    raw_outs = [*raw_outs, _spec_bugfix_res]
            except Exception:
                _bugfix_spec_task.cancel()

    # IMPORTANT: OpenAI `usage.prompt_tokens` MUST reflect 1-lane conversation context size (NOT N× summed across
    # parallel lanes!), otherwise coding harnesses (OMP, Pi, OpenCode) think the context window is full and trigger
    # infinite compaction loops! Keep total parallel compute in `swarm_total_tokens`.
    lane_prompt_tokens = 0
    lane_cached_tokens = 0
    swarm_total_tokens = 0
    valid_candidates: list[tuple[dict[str, Any], str, float, str, int]] = []  # (msg, finish, bonus, sig, comp_tok)
    cand_patched_by_sig: dict[str, dict[str, str]] = {}
    cand_atomic_edit_sigs: set[str] = set()
    cand_redundant_sigs: set[str] = set()
    edit_reject_diags: list[str] = []
    invalid_count = 0

    async def _eval_and_append_candidate(
        res: Any,
        *,
        extra_bonus: float = 0.0,
    ) -> bool:
        nonlocal lane_prompt_tokens, lane_cached_tokens, swarm_total_tokens, invalid_count
        if not isinstance(res, dict) or "_error" in res:
            return False
        u = res.get("usage") or {}
        p_tok = int(u.get("prompt_tokens") or 0)
        c_tok = int(u.get("completion_tokens") or 0)
        t_tok = int(u.get("total_tokens") or (p_tok + c_tok))
        lane_prompt_tokens = max(lane_prompt_tokens, p_tok)
        _pdet = u.get("prompt_tokens_details") if isinstance(u, dict) else None
        if isinstance(_pdet, dict):
            lane_cached_tokens = max(lane_cached_tokens, int(_pdet.get("cached_tokens") or 0))
        swarm_total_tokens += t_tok
        ch = (res.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        fin = ch.get("finish_reason") or "stop"
        if fin == "length":
            invalid_count += 1
            proxy.stats.invalid_tool_calls_rejected += 1
            bb.record_failed_attempt("lane", "finish_reason=length (truncated output)", fingerprint="finish_length")
            return False
        tcs = msg.get("tool_calls") or []
        ok, errs, bonus = validate_tool_calls(tcs, tools, messages=messages)
        if not ok:
            invalid_count += 1
            proxy.stats.invalid_tool_calls_rejected += 1
            _t_lbl = _tool_calls_label(tcs)
            _err_s = "; ".join(str(e) for e in (errs or [])[:2]) or "invalid tool call schema"
            bb.record_failed_attempt(_t_lbl, _err_s, fingerprint=f"schema:{_t_lbl}:{_err_s[:80]}")
            return False
        if not tcs and not (msg.get("content") or "").strip():
            invalid_count += 1
            return False
        e_ok, e_diags, e_bon, e_patched, is_red = tool_opt.verify_edit_tool_against_messages(
            tcs, messages, tools_spec=tools, allow_fuzzy_salvage=True
        )
        if not e_ok:
            invalid_count += 1
            proxy.stats.invalid_tool_calls_rejected += 1
            edit_reject_diags.extend(e_diags)
            _t_lbl = _tool_calls_label(tcs)
            _diag_s = "; ".join(str(d) for d in (e_diags or [])[:2]) or "edit tool verification failed"
            bb.record_failed_attempt(_t_lbl, _diag_s, fingerprint=f"edit:{_t_lbl}:{_diag_s[:80]}")
            return False
        sb_bonus = 0.0
        for p_path, p_code in e_patched.items():
            if p_path.lower().endswith(".py"):
                proc = await asyncio.to_thread(apex_sandbox.execute, p_code, node=None, timeout=3)
                if proc.returncode != 0:
                    invalid_count += 1
                    proxy.stats.invalid_tool_calls_rejected += 1
                    _sb_err = f"sandbox load failed for patched '{p_path}': {(proc.stderr or '')[:160]}"
                    edit_reject_diags.append(_sb_err)
                    bb.record_failed_attempt(f"sandbox:{p_path}", _sb_err, fingerprint=f"sandbox:{p_path}:{_sb_err[:80]}")
                    return False
                sb_bonus += 0.40
        _edit_calls = [
            tc for tc in tcs
            if isinstance(tc, dict) and str(((tc.get("function") or {}).get("name")) or "").lower() in ("edit_file", "replace_file", "patch_file", "str_replace")
        ]
        _atomic_bonus = 0.35 if (e_patched and len(e_patched) == 1 and len(_edit_calls) == 1) else 0.0
        sig = _candidate_signature(msg)
        if e_patched:
            cand_patched_by_sig[sig] = e_patched
            if _atomic_bonus > 0:
                cand_atomic_edit_sigs.add(sig)
        if is_red:
            cand_redundant_sigs.add(sig)
        valid_candidates.append((msg, fin, bonus + e_bon + sb_bonus + _atomic_bonus + extra_bonus, sig, c_tok))
        return True

    for res in raw_outs:
        await _eval_and_append_candidate(res)

    # T1 State-vs-Source Pre-Ship Rescue for Python bugfix edit turns (R2_tool_bugfix guard):
    _has_non_red_edit = any(sig in cand_patched_by_sig for _, _, _, sig, _ in valid_candidates)
    if (
        is_py_bugfix_turn
        and os.environ.get("APEX_TOOL_STATE_VERIFY", "1").strip().lower() not in ("0", "false", "no", "off")
    ):
        need_diag_rescue = not _has_non_red_edit
        need_think_verify = is_qwen_primary and _has_non_red_edit
        if need_diag_rescue or need_think_verify:
            verify_sub = dict(base_body)
            verify_sub["model"] = proxy.backend_model
            verify_sub["stream"] = False
            verify_sub["max_tokens"] = min(max_tokens, 16384)
            verify_sub["temperature"] = 0.2
            if need_diag_rescue:
                _loaded_list = ", ".join(sorted(loaded_files.keys())[:4])
                _diag_note = (
                    f"[STATE-VS-SOURCE GUARD] File(s) {_loaded_list} are ALREADY loaded in the tool output above. "
                    "Do NOT call read_file again. Emit ONE edit_file call with an EXACT verbatim old_text substring "
                    "from the loaded file that fixes ALL listed bugs completely."
                )
                if edit_reject_diags:
                    _diag_note += " Previous rejected attempts: " + " | ".join(edit_reject_diags[:2])
                _bb_diag = bb.render_compact(
                    max_chars=600, slots=("failed_tools", "nogoods", "bugs"), exclude_text=_diag_note
                )
                if _bb_diag:
                    _diag_note += "\n" + _bb_diag
                verify_sub["messages"] = [*list(verify_sub.get("messages") or []), {"role": "user", "content": _diag_note}]
            if is_qwen_primary:
                ctk = dict(verify_sub.get("chat_template_kwargs") or {})
                ctk["enable_thinking"] = True
                verify_sub["chat_template_kwargs"] = ctk
                verify_sub["reasoning_effort"] = "medium"
            else:
                verify_sub["reasoning_effort"] = "high"
                verify_sub["thinking_token_budget"] = 1024
            try:
                v_res = await proxy._backend_chat(verify_sub)
                await _eval_and_append_candidate(v_res, extra_bonus=0.45)
            except Exception:
                pass

    # Drop redundant read_file candidates whenever at least one non-redundant valid candidate exists
    if any(sig not in cand_redundant_sigs for _, _, _, sig, _ in valid_candidates):
        valid_candidates = [c for c in valid_candidates if c[3] not in cand_redundant_sigs]

    # Bug-catcher sandbox verification on Python bugfix turns (>=1 valid patched .py candidate!):
    # Catches homogeneous false-accept partial fixes (Assay 2612.10099) using up to 2 orthogonal test suites,
    # and enforces executable ground-truth priority so unverified vote counts never outrank sandbox-verified fixes.
    bug_catcher_passed_by_sig: dict[str, int] = {}
    distinct_py_sigs = [s for s in dict.fromkeys(c[3] for c in valid_candidates) if s in cand_patched_by_sig]
    if (
        is_py_bugfix_turn
        and len(distinct_py_sigs) >= 1
        and os.environ.get("APEX_TOOL_STATE_VERIFY", "1").strip().lower() not in ("0", "false", "no", "off")
    ):
        target_path = next((p for p in loaded_files if p.lower().endswith(".py")), "")
        if target_path and all(target_path in cand_patched_by_sig.get(s, {}) for s in distinct_py_sigs):
            orig_src = loaded_files[target_path]
            _bug_req_prompt = (
                f"User bug requirements:\n{_last_user_text(messages)[:1800]}\n\n"
                f"Original buggy `{target_path}`:\n```python\n{orig_src[:3200]}\n```\n"
                "Write a COMPACT standalone Python 3 assert script (<= 30 lines, no comments, no prose, code only) "
                "verifying EVERY SINGLE numbered/listed bug requirement independently with deterministic clocks/inputs:"
            )
            test_req_prim = {
                "model": proxy.backend_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Return ONLY pure assert statements (DO NOT import the module file and DO NOT redefine any class/def from it; "
                        "no prose) that independently asserts EVERY single bug requirement stated by the user "
                        "against the classes/functions already defined in globals().",
                    },
                    {"role": "user", "content": _bug_req_prompt},
                ],
                "max_tokens": 3072,
                "temperature": 0.0,
                "stream": False,
            }
            if is_qwen_primary:
                test_req_prim["chat_template_kwargs"] = {"enable_thinking": False}
            else:
                test_req_prim["reasoning_effort"] = "minimal"
                test_req_prim["thinking_token_budget"] = 192

            test_jobs = [proxy._backend_chat(test_req_prim)]
            _has_spec = bool(getattr(proxy, "specialist_backend_url", None) and getattr(proxy, "specialist_backend_model", None))
            if _has_spec:
                test_req_spec = {
                    "model": proxy.specialist_backend_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "Return ONLY pure assert statements (DO NOT import the module file and DO NOT redefine any class/def from it; "
                            "no prose) testing EVERY numbered/listed bug requirement plus boundary edge cases "
                            "against the code already defined in globals().",
                        },
                        {"role": "user", "content": _bug_req_prompt},
                    ],
                    "max_tokens": 3072,
                    "temperature": 0.1,
                    "reasoning_effort": "none",
                    "stream": False,
                }
                test_jobs.append(proxy._backend_specialist_chat(test_req_spec))
            try:
                t_outs = await asyncio.gather(*test_jobs, return_exceptions=True)
                valid_bug_suites: list[str] = []
                for t_out in t_outs:
                    if not isinstance(t_out, dict):
                        continue
                    t_raw = ((t_out.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
                    t_code = extract_code_block(t_raw, "python") or t_raw.strip()
                    if not t_code or "assert" not in t_code or t_code in valid_bug_suites:
                        continue
                    try:
                        compile(t_code, "<bug_catcher>", "exec")
                    except SyntaxError:
                        continue
                    orig_proc = await asyncio.to_thread(
                        apex_sandbox.execute, orig_src + "\n\n" + t_code, node=None, timeout=4
                    )
                    if orig_proc.returncode != 0:
                        valid_bug_suites.append(t_code)

                if valid_bug_suites:
                    first_fail_err = ""
                    first_fail_suite = valid_bug_suites[0]
                    for s in distinct_py_sigs[:6]:
                        passed_n = 0
                        for suite_src in valid_bug_suites:
                            p_proc = await asyncio.to_thread(
                                apex_sandbox.execute, cand_patched_by_sig[s][target_path] + "\n\n" + suite_src, node=None, timeout=4
                            )
                            if p_proc.returncode == 0:
                                passed_n += 1
                            elif not first_fail_err:
                                first_fail_err = (p_proc.stderr or p_proc.stdout or "assertion failed").strip()[-400:]
                                first_fail_suite = suite_src
                        bug_catcher_passed_by_sig[s] = passed_n

                    best_passed = max(bug_catcher_passed_by_sig.values(), default=0)
                    # If NO current patch passed ALL verified bug-catcher suites, run 1 targeted sandbox-feedback repair!
                    if best_passed < len(valid_bug_suites) and first_fail_err:
                        rep_sub = dict(base_body)
                        rep_sub["stream"] = False
                        rep_sub["max_tokens"] = min(max_tokens, 16384)
                        rep_sub["temperature"] = 0.15
                        bb.record_counterexample(f"bug_catcher:{target_path}", first_fail_err[:240])
                        rep_note = (
                            f"[STATE-VS-SOURCE SANDBOX FEEDBACK] Previous partial edit(s) to `{target_path}` FAILED "
                            f"the bug-verification tests:\n```python\n{first_fail_suite[:1400]}\n```\n"
                            f"Error:\n{first_fail_err}\n"
                            "Emit ONE complete `edit_file` call replacing the relevant block of the ORIGINAL file "
                            "loaded above so that ALL numbered bug requirements pass simultaneously."
                        )
                        _bb_rep = bb.render_compact(
                            max_chars=600, slots=("failed_tools", "nogoods", "bugs"), exclude_text=rep_note
                        )
                        if _bb_rep:
                            rep_note += "\n" + _bb_rep
                        rep_sub["messages"] = [*list(rep_sub.get("messages") or []), {"role": "user", "content": rep_note}]
                        rep_jobs = []
                        if _has_spec:
                            spec_rep = dict(rep_sub)
                            spec_rep["reasoning_effort"] = "none"
                            rep_jobs.append(proxy._backend_specialist_chat(spec_rep))
                        prim_rep = dict(rep_sub)
                        prim_rep["model"] = proxy.backend_model
                        if is_qwen_primary:
                            prim_rep["chat_template_kwargs"] = {"enable_thinking": False}
                        else:
                            prim_rep["reasoning_effort"] = "high"
                            prim_rep["thinking_token_budget"] = 1024
                        rep_jobs.append(proxy._backend_chat(prim_rep))
                        try:
                            rep_outs = await asyncio.gather(*rep_jobs, return_exceptions=True)
                            for rep_out in rep_outs:
                                if not isinstance(rep_out, dict):
                                    continue
                                added = await _eval_and_append_candidate(rep_out, extra_bonus=0.50)
                                if added:
                                    rep_sig = valid_candidates[-1][3]
                                    rep_patched = cand_patched_by_sig.get(rep_sig, {}).get(target_path)
                                    if rep_patched:
                                        r_passed = 0
                                        for suite_src in valid_bug_suites:
                                            r_proc = await asyncio.to_thread(
                                                apex_sandbox.execute, rep_patched + "\n\n" + suite_src, node=None, timeout=4
                                            )
                                            if r_proc.returncode == 0:
                                                r_passed += 1
                                        bug_catcher_passed_by_sig[rep_sig] = max(
                                            bug_catcher_passed_by_sig.get(rep_sig, 0), r_passed
                                        )
                                        if r_passed == len(valid_bug_suites):
                                            await on_progress(
                                                "[ApexSwarm · State-vs-Source Sandbox] Feedback-guided repair passed all bug-catcher tests!\n"
                                            )
                                            if memory_store is not None and memory_namespace and first_fail_err and not _recorded_bug_catcher_lesson:
                                                _err_ln = _compact_error_line(first_fail_err, 130)
                                                _t_name = Path(target_path).name or target_path
                                                _record_oracle_lesson_safe(
                                                    memory_store,
                                                    memory_namespace,
                                                    error_signature=f"bug_catcher:{_t_name}:{_err_ln}",
                                                    guardrail=f"When editing {_t_name}, verify patch resolves ({_err_ln[:110]}) before finalizing edit_file.",
                                                    scope_pattern=f"tool_swarm:{_t_name}",
                                                    session_id=_ts_session_id,
                                                    repo_root=_ts_repo_root,
                                                )
                                                _recorded_bug_catcher_lesson = True
                        except Exception:
                            pass

                    _bug_catcher_ran = True
                    if any(v > 0 for v in bug_catcher_passed_by_sig.values()):
                        valid_candidates = [
                            (m, f, b + 3.0 * float(bug_catcher_passed_by_sig.get(s, 0)), s, ct)
                            for (m, f, b, s, ct) in valid_candidates
                        ]
                        _n_pass_any = sum(1 for v in bug_catcher_passed_by_sig.values() if v > 0)
                        await on_progress(
                            f"[ApexSwarm · State-vs-Source Sandbox] Bug-catcher verified {_n_pass_any}/{len(bug_catcher_passed_by_sig)} candidate patch(es) across {len(valid_bug_suites)} suite(s).\n"
                        )
                        _grade_playbooks_safe(memory_store, _ts_pb_ids, True)
                    else:
                        _grade_playbooks_safe(memory_store, _ts_pb_ids, False)
            except Exception:
                pass

    if (is_spiral or not valid_candidates) and getattr(proxy, "specialist_backend_url", None) and getattr(proxy, "specialist_backend_model", None):
        spec_sub = dict(rescue_body if is_spiral else base_body)
        if isinstance(spec_sub.get("messages"), list):
            spec_sub["messages"] = compact_messages_for_critic(spec_sub["messages"], keep_last_reasoning=0)
        _spec_tail = "\n".join(_text_of(m.get("content")) for m in (spec_sub.get("messages") or [])[-3:])
        _bb_spec = bb.render_compact(
            max_chars=600, slots=("failed_tools", "nogoods", "bugs"), exclude_text=_spec_tail
        )
        if _bb_spec and not _prior_bb_hint:
            spec_sub = _append_zone4_blackboard_hint(
                spec_sub,
                "[L0 AVOIDED FAILURES — do NOT repeat these rejected tool calls]\n" + _bb_spec,
            )
        spec_sub["stream"] = False
        spec_sub["max_tokens"] = min(max_tokens, 16384)
        spec_sub["temperature"] = 0.2
        spec_sub["reasoning_effort"] = "none"
        try:
            spec_res = await proxy._backend_specialist_chat(spec_sub)
            s_ch = (spec_res.get("choices") or [{}])[0]
            s_msg = s_ch.get("message") or {}
            s_fin = s_ch.get("finish_reason") or "stop"
            s_ctok = int((spec_res.get("usage") or {}).get("completion_tokens") or 0)
            swarm_total_tokens += int((spec_res.get("usage") or {}).get("total_tokens") or s_ctok)
            if s_fin != "length":
                s_tcs = s_msg.get("tool_calls") or []
                s_ok, _, s_bonus = validate_tool_calls(s_tcs, tools, messages=messages)
                if s_ok and (s_tcs or (s_msg.get("content") or "").strip()):
                    valid_candidates.append((s_msg, s_fin, s_bonus + 0.35, _candidate_signature(s_msg), s_ctok))
        except Exception:
            pass

    def _make_usage(comp_tok: int) -> dict[str, Any]:
        u_out: dict[str, Any] = {
            "prompt_tokens": lane_prompt_tokens,
            "completion_tokens": comp_tok,
            "total_tokens": lane_prompt_tokens + comp_tok,
            "swarm_total_tokens": swarm_total_tokens,
        }
        if lane_cached_tokens > 0:
            u_out["prompt_tokens_details"] = {"cached_tokens": lane_cached_tokens}
        return u_out

    def _finalize_tool_swarm_memory(win_msg: dict[str, Any]) -> None:
        if memory_store is None or not memory_namespace:
            return
        if invalid_count > 0 and not _recorded_bug_catcher_lesson:
            try:
                failed_entries = (bb.snapshot().get("slots") or {}).get("failed_tools") or {}
                for _entry in failed_entries.values():
                    val = _entry.get("value") if isinstance(_entry, dict) else {}
                    if not isinstance(val, dict):
                        continue
                    fp = str(val.get("fingerprint") or "")
                    if fp == "finish_length":
                        continue
                    t_lbl = str(val.get("tool_or_lane") or "tool_call").strip() or "tool_call"
                    err_s = _compact_error_line(str(val.get("error_summary") or ""), 115)
                    if not err_s:
                        continue
                    win_lbl = _tool_calls_label(win_msg.get("tool_calls") or [])
                    _record_oracle_lesson_safe(
                        memory_store,
                        memory_namespace,
                        error_signature=f"tool_schema:{t_lbl}:{err_s}",
                        guardrail=f"Avoid invalid {t_lbl} call ({err_s[:105]}); emit schema-valid arguments for {win_lbl}.",
                        scope_pattern=f"tool_schema:{t_lbl}",
                        session_id=_ts_session_id,
                        repo_root=_ts_repo_root,
                    )
                    break
            except Exception:
                pass
        if not _bug_catcher_ran and _ts_pb_ids and invalid_count > 0:
            _grade_playbooks_safe(memory_store, _ts_pb_ids, True)

    if not valid_candidates:
        if invalid_count > 0 and not _bug_catcher_ran:
            _grade_playbooks_safe(memory_store, _ts_pb_ids, False)
        # Fallback to first raw non-error response if every lane tripped a strict check
        first_ok = next((r for r in raw_outs if isinstance(r, dict) and "_error" not in r), None)
        if first_ok is None:
            raise RuntimeError("All Tool-Swarm lanes failed on backend")
        ch0 = (first_ok.get("choices") or [{}])[0]
        c0 = int((first_ok.get("usage") or {}).get("completion_tokens") or 0)
        return ch0.get("message") or {"role": "assistant", "content": ""}, ch0.get("finish_reason") or "stop", _make_usage(c0)

    sig_counts = Counter(sig for _, _, _, sig, _ in valid_candidates)
    await on_progress(
        f"[ApexSwarm · Tier 1] {len(valid_candidates)}/{lanes} valid candidates "
        f"(rejected {invalid_count} invalid schema/syntax) -> {len(sig_counts)} distinct action cluster(s).\n"
    )

    # Rank unique clusters by (vote_count + syntax_bonus)
    best_by_sig: dict[str, tuple[dict[str, Any], str, float, int]] = {}
    for msg, fin, bonus, sig, c_tok in valid_candidates:
        if sig not in best_by_sig or bonus > best_by_sig[sig][2]:
            best_by_sig[sig] = (msg, fin, bonus, c_tok)

    ranked_sigs = sorted(
        best_by_sig.keys(),
        key=lambda s: (bug_catcher_passed_by_sig.get(s, 0), sig_counts[s] + best_by_sig[s][2], sig_counts[s]),
        reverse=True,
    )
    top_sig = ranked_sigs[0]
    _top_bc_strict_win = (
        len(ranked_sigs) >= 2
        and (
            bug_catcher_passed_by_sig.get(top_sig, 0) > bug_catcher_passed_by_sig.get(ranked_sigs[1], 0)
            or (
                bug_catcher_passed_by_sig.get(top_sig, 0) >= 1
                and bug_catcher_passed_by_sig.get(top_sig, 0) == bug_catcher_passed_by_sig.get(ranked_sigs[1], 0)
                and top_sig in cand_atomic_edit_sigs
                and ranked_sigs[1] not in cand_atomic_edit_sigs
            )
        )
    )
    if len(ranked_sigs) == 1 or _top_bc_strict_win or sig_counts[top_sig] >= sig_counts[ranked_sigs[1]] + 2:
        win_msg, win_fin, _, win_ctok = best_by_sig[top_sig]
        _finalize_tool_swarm_memory(win_msg)
        await on_progress(
            f"[ApexSwarm · Tier 1] Clear consensus ({sig_counts[top_sig]}/{len(valid_candidates)} votes); emitting verified action.\n"
        )
        return win_msg, win_fin, _make_usage(win_ctok)

    # Close race between top-2 distinct actions -> position-swapped pairwise SPCT judge!
    sig_a, sig_b = ranked_sigs[0], ranked_sigs[1]
    msg_a, fin_a, _, ctok_a = best_by_sig[sig_a]
    msg_b, fin_b, _, ctok_b = best_by_sig[sig_b]
    await on_progress(
        f"[ApexSwarm · Tier 1] Close race ({sig_counts[sig_a]} vs {sig_counts[sig_b]}) -> running position-swapped SPCT judge...\n"
    )

    def _fmt_cand(m: dict[str, Any]) -> str:
        if m.get("tool_calls"):
            return json.dumps(m["tool_calls"], ensure_ascii=False)[:2400]
        return str(m.get("content") or "")[:2400]

    ctx_tail = _last_user_text(messages)[-1800:]
    if messages and messages[-1].get("role") == "tool":
        ctx_tail += "\n\nLatest tool output:\n" + _text_of(messages[-1].get("content"))[-1200:]

    async def _judge_pair(left: str, right: str) -> str:
        jp = {
            "model": proxy.backend_model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are a strict coding agent verifier. Compare candidate action A vs B "
                    "for correctness, safety, exact tool schema compliance, and progress toward the user's goal. "
                    "Reply with ONE single character: A or B.",
                },
                {
                    "role": "user",
                    "content": f"Context:\n{ctx_tail}\n\nCandidate A:\n{left}\n\nCandidate B:\n{right}\n\nWinner (A or B):",
                },
            ],
            "max_tokens": 128,
            "temperature": 0.0,
            "reasoning_effort": "minimal",
            "thinking_token_budget": 64,
        }
        out = await proxy._backend_chat(jp)
        return ((out.get("choices") or [{}])[0].get("message") or {}).get("content") or ""

    v1, v2 = await asyncio.gather(
        _judge_pair(_fmt_cand(msg_a), _fmt_cand(msg_b)),
        _judge_pair(_fmt_cand(msg_b), _fmt_cand(msg_a)),
    )
    norm = [v.strip(" .`*\n").upper() for v in (v1, v2)]
    if norm == ["B", "A"]:
        _finalize_tool_swarm_memory(msg_b)
        await on_progress("[ApexSwarm · Tier 1] Pairwise judge selected candidate B.\n")
        return msg_b, fin_b, _make_usage(ctok_b)
    _finalize_tool_swarm_memory(msg_a)
    await on_progress("[ApexSwarm · Tier 1] Pairwise judge selected candidate A.\n")
    return msg_a, fin_a, _make_usage(ctok_a)


async def run_python_verifier_lanes(
    proxy: Any,
    prompt: str,
    on_progress,
    agg_usage: dict[str, int],
    n_lanes: int = 2,
    max_turns: int = 3,
) -> tuple[list[tuple[str, str]], list[str]]:
    """Run independent multi-turn Python REPL sessions via tool-calling `run_python` in apex_sandbox.

    Tool calls cleanly terminate overlong <think> chains on Inkling-2-Mini and allow 1-2 repair rounds
    when a script hits a runtime error or CPU timeout (rc=-24 / 124).
    Returns (verified_executions[(code, stdout)], verified_final_answers[str]).
    """
    await on_progress(
        f"[ApexSwarm · Python REPL] Running {n_lanes} parallel multi-turn `run_python` sessions in apex_sandbox...\n"
    )
    verifier_angles = (
        "Use `run_python` to write a fast, exact Python 3 stdlib script (avoid huge brute-force or unbounded Fraction loops; "
        "use modular arithmetic, small-case pattern checking, or numerical/symbolic checks). Verify your result, then give the final formatted answer.",
        "Use `run_python` with an independent mathematical formulation (e.g., coordinate/complex-number geometry, direct simulation, "
        "or recurrence/polynomial root check) to cross-verify the exact answer, then present the final formatted answer.",
    )

    async def _one_repl(lane_idx: int) -> tuple[list[tuple[str, str]], str]:
        msgs: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": "You are an expert mathematical problem solver with access to `run_python` (Python 3 stdlib, 8s CPU timeout). "
                "Call `run_python` promptly to test ideas, compute exact values, and verify edge cases rather than doing error-prone hand arithmetic. "
                "If a script times out or errors, simplify/optimize the algorithm and call `run_python` again. "
                "Once verified by `run_python`, reply with the concise final answer preserving the user's exact requested format (e.g. \\boxed{...}).",
            },
            {
                "role": "user",
                "content": f"{prompt[:3500]}\n\nApproach: {verifier_angles[lane_idx % len(verifier_angles)]}",
            },
        ]
        lane_execs: list[tuple[str, str]] = []
        final_reply = ""
        for turn in range(max_turns):
            out = await proxy._backend_chat(
                {
                    "model": proxy.backend_model,
                    "messages": msgs,
                    "tools": [_RUN_PYTHON_TOOL],
                    "tool_choice": "auto",
                    "max_tokens": 8192,
                    "temperature": 0.35 if lane_idx == 0 else 0.6,
                    "reasoning_effort": "low" if turn == 0 else "medium",
                }
            )
            u = out.get("usage") or {}
            _add_swarm_usage(agg_usage, u)
            ch0 = (out.get("choices") or [{}])[0]
            msg0 = ch0.get("message") or {}
            txt = (msg0.get("content") or "").strip()
            tcs = msg0.get("tool_calls") or []

            if tcs:
                msgs.append({"role": "assistant", "content": txt or None, "tool_calls": tcs})
                for tc in tcs[:2]:
                    tc_id = tc.get("id") or f"call_py_{lane_idx}_{turn}"
                    fn = tc.get("function") or {}
                    raw_args = fn.get("arguments") or "{}"
                    code = ""
                    try:
                        parsed = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                        if isinstance(parsed, dict):
                            code = str(parsed.get("code") or "").strip()
                    except Exception:
                        code = extract_code_block(str(raw_args), "python")
                    if not code:
                        tool_resp = "Error: empty `code` argument. Pass executable Python 3 stdlib code."
                    else:
                        proc = await asyncio.to_thread(apex_sandbox.execute, code, node=None, timeout=8)
                        stdout_s = (proc.stdout or "").strip()
                        stderr_s = (proc.stderr or "").strip()
                        if proc.returncode == 0 and stdout_s:
                            lane_execs.append((code[:3000], stdout_s[:1200]))
                            tool_resp = f"exit_code=0\nstdout:\n{stdout_s[:2000]}"
                        elif proc.returncode in (-24, 124):
                            tool_resp = (
                                f"exit_code={proc.returncode} (CPU TIME LIMIT >8s). "
                                "Your algorithm was too slow or blew up integer/Fraction bit-size. "
                                "Switch to cycle/period detection, modular arithmetic, closed-form reduction, or float/root-finding and retry!"
                            )
                        else:
                            tool_resp = f"exit_code={proc.returncode}\nstdout:\n{stdout_s[:600]}\nstderr:\n{stderr_s[-1200:]}"
                    msgs.append({"role": "tool", "tool_call_id": tc_id, "name": "run_python", "content": tool_resp})
                continue

            # No tool_call emitted: check if model emitted a fenced Python block directly on Turn 0
            if not lane_execs and turn < max_turns - 1 and txt:
                fenced = extract_code_block(txt, "python")
                if fenced and len(fenced) >= 20 and ("print(" in fenced or "def " in fenced):
                    proc = await asyncio.to_thread(apex_sandbox.execute, fenced, node=None, timeout=8)
                    stdout_s = (proc.stdout or "").strip()
                    stderr_s = (proc.stderr or "").strip()
                    if proc.returncode == 0 and stdout_s:
                        lane_execs.append((fenced[:3000], stdout_s[:1200]))
                        msgs.append({"role": "assistant", "content": txt})
                        msgs.append(
                            {
                                "role": "user",
                                "content": f"Sandbox execution result (exit_code=0):\n{stdout_s[:1500]}\n\nNow state the final verified answer cleanly.",
                            }
                        )
                        continue
            if txt:
                final_reply = txt
            elif lane_execs:
                # Had a verified sandbox stdout, recover concise final answer from reasoning/stdout
                r_txt = _extract_reasoning_text(ch0)
                if r_txt:
                    final_reply = await proxy._recover_truncated_scratchpad(
                        prompt[:1500] + f"\n\nVerified Python stdout:\n{lane_execs[-1][1]}", r_txt, agg_usage
                    )
            break
        return lane_execs, final_reply

    results = await asyncio.gather(*(_one_repl(i) for i in range(n_lanes)), return_exceptions=True)
    verified_execs: list[tuple[str, str]] = []
    verified_answers: list[str] = []
    for r in results:
        if isinstance(r, tuple):
            lex, freply = r
            verified_execs.extend(lex)
            if lex and freply:
                verified_answers.append(freply)
    return verified_execs, verified_answers
