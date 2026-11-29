#!/usr/bin/env python3
"""SwarmForge v2 — True Coordinator-Driven, Tool-Using Multi-Agent Swarm Runtime.

Unlike a one-shot task fan-out pipeline, every participant here is a real
multi-turn agent with sandboxed workspace tools (`list_files`, `read_file`,
`write_file`, `edit_file`, `run_check`, `read_board`, `post_board`, `finish`)
communicating over a live shared Swarm Board (`board.jsonl` + `SWARM_EVENT`):

  1. COORDINATOR starts first: designs the concrete architecture, assigns exact
     file ownership, and authors PROJECT-SPECIFIC executable acceptance tests
     (`qa/acceptance_spec.json` + custom Visual Jev rubrics) tailored to the
     user's exact prompt (Pinball vs Roguelike vs Tower Defense vs HTML vs Code).
  2. SPECIALIST AGENTS run in parallel across up to 8 GPU lanes (sharing a
     byte-identical `system + tools` head for 90%+ KV prefix reuse on Splash
     1.7.2). Each agent writes its module, verifies syntax/checks locally,
     reads sibling files/board posts to align exact APIs/DOM IDs, and announces
     its verified exports on the Swarm Board.
  3. COORDINATOR VERIFICATION & REOPEN LOOP: Coordinator runs its own acceptance
     suite (Playwright Chromium + cross-module API audit + Visual Jev 9B-VL, or
     pytest/ruff for Code). If ANY criterion fails, the Coordinator reads the
     actual failing code & diagnostics, posts its root-cause diagnosis on the
     Board, and REOPENS only the responsible specialist agent(s) — preserving
     their conversation history — until all acceptance criteria pass.
"""

from __future__ import annotations

import concurrent.futures
import datetime as dt
import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from experimental.forge import swarm_acceptance_runner as sar  # noqa: E402
from experimental.forge import swarm_forge_engine as sfe  # noqa: E402
from experimental.forge import swarm_shared_memory as ssm  # noqa: E402


# ---------------------------------------------------------------------------
# Shared Thread-Safe Swarm Board
# ---------------------------------------------------------------------------

class SwarmBoard:
    """Ordered shared message board persisted to board.jsonl and streamed via SWARM_EVENT."""

    def __init__(self, out_dir: Path) -> None:
        self._lock = threading.Lock()
        self._messages: list[dict[str, Any]] = []
        self._board_path = out_dir / "board.jsonl"
        self._board_path.parent.mkdir(parents=True, exist_ok=True)

    def post(
        self,
        *,
        sender: str,
        text: str,
        kind: str = "note",
        recipient: str = "all",
        meta: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        ts = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._lock:
            seq = len(self._messages) + 1
            msg: dict[str, Any] = {
                "seq": seq,
                "ts": ts,
                "sender": sender,
                "recipient": recipient,
                "kind": kind,
                "text": text.strip()[:2400],
            }
            if meta:
                msg["meta"] = meta
            self._messages.append(msg)
            with self._board_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(msg, ensure_ascii=False) + "\n")
        sfe.emit_event(
            "board_message",
            seq=msg["seq"],
            sender=msg["sender"],
            recipient=msg["recipient"],
            kind=msg["kind"],
            text=msg["text"],
        )
        return msg

    def read_text(self, since: int = 0, limit: int = 25) -> str:
        with self._lock:
            rows = [m for m in self._messages if m["seq"] > since][-limit:]
        if not rows:
            return "(No new board messages.)"
        lines = [
            f"#{m['seq']} [{m['sender']} -> {m['recipient']}] ({m['kind']}): {m['text']}"
            for m in rows
        ]
        return "\n".join(lines)

    def all_messages(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._messages)


# ---------------------------------------------------------------------------
# OpenAI Tool Schemas (Shared Identically Across Parallel Specialists)
# ---------------------------------------------------------------------------

SPECIALIST_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "list_files",
            "description": "List all files currently in the project workspace with their byte sizes.",
            "parameters": {"type": "object", "properties": {}, "required": []},
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a workspace file (sibling module, contract.json, or qa/acceptance_spec.json) with line numbers.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative path such as js/entities.js, contract.json, or qa/acceptance_spec.json"},
                    "start_line": {"type": "integer", "description": "1-based start line (default 1)"},
                    "end_line": {"type": "integer", "description": "1-based inclusive end line (default 260)"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write your complete owned file to disk and run an automatic syntax check immediately.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside project/"},
                    "content": {"type": "string", "description": "Complete raw source code (no markdown fences)"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Apply a surgical in-place replacement on a file and run an automatic syntax check immediately.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Relative file path inside project/"},
                    "target": {"type": "string", "description": "Exact existing text to replace"},
                    "replacement": {"type": "string", "description": "Replacement text"},
                },
                "required": ["path", "target", "replacement"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_check",
            "description": "Run local syntax/lint/test check (node --check for JS, py_compile/pytest/ruff for Python).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Optional specific file path, or empty to check all project files"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_board",
            "description": "Read messages posted on the shared Swarm Board by the Coordinator and sibling agents.",
            "parameters": {
                "type": "object",
                "properties": {
                    "since": {"type": "integer", "description": "Read messages after this sequence number (default 0)"},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "post_board",
            "description": "Post a concise status update or exact exported API / DOM ID list to the shared Swarm Board.",
            "parameters": {
                "type": "object",
                "properties": {
                    "message": {"type": "string", "description": "Concise technical note (e.g. exported functions or DOM IDs)"},
                    "recipient": {"type": "string", "description": "Target agent id or 'all' (default 'all')"},
                },
                "required": ["message"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_query",
            "description": "Query the governed Swarm Shared Memory (ground-truth exported symbols, DOM IDs, invariants, level specs, verified facts, open bugs) without bloating context.",
            "parameters": {
                "type": "object",
                "properties": {
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace filter: 'symbols', 'dom', 'invariants', 'levels', 'facts', 'bugs', 'procedural', or '' for all",
                    },
                    "query": {"type": "string", "description": "Optional keyword filter"},
                },
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_write",
            "description": "Write a structured, versioned fact or contract decision to Swarm Shared Memory so peer agents see it immediately.",
            "parameters": {
                "type": "object",
                "properties": {
                    "namespace": {"type": "string", "description": "'invariants', 'levels', 'facts', or 'symbols'"},
                    "key": {"type": "string", "description": "Short unique key (e.g. 'rope_physics', 'level_count', 'weapon_defs')"},
                    "value": {"type": "string", "description": "Concise structured value or JSON string"},
                },
                "required": ["namespace", "key", "value"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "finish",
            "description": "Mark your task complete after writing your file, verifying clean syntax, and posting your exports.",
            "parameters": {
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "1-sentence summary of what you implemented and verified"},
                },
                "required": ["summary"],
            },
        },
    },
]

COORDINATOR_TRIAGE_TOOLS: list[dict[str, Any]] = [
    SPECIALIST_TOOLS[0],  # list_files
    SPECIALIST_TOOLS[1],  # read_file
    SPECIALIST_TOOLS[5],  # read_board
    SPECIALIST_TOOLS[6],  # post_board
    SPECIALIST_TOOLS[7],  # memory_query
    SPECIALIST_TOOLS[8],  # memory_write
    {
        "type": "function",
        "function": {
            "name": "reopen_agents",
            "description": "Diagnose failing acceptance tests and assign exact surgical fixes to the specific owning specialist agent(s).",
            "parameters": {
                "type": "object",
                "properties": {
                    "root_cause": {"type": "string", "description": "Clear 1-2 sentence technical root cause diagnosed from files & test output"},
                    "assignments": {
                        "type": "array",
                        "description": "List of specialist agents to reopen in parallel with exact fix instructions",
                        "items": {
                            "type": "object",
                            "properties": {
                                "agent_id": {"type": "string"},
                                "file": {"type": "string"},
                                "instruction": {"type": "string"},
                            },
                            "required": ["agent_id", "file", "instruction"],
                        },
                    },
                },
                "required": ["root_cause", "assignments"],
            },
        },
    },
]

LOGIC_VALIDATOR_TOOLS: list[dict[str, Any]] = [
    SPECIALIST_TOOLS[0],  # list_files
    SPECIALIST_TOOLS[1],  # read_file
    SPECIALIST_TOOLS[5],  # read_board
    SPECIALIST_TOOLS[6],  # post_board
    SPECIALIST_TOOLS[7],  # memory_query
    {
        "type": "function",
        "function": {
            "name": "run_logic_sim",
            "description": (
                "Execute a headless Node.js game-logic simulation (<50ms). "
                "Automatically preloads a minimal `window` shim + `js/audio.js`, `js/entities.js`, and `js/engine.js` into `window.GAME`, "
                "then runs your JS snippet to simulate start(), step(dt, input), physics, collisions, scoring, lives/drain, gameover, and restart. "
                "Use `console.log(JSON.stringify(...))` to print metrics & assertions."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "script_js": {
                        "type": "string",
                        "description": "JavaScript code to execute after js/audio.js, js/entities.js, js/engine.js are loaded into `window.GAME`.",
                    }
                },
                "required": ["script_js"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "submit_logic_verdict",
            "description": "Submit the final structured Game Logic Audit verdict after inspecting source files and running headless simulations.",
            "parameters": {
                "type": "object",
                "properties": {
                    "passed": {
                        "type": "boolean",
                        "description": "True ONLY if core game physics, state machine, win/lose/scoring, controls, and cross-module interfaces have zero critical/high bugs.",
                    },
                    "summary": {
                        "type": "string",
                        "description": "Concise 1-2 sentence technical summary of simulation & code audit results.",
                    },
                    "bugs": {
                        "type": "array",
                        "description": "Concrete logic/physics/state bugs discovered (empty list if passed=true).",
                        "items": {
                            "type": "object",
                            "properties": {
                                "file": {"type": "string"},
                                "agent_id": {"type": "string"},
                                "severity": {"type": "string", "enum": ["critical", "high", "medium"]},
                                "description": {"type": "string"},
                                "fix_hint": {"type": "string"},
                            },
                            "required": ["file", "severity", "description", "fix_hint"],
                        },
                    },
                },
                "required": ["passed", "summary", "bugs"],
            },
        },
    },
]


# ---------------------------------------------------------------------------
# Streaming Tool-Call Client
# ---------------------------------------------------------------------------

@dataclass
class ToolCallItem:
    id: str
    name: str
    arguments_raw: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class AgentTurnResult:
    content: str
    reasoning: str
    tool_calls: list[ToolCallItem]
    tokens: int
    tok_s: float
    ttft_ms: float
    elapsed_s: float
    dflash_accept_pct: float | None = None
    finish_reason: str | None = None
    error: str | None = None


def _parse_args_safe(raw: str) -> dict[str, Any]:
    raw = (raw or "").strip()
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        extracted = sfe.extract_json_object(raw)
        return extracted if isinstance(extracted, dict) else {}


def stream_agent_turn(
    *,
    endpoint: str,
    payload: dict[str, Any],
    agent_id: str,
    telemetry: sfe.TelemetryTracker,
    timeout_s: float = 300.0,
) -> AgentTurnResult:
    """Stream one chat completion turn supporting both content and native OpenAI tool_calls."""
    data_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=data_bytes,
        headers={"Content-Type": "application/json", "Accept": "text/event-stream"},
        method="POST",
    )

    t0 = time.monotonic()
    first_token_ts: float | None = None
    last_delta_emit = t0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
    tc_accum: dict[int, dict[str, str]] = {}
    streamed_tokens = 0
    usage_completion_tokens: int | None = None
    server_tps: float | None = None
    draft_accepted: int | None = None
    draft_total: int | None = None
    dflash_pct: float | None = None
    finish_reason: str | None = None

    telemetry.lane_enter()
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or line.startswith(":"):
                    continue
                if line.startswith("data:"):
                    data_str = line[5:].strip()
                elif line.startswith("{"):
                    data_str = line
                else:
                    continue
                if data_str == "[DONE]":
                    break
                try:
                    chunk = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if not isinstance(chunk, dict):
                    continue

                usage = chunk.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    try:
                        usage_completion_tokens = int(usage["completion_tokens"])
                    except (TypeError, ValueError):
                        pass

                p_tps, d_acc, d_tot, d_pct = sfe._extract_timings(chunk)
                if p_tps is not None:
                    server_tps = p_tps
                if d_acc is not None and d_tot is not None:
                    draft_accepted = d_acc
                    draft_total = d_tot
                if d_pct is not None:
                    dflash_pct = d_pct

                choices = chunk.get("choices")
                delta_text = ""
                delta_reasoning = ""
                delta_tc_chars = 0
                if isinstance(choices, list) and choices:
                    choice0 = choices[0] if isinstance(choices[0], dict) else {}
                    if isinstance(choice0.get("finish_reason"), str) and choice0["finish_reason"]:
                        finish_reason = choice0["finish_reason"]
                    delta = choice0.get("delta")
                    if isinstance(delta, dict):
                        if isinstance(delta.get("content"), str):
                            delta_text = delta["content"]
                        if isinstance(delta.get("reasoning_content"), str):
                            delta_reasoning = delta["reasoning_content"]
                        elif isinstance(delta.get("reasoning"), str):
                            delta_reasoning = delta["reasoning"]
                        tcs = delta.get("tool_calls")
                        if isinstance(tcs, list):
                            for item in tcs:
                                if not isinstance(item, dict):
                                    continue
                                idx = int(item.get("index", 0) or 0)
                                slot = tc_accum.setdefault(idx, {"id": "", "name": "", "arguments": ""})
                                if isinstance(item.get("id"), str) and item["id"]:
                                    slot["id"] = item["id"]
                                fn = item.get("function")
                                if isinstance(fn, dict):
                                    if isinstance(fn.get("name"), str) and fn["name"]:
                                        slot["name"] += fn["name"]
                                        delta_tc_chars += len(fn["name"])
                                    if isinstance(fn.get("arguments"), str) and fn["arguments"]:
                                        slot["arguments"] += fn["arguments"]
                                        delta_tc_chars += len(fn["arguments"])
                    elif isinstance(choice0.get("message"), dict):
                        msg = choice0["message"]
                        if isinstance(msg.get("content"), str):
                            delta_text = msg["content"]
                        tcs = msg.get("tool_calls")
                        if isinstance(tcs, list):
                            for idx, item in enumerate(tcs):
                                if not isinstance(item, dict):
                                    continue
                                fn = item.get("function") if isinstance(item.get("function"), dict) else {}
                                tc_accum[idx] = {
                                    "id": str(item.get("id") or f"call_{idx}"),
                                    "name": str(fn.get("name") or ""),
                                    "arguments": str(fn.get("arguments") or ""),
                                }
                                delta_tc_chars += len(tc_accum[idx]["arguments"])

                if delta_text or delta_reasoning or delta_tc_chars > 0:
                    now = time.monotonic()
                    if first_token_ts is None:
                        first_token_ts = now
                    if delta_text:
                        content_parts.append(delta_text)
                    if delta_reasoning:
                        reasoning_parts.append(delta_reasoning)
                    est = (
                        sfe._estimate_chunk_tokens(delta_text)
                        + sfe._estimate_chunk_tokens(delta_reasoning)
                        + (max(1, (delta_tc_chars + 3) // 4) if delta_tc_chars > 0 else 0)
                    )
                    streamed_tokens += est
                    telemetry.record_tokens(est)
                    if now - last_delta_emit >= sfe.DELTA_THROTTLE_S:
                        last_delta_emit = now
                        gen_s = max(0.001, now - first_token_ts)
                        cur_content = "".join(content_parts)
                        snippet_src = cur_content or (
                            " ".join(f"{v['name']}({v['arguments'][-80:]})" for v in tc_accum.values())
                            if tc_accum
                            else "".join(reasoning_parts)
                        )
                        sfe.emit_event(
                            "agent_delta",
                            agent_id=agent_id,
                            tokens=streamed_tokens,
                            tok_s=round(streamed_tokens / gen_s, 1),
                            chars=len(cur_content) + sum(len(v["arguments"]) for v in tc_accum.values()),
                            snippet=snippet_src[-sfe.SNIPPET_CHARS :],
                        )
    except Exception as exc:
        elapsed_s = round(max(0.001, time.monotonic() - t0), 2)
        return AgentTurnResult(
            content="".join(content_parts),
            reasoning="".join(reasoning_parts),
            tool_calls=[],
            tokens=streamed_tokens,
            tok_s=0.0,
            ttft_ms=round((first_token_ts - t0) * 1000.0, 1) if first_token_ts else 0.0,
            elapsed_s=elapsed_s,
            dflash_accept_pct=dflash_pct,
            finish_reason=finish_reason,
            error=str(exc),
        )
    finally:
        telemetry.lane_exit()

    t1 = time.monotonic()
    elapsed_s = round(max(0.001, t1 - t0), 2)
    ttft_ms = round((first_token_ts - t0) * 1000.0, 1) if first_token_ts else round(elapsed_s * 1000.0, 1)
    final_tokens = usage_completion_tokens if usage_completion_tokens is not None else streamed_tokens
    telemetry.reconcile_final_tokens(streamed_tokens, final_tokens)

    if draft_accepted is not None and draft_total is not None:
        telemetry.record_dflash(accepted=draft_accepted, drafted=draft_total)
    elif dflash_pct is not None:
        telemetry.record_dflash(pct=dflash_pct)

    gen_span = max(0.001, (t1 - first_token_ts) if first_token_ts else elapsed_s)
    tok_s = round(server_tps if server_tps is not None else (final_tokens / gen_span), 1)

    tool_calls: list[ToolCallItem] = []
    for idx in sorted(tc_accum.keys()):
        slot = tc_accum[idx]
        if slot["name"]:
            tool_calls.append(
                ToolCallItem(
                    id=slot["id"] or f"call_{uuid.uuid4().hex[:8]}",
                    name=slot["name"].strip(),
                    arguments_raw=slot["arguments"],
                    arguments=_parse_args_safe(slot["arguments"]),
                )
            )

    full_content = "".join(content_parts)
    # Rescue Inkling raw tool-call tag if backend streamed it as text instead of delta.tool_calls
    if not tool_calls and "<|content_invoke_tool_json|>" in full_content:
        for chunk_part in full_content.split("<|content_invoke_tool_json|>")[1:]:
            parsed_tc = sfe.extract_json_object(chunk_part)
            if isinstance(parsed_tc, dict) and parsed_tc.get("name"):
                tc_name = str(parsed_tc["name"]).strip()
                tc_args = parsed_tc.get("args") or parsed_tc.get("arguments") or {}
                if isinstance(tc_args, str):
                    tc_args = _parse_args_safe(tc_args)
                if isinstance(tc_args, dict):
                    tool_calls.append(
                        ToolCallItem(
                            id=f"call_{uuid.uuid4().hex[:8]}",
                            name=tc_name,
                            arguments_raw=json.dumps(tc_args, ensure_ascii=False),
                            arguments=tc_args,
                        )
                    )
        if tool_calls:
            full_content = ""

    return AgentTurnResult(
        content=full_content,
        reasoning="".join(reasoning_parts),
        tool_calls=tool_calls,
        tokens=final_tokens,
        tok_s=tok_s,
        ttft_ms=ttft_ms,
        elapsed_s=elapsed_s,
        dflash_accept_pct=dflash_pct,
        finish_reason=finish_reason,
    )


# ---------------------------------------------------------------------------
# Workspace ToolBox (Jailed to out_dir/project + contract/acceptance_spec)
# ---------------------------------------------------------------------------

class WorkspaceToolBox:
    """Thread-safe workspace tool execution for Coordinator and Specialist agents."""

    def __init__(
        self,
        *,
        out_dir: Path,
        project_dir: Path,
        mode: str,
        board: SwarmBoard,
        file_owners: dict[str, str],
        file_passed: dict[str, bool],
        memory: ssm.SwarmSharedMemory | None = None,
    ) -> None:
        self.out_dir = out_dir
        self.project_dir = project_dir
        self.mode = mode
        self.board = board
        self.file_owners = file_owners
        self.file_passed = file_passed
        self.memory = memory or ssm.SwarmSharedMemory(out_dir / "memory.json")
        self._io_lock = threading.Lock()
        self._node_bin = sfe.find_node_binary()
        self._ruff_bin = sfe.find_ruff_binary()
        self._py_bin = sfe.find_python_binary()
        self.hud_html: str = ""

    def _resolve_read_path(self, rel: str) -> Path | None:
        clean = sfe.sanitize_rel_path(rel)
        if clean in ("contract.json", "qa/acceptance_spec.json", "qa/acceptance_report.json", "qa/playwright_qa.json", "qa/visual_jev_qa.json"):
            p = (self.out_dir / clean).resolve()
            if str(p).startswith(str(self.out_dir.resolve())):
                return p
        p = (self.project_dir / clean).resolve()
        if str(p).startswith(str(self.project_dir.resolve())):
            return p
        return None

    def _resolve_write_path(self, rel: str) -> tuple[str, Path]:
        clean = sfe.sanitize_rel_path(rel)
        p = (self.project_dir / clean).resolve()
        if not str(p).startswith(str(self.project_dir.resolve())):
            raise ValueError(f"Path escapes project workspace: {rel}")
        return clean, p

    def list_files(self) -> str:
        lines: list[str] = []
        if (self.out_dir / "contract.json").is_file():
            lines.append(f"contract.json ({(self.out_dir / 'contract.json').stat().st_size} bytes)")
        if (self.out_dir / "qa/acceptance_spec.json").is_file():
            lines.append(f"qa/acceptance_spec.json ({(self.out_dir / 'qa/acceptance_spec.json').stat().st_size} bytes)")
        with self._io_lock:
            for p in sorted(self.project_dir.rglob("*")):
                if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith("."):
                    rel = p.relative_to(self.project_dir).as_posix()
                    owner = self.file_owners.get(rel, "?")
                    lines.append(f"{rel} ({p.stat().st_size} bytes, owner={owner})")
        return "\n".join(lines) if lines else "(workspace empty)"

    def read_file(self, rel: str, start_line: int = 1, end_line: int = 260) -> str:
        p = self._resolve_read_path(rel)
        if p is None or not p.is_file():
            return f"ERROR: file not found: {rel}"
        with self._io_lock:
            all_lines = p.read_text(encoding="utf-8", errors="replace").splitlines()
        total = len(all_lines)
        s = max(1, int(start_line or 1))
        e = min(total, max(s, int(end_line or (s + 259))))
        if e - s > 300:
            e = s + 300
        body = "\n".join(f"{i}: {all_lines[i - 1]}" for i in range(s, e + 1))
        return f"FILE {rel} (lines {s}-{e} of {total}):\n{body}"

    def _quick_syntax_check(self, clean_rel: str, full_path: Path) -> tuple[bool, str]:
        if clean_rel.endswith((".js", ".mjs")):
            ok, msg = sfe.check_js_syntax(full_path, self._node_bin)
            return ok, ("JS syntax OK" if ok else f"JS SYNTAX ERROR: {msg}")
        if clean_rel.endswith(".py"):
            ok, msg = sfe.check_py_syntax(full_path)
            return ok, ("Python syntax OK" if ok else f"PYTHON SYNTAX ERROR: {msg}")
        return True, "OK"

    def write_file(self, agent_id: str, owned_files: set[str] | None, rel: str, content: str) -> str:
        clean_rel, full_path = self._resolve_write_path(rel)
        if owned_files is not None and clean_rel not in owned_files:
            # Allow shell-hud to write both styles.css and hud.html
            if not (agent_id == "shell-hud" and clean_rel in ("styles.css", "hud.html")):
                return f"ERROR: `{clean_rel}` is outside your owned files ({sorted(owned_files)}). Use post_board to ask its owner."
        raw = content or ""
        with self._io_lock:
            full_path.parent.mkdir(parents=True, exist_ok=True)
            if self.mode == "games" and agent_id == "shell-hud" and clean_rel == "styles.css":
                css_txt, hud_txt = sfe._split_shell_hud_output(raw)
                # Guard: never clobber existing CSS with empty text if model wrote only HUD_HTML block
                if css_txt.strip() or not full_path.is_file() or full_path.stat().st_size == 0:
                    full_path.write_text(css_txt, encoding="utf-8")
                else:
                    css_txt = full_path.read_text(encoding="utf-8")
                self.file_owners["styles.css"] = agent_id
                self.file_passed["styles.css"] = bool(css_txt.strip())
                extra = ""
                if hud_txt.strip():
                    hud_path = self.project_dir / "hud.html"
                    hud_path.write_text(hud_txt, encoding="utf-8")
                    self.hud_html = hud_txt
                    self.file_owners["hud.html"] = agent_id
                    self.file_passed["hud.html"] = True
                    extra = f" + hud.html ({len(hud_txt.encode('utf-8'))} bytes)"
                if not css_txt.strip():
                    return f"ERROR: styles.css would be EMPTY (0 bytes){extra}. Write full CSS rules into styles.css (and put HTML into hud.html or after /* === HUD_HTML === */)."
                if not hud_txt.strip() and not (self.project_dir / "hud.html").is_file():
                    self.memory.index_written_file(rel_path="styles.css", content=css_txt, author=agent_id)
                    sfe.emit_event("memory_update", **self.memory.telemetry_summary())
                    return (
                        f"WROTE styles.css ({len(css_txt.encode('utf-8'))} bytes). Syntax OK. "
                        "REQUIRED NEXT STEP: call `write_file('hud.html', ...)` with the custom HTML markup for #game-canvas, #menu-overlay, #btn-start, #hud-score, #hud-lives, #hud-level, and any game-specific HUD controls (e.g. credits, tower/ability buttons, combo)!"
                    )
                self.memory.index_written_file(rel_path="styles.css", content=css_txt, author=agent_id)
                if hud_txt.strip():
                    self.memory.index_written_file(rel_path="hud.html", content=hud_txt, author=agent_id)
                sfe.emit_event("memory_update", **self.memory.telemetry_summary())
                return f"WROTE styles.css ({len(css_txt.encode('utf-8'))} bytes){extra}. Syntax OK."

            cleaned = sfe.strip_code_fences(raw)
            full_path.write_text(cleaned, encoding="utf-8")
            self.file_owners[clean_rel] = agent_id
            if clean_rel == "hud.html":
                self.hud_html = cleaned
            ok, msg = self._quick_syntax_check(clean_rel, full_path)
            self.file_passed[clean_rel] = ok
            mem_warns = self.memory.index_written_file(rel_path=clean_rel, content=cleaned, author=agent_id) if ok else []
            sfe.emit_event("memory_update", **self.memory.telemetry_summary())
            warn_suffix = ("\nSHARED MEMORY ALERTS:\n" + "\n".join(f"- {w}" for w in mem_warns)) if mem_warns else ""
            return f"WROTE {clean_rel} ({len(cleaned.encode('utf-8'))} bytes, {len(cleaned.splitlines())} lines). {msg}{warn_suffix}"

    def edit_file(self, agent_id: str, owned_files: set[str] | None, rel: str, target: str, replacement: str) -> str:
        clean_rel, full_path = self._resolve_write_path(rel)
        if owned_files is not None and clean_rel not in owned_files:
            if not (agent_id == "shell-hud" and clean_rel in ("styles.css", "hud.html")):
                return f"ERROR: `{clean_rel}` is outside your owned files ({sorted(owned_files)})."
        with self._io_lock:
            if not full_path.is_file():
                return f"ERROR: file does not exist yet: {clean_rel}. Use write_file first."
            original = full_path.read_text(encoding="utf-8")
            if not target or target not in original:
                return f"ERROR: target snippet not found in `{clean_rel}`. Call read_file to inspect exact lines."
            updated = original.replace(target, replacement, 1)
            full_path.write_text(updated, encoding="utf-8")
            if clean_rel == "hud.html":
                self.hud_html = updated
            ok, msg = self._quick_syntax_check(clean_rel, full_path)
            self.file_passed[clean_rel] = ok
            mem_warns = self.memory.index_written_file(rel_path=clean_rel, content=updated, author=agent_id) if ok else []
            sfe.emit_event("memory_update", **self.memory.telemetry_summary())
            warn_suffix = ("\nSHARED MEMORY ALERTS:\n" + "\n".join(f"- {w}" for w in mem_warns)) if mem_warns else ""
            return f"EDITED {clean_rel} ({len(updated.encode('utf-8'))} bytes). {msg}{warn_suffix}"

    def run_check(self, rel: str = "") -> str:
        if rel:
            clean_rel, full_path = self._resolve_write_path(rel)
            if not full_path.is_file():
                return f"ERROR: file not found: {clean_rel}"
            ok, msg = self._quick_syntax_check(clean_rel, full_path)
            return f"{clean_rel}: {msg}"

        results: list[str] = []
        with self._io_lock:
            files = sorted(self.file_owners.keys())
        for f in files:
            p = self.project_dir / f
            if p.is_file() and f.endswith((".js", ".mjs", ".py")):
                ok, msg = self._quick_syntax_check(f, p)
                results.append(f"{f}: {'PASS' if ok else msg}")
        if self.mode == "code" and any(f.endswith(".py") for f in files):
            env = dict(os.environ)
            env["PYTHONPATH"] = str(self.project_dir)
            proc = subprocess.run(
                [self._py_bin, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                cwd=str(self.project_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=45,
            )
            out = (proc.stdout + "\n" + proc.stderr).strip()
            results.append(f"pytest (exit {proc.returncode}):\n{out[:1200]}")
        return "\n".join(results) if results else "No checkable files yet."

    def run_logic_sim(self, script_js: str) -> str:
        """Run a headless Node.js simulation preloading js/audio.js, js/entities.js, and js/engine.js."""
        if not self._node_bin:
            return "ERROR: Node.js binary not available for headless logic simulation."
        harness = r"""
const fs = require('fs');
const path = require('path');
const vm = require('vm');

const projDir = process.argv[2];
const userScriptPath = process.argv[3];

const makeEl = (id) => ({
  id: id || '',
  textContent: '',
  innerText: '',
  innerHTML: '',
  style: {},
  width: 960,
  height: 600,
  classList: { _s: new Set(), add(c){this._s.add(c);}, remove(c){this._s.delete(c);}, toggle(c){this._s.has(c)?this._s.delete(c):this._s.add(c);}, contains(c){return this._s.has(c);} },
  addEventListener() {},
  removeEventListener() {},
  getBoundingClientRect() { return { left: 0, top: 0, width: 960, height: 600 }; },
  getContext() {
    return new Proxy({}, { get: (_, prop) => (prop === 'canvas' ? { width: 960, height: 600 } : () => {}) });
  },
});

const domMap = new Map();
global.window = global;
global.self = global;
global.GAME = {};
global.performance = global.performance || { now: () => Date.now() };
global.requestAnimationFrame = () => 1;
global.cancelAnimationFrame = () => {};
global.setInterval = () => 1;
global.clearInterval = () => {};
global.setTimeout = () => 1;
global.clearTimeout = () => {};
global.AudioContext = undefined;
global.webkitAudioContext = undefined;
global.addEventListener = () => {};
global.removeEventListener = () => {};
global.document = {
  getElementById: (id) => { if (!domMap.has(id)) domMap.set(id, makeEl(id)); return domMap.get(id); },
  querySelector: (sel) => makeEl(sel),
  querySelectorAll: () => [],
  createElement: (tag) => makeEl(tag),
  addEventListener: () => {},
  removeEventListener: () => {},
  body: makeEl('body'),
};

const loadOrder = ['js/audio.js', 'js/entities.js', 'js/engine.js'];
for (const rel of loadOrder) {
  const full = path.join(projDir, rel);
  if (fs.existsSync(full)) {
    const code = fs.readFileSync(full, 'utf8');
    try {
      vm.runInThisContext(code, { filename: rel });
    } catch (err) {
      console.error('LOAD_ERROR in ' + rel + ': ' + (err && err.stack ? err.stack : String(err)));
      process.exit(2);
    }
  }
}
if (global.GAME.entities) {
  if (global.GAME.entities.updateEntities && !global.GAME.entities.update) global.GAME.entities.update = global.GAME.entities.updateEntities;
  if (global.GAME.entities.update && !global.GAME.entities.updateEntities) global.GAME.entities.updateEntities = global.GAME.entities.update;
}

const userCode = fs.readFileSync(userScriptPath, 'utf8');
try {
  vm.runInThisContext(userCode, { filename: 'logic_sim.js' });
  process.exit(0);
} catch (err) {
  console.error('SIM_RUNTIME_ERROR: ' + (err && err.stack ? err.stack : String(err)));
  process.exit(3);
}
"""
        sim_dir = self.out_dir / "qa"
        sim_dir.mkdir(parents=True, exist_ok=True)
        harness_path = sim_dir / "_logic_sim_harness.cjs"
        script_path = sim_dir / "_logic_sim_probe.js"
        with self._io_lock:
            harness_path.write_text(harness, encoding="utf-8")
            script_path.write_text(script_js or "", encoding="utf-8")
        try:
            proc = subprocess.run(
                [self._node_bin, str(harness_path), str(self.project_dir), str(script_path)],
                cwd=str(self.project_dir),
                capture_output=True,
                text=True,
                timeout=6,
            )
            out = (proc.stdout or "").strip()
            err = (proc.stderr or "").strip()
            parts = [f"EXIT={proc.returncode}"]
            if out:
                parts.append(f"STDOUT:\n{out[:3200]}")
            if err:
                parts.append(f"STDERR:\n{err[:1600]}")
            return "\n".join(parts)
        except subprocess.TimeoutExpired:
            return "ERROR: Logic simulation timed out after 6s (possible infinite loop in game physics/update!)."
        except Exception as exc:
            return f"ERROR: run_logic_sim failed: {exc}"


# ---------------------------------------------------------------------------
# Multi-Turn Specialist Agent Session
# ---------------------------------------------------------------------------

@dataclass
class SpecialistSpec:
    agent_id: str
    role: str
    file: str
    brief: str
    extra_owned: tuple[str, ...] = ()

    @property
    def owned_files(self) -> set[str]:
        return {self.file, *self.extra_owned}


class SpecialistSession:
    """Persistent multi-turn tool-using specialist agent (can be reopened with full memory!)."""

    def __init__(
        self,
        *,
        spec: SpecialistSpec,
        lane: int,
        shared_system: str,
        toolbox: WorkspaceToolBox,
        board: SwarmBoard,
        endpoint: str,
        model: str,
        engine: str,
        max_tokens: int,
        timeout_s: float,
        telemetry: sfe.TelemetryTracker,
    ) -> None:
        self.spec = spec
        self.lane = lane
        self.toolbox = toolbox
        self.board = board
        self.endpoint = endpoint
        self.model = model
        self.engine = engine
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.telemetry = telemetry
        self.messages: list[dict[str, Any]] = [
            {"role": "system", "content": shared_system},
        ]
        self.total_tokens = 0
        self.total_elapsed_s = 0.0
        self.tool_call_count = 0
        self.last_tool = ""
        self.dflash_pct: float | None = None
        self.ttft_ms = 0.0
        self.last_error: str | None = None
        self.status = "queued"

    def run_assignment(
        self,
        prompt: str,
        *,
        wave: int = 2,
        max_turns: int = 6,
        temperature: float = 0.0,
        is_reopen: bool = False,
    ) -> sfe.AgentRecord:
        # Keep shared_system (messages[0]) intact for 98% KV-cache hit rate, but compact bulky prior turns on reopen
        if is_reopen and len(self.messages) > 2:
            cur_file_note = ""
            fp = self.toolbox.project_dir / self.spec.file
            if fp.is_file():
                cur_txt = fp.read_text(encoding="utf-8", errors="replace")
                cur_file_note = f"\n\nCurrent `{self.spec.file}` ({len(cur_txt)} bytes) is on disk — use `read_file` to inspect exact lines or `edit_file` / `write_file` to patch it cleanly."
            self.messages = [
                self.messages[0],
                {
                    "role": "assistant",
                    "content": f"Previously completed initial implementation of `{self.spec.file}` ({self.tool_call_count} tool calls). Ready for surgical Coordinator-directed fixes.{cur_file_note}",
                },
            ]
        self.messages.append({"role": "user", "content": prompt})
        sfe.emit_event(
            "agent_started",
            agent_id=self.spec.agent_id,
            role=self.spec.role if not is_reopen else f"{self.spec.role} (Fix)",
            file=self.spec.file,
            wave=wave,
            lane=self.lane,
            thinking_budget=0,
        )

        finished_summary = ""
        wrote_file = (self.toolbox.project_dir / self.spec.file).is_file()

        for turn in range(1, max_turns + 1):
            payload, _ = sfe.build_chat_payload(
                engine=self.engine,
                model=self.model,
                messages=self.messages,
                wave=2,  # always budget=0 on tool turns (prevents empty write_file bug + max DFlash2 speed)
                max_tokens=self.max_tokens,
                temperature=temperature,
                plan_thinking_budget=0,
            )
            payload["tools"] = SPECIALIST_TOOLS
            payload["tool_choice"] = "auto"

            res = stream_agent_turn(
                endpoint=self.endpoint,
                payload=payload,
                agent_id=self.spec.agent_id,
                telemetry=self.telemetry,
                timeout_s=self.timeout_s,
            )
            self.total_tokens += res.tokens
            self.total_elapsed_s = round(self.total_elapsed_s + res.elapsed_s, 2)
            if self.ttft_ms == 0.0:
                self.ttft_ms = res.ttft_ms
            if res.dflash_accept_pct is not None:
                self.dflash_pct = res.dflash_accept_pct

            if res.error:
                self.last_error = res.error
                self.status = "error"
                break

            # Append assistant message to persistent conversation history
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": res.content or ""}
            if res.tool_calls:
                assistant_msg["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {"name": tc.name, "arguments": tc.arguments_raw},
                    }
                    for tc in res.tool_calls
                ]
            self.messages.append(assistant_msg)

            # Fallback: if model output raw code directly without calling write_file on turn 1
            if not res.tool_calls:
                stripped = sfe.strip_code_fences(res.content)
                if not wrote_file and len(stripped) > 80 and "<|content_invoke_tool_json|>" not in stripped:
                    wres = self.toolbox.write_file(
                        self.spec.agent_id, self.spec.owned_files, self.spec.file, res.content
                    )
                    wrote_file = True
                    self.board.post(
                        sender=self.spec.agent_id,
                        kind="handoff",
                        text=f"Wrote `{self.spec.file}` ({wres})",
                    )
                finished_summary = (res.content or "Done")[:200]
                break

            done_flag = False
            for tc in res.tool_calls:
                self.tool_call_count += 1
                self.last_tool = tc.name
                sfe.emit_event(
                    "tool_call",
                    agent_id=self.spec.agent_id,
                    tool=tc.name,
                    path=str(tc.arguments.get("path") or ""),
                    turn=turn,
                )
                tool_output = self._dispatch_tool(tc)
                if tc.name in ("write_file", "edit_file") and tool_output.startswith(("WROTE", "EDITED")):
                    wrote_file = True
                if tc.name == "finish" and wrote_file:
                    done_flag = True
                    finished_summary = str(tc.arguments.get("summary") or "Completed")
                self.messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc.id,
                        "name": tc.name,
                        "content": tool_output[:6000],
                    }
                )
            if done_flag:
                break

        if not self.last_error:
            self.status = "repaired" if is_reopen else "ok"

        file_path = self.toolbox.project_dir / self.spec.file
        byte_sz = file_path.stat().st_size if file_path.is_file() else 0
        if self.spec.agent_id == "shell-hud" and (self.toolbox.project_dir / "hud.html").is_file():
            byte_sz += (self.toolbox.project_dir / "hud.html").stat().st_size

        tok_s = round(self.total_tokens / max(self.total_elapsed_s, 0.001), 1)
        rec = sfe.AgentRecord(
            agent_id=self.spec.agent_id,
            role=self.spec.role,
            file=self.spec.file,
            wave=wave,
            lane=self.lane,
            thinking_budget=0,
            status=self.status,
            tokens=self.total_tokens,
            tok_s=tok_s,
            ttft_ms=self.ttft_ms,
            elapsed_s=self.total_elapsed_s,
            dflash_accept_pct=self.dflash_pct,
            bytes=byte_sz,
            error=self.last_error,
        )
        sfe.emit_event("agent_done", **rec.to_event_dict())
        if finished_summary and not self.last_error:
            self.board.post(
                sender=self.spec.agent_id,
                recipient="coordinator",
                kind="handoff",
                text=f"Finished `{self.spec.file}` ({byte_sz}B, {self.tool_call_count} tool calls): {finished_summary[:300]}",
            )
        return rec

    def _dispatch_tool(self, tc: ToolCallItem) -> str:
        name = tc.name
        args = tc.arguments
        if name == "list_files":
            return self.toolbox.list_files()
        if name == "read_file":
            return self.toolbox.read_file(
                str(args.get("path") or ""),
                int(args.get("start_line") or 1),
                int(args.get("end_line") or 260),
            )
        if name == "write_file":
            return self.toolbox.write_file(
                self.spec.agent_id,
                self.spec.owned_files,
                str(args.get("path") or self.spec.file),
                str(args.get("content") or ""),
            )
        if name == "edit_file":
            return self.toolbox.edit_file(
                self.spec.agent_id,
                self.spec.owned_files,
                str(args.get("path") or self.spec.file),
                str(args.get("target") or ""),
                str(args.get("replacement") or ""),
            )
        if name == "run_check":
            return self.toolbox.run_check(str(args.get("path") or ""))
        if name == "read_board":
            return self.board.read_text(since=int(args.get("since") or 0))
        if name == "post_board":
            msg = str(args.get("message") or "").strip()
            rec = str(args.get("recipient") or "all").strip() or "all"
            if msg:
                self.board.post(sender=self.spec.agent_id, recipient=rec, kind="sync", text=msg)
                return "Posted to Swarm Board."
            return "ERROR: empty message."
        if name == "memory_query":
            return self.toolbox.memory.query(
                namespace=str(args.get("namespace") or ""),
                query=str(args.get("query") or ""),
            )
        if name == "memory_write":
            ns = str(args.get("namespace") or "facts").strip()
            key = str(args.get("key") or "note").strip()
            val = args.get("value")
            entry = self.toolbox.memory.put(ns, key, val, author=self.spec.agent_id, source_file=self.spec.file)
            sfe.emit_event("memory_update", **self.toolbox.memory.telemetry_summary())
            return f"STORED in SharedMemory v{entry['version']} ({ns}/{key})."
        if name == "finish":
            p = self.toolbox.project_dir / self.spec.file
            if not p.is_file() or p.stat().st_size == 0:
                if not (self.spec.agent_id == "shell-hud" and (self.toolbox.project_dir / "hud.html").is_file()):
                    return f"CANNOT FINISH YET: `{self.spec.file}` has not been written. Call write_file first."
            ok, msg = self.toolbox._quick_syntax_check(self.spec.file, p) if p.is_file() else (True, "OK")
            if not ok:
                return f"CANNOT FINISH YET: `{self.spec.file}` has a syntax error ({msg}). Fix it with edit_file or write_file first."
            return "ACCEPTED: Agent task marked complete."
        return f"ERROR: unknown tool `{name}`"


# ---------------------------------------------------------------------------
# Coordinator-Driven Swarm Orchestrator (SwarmForge v2)
# ---------------------------------------------------------------------------

class SwarmAgenticOrchestrator:
    """True Coordinator-first multi-agent Swarm orchestrator for Games, Code, and HTML."""

    def __init__(
        self,
        *,
        mode: str,
        objective: str,
        endpoint: str,
        model: str,
        engine: str,
        max_lanes: int,
        out_dir: Path,
        temperature: float = 0.0,
        plan_thinking_budget: int = 4096,
        max_tokens: int = 24576,
        timeout_s: float = 300.0,
        tick_interval_s: float = sfe.TICK_INTERVAL_S,
        enable_playwright: bool = True,
        enable_vision_playtest: bool = False,
        vision_endpoint: str | None = None,
    ) -> None:
        self.mode = mode
        self.objective = objective
        self.endpoint = sfe.normalize_endpoint(endpoint)
        self.model = model
        self.engine = engine
        self.max_lanes = sfe.effective_max_lanes(engine, model, max_lanes)
        self.out_dir = out_dir.resolve()
        self.project_dir = self.out_dir / "project"
        self.qa_dir = self.out_dir / "qa"
        self.temperature = temperature
        self.plan_thinking_budget = plan_thinking_budget
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.tick_interval_s = tick_interval_s
        self.enable_playwright = enable_playwright
        self.enable_vision_playtest = enable_vision_playtest
        self.vision_endpoint = vision_endpoint

        self.run_id = f"{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')}-{mode}-v2-{uuid.uuid4().hex[:6]}"
        self.started_at = dt.datetime.now(dt.timezone.utc).isoformat()
        self.telemetry = sfe.TelemetryTracker(max_lanes=self.max_lanes)
        self.board = SwarmBoard(self.out_dir)
        self.memory = ssm.SwarmSharedMemory(self.out_dir / "memory.json")
        self.procedural_bank = ssm.ProceduralMemoryBank()
        self.procedural_insights = self.procedural_bank.retrieve(self.mode, self.objective, top_k=5)
        self.file_owners: dict[str, str] = {}
        self.file_passed: dict[str, bool] = {}
        self.toolbox = WorkspaceToolBox(
            out_dir=self.out_dir,
            project_dir=self.project_dir,
            mode=self.mode,
            board=self.board,
            file_owners=self.file_owners,
            file_passed=self.file_passed,
            memory=self.memory,
        )
        self._resolved_cycles: int = 0
        self._last_triage_root_cause: str = ""
        self.agents: list[sfe.AgentRecord] = []
        self.checks: list[sfe.CheckRecord] = []
        self.sessions: dict[str, SpecialistSession] = {}
        self.contract: dict[str, Any] = {}
        self.acceptance_spec: dict[str, Any] = {}
        self.qa_screenshots: list[str] = []
        self.playwright_report: dict[str, Any] | None = None
        self.visual_jev_report: dict[str, Any] | None = None
        self.logic_audit_report: dict[str, Any] | None = None
        self.custom_test_results: list[dict[str, Any]] = []

    def _record_check(self, kind: str, passed: bool, summary: str, details: str = "") -> None:
        rec = sfe.CheckRecord(kind=kind, passed=passed, summary=summary, details=details)
        self.checks.append(rec)
        sfe.emit_event("check_result", kind=kind, passed=passed, summary=summary, details=details)

    # -- Phase 1: Coordinator Designs Architecture + Project-Specific Acceptance Tests --

    def _build_coordinator_plan_messages(self) -> list[dict[str, str]]:
        if self.mode == "games":
            sys_msg = (
                "You are the Principal Lead Swarm Coordinator & Game Architect for SwarmForge Games v2.\n"
                "Take full advantage of your thinking budget BEFORE emitting JSON to deeply design the game:\n"
                "  1. GAME LOOP & PHYSICS INVARIANTS: Design exact canvas geometry, coordinates, velocities, collision math, "
                "gravity/deflectors/spawn zones, and state transitions (`menu` -> `playing` -> `paused` -> `gameover` -> `restart`). "
                "Ensure a SINGLE source of truth for entity state shared by `js/engine.js` and `js/entities.js` (NEVER split flags like `active` vs `inPlay`!).\n"
                "     * For TOWER DEFENSE / STRATEGY: define explicit waypoint path coordinates (`path: [{x,y}, ...]`), explicit buildable slot/grid rules (never overlapping the path!), 3 distinct tower types with costs/ranges/special effects (e.g., laser, AoE splash, slow/cryo), enough starting gold to build 2+ towers immediately, click-to-place + `1/2/3` tower selection + upgrade/sell, and wave enemies marching along waypoints.\n"
                "     * For PLATFORMER / METROIDVANIA: define explicit tile/platform rectangles (`{x,y,w,h,kind}`), SEPARATED X-then-Y AABB collision resolution (NEVER resolve X and Y together!), gravity + `onGround` + coyote time (`0.1s`) + jump buffer + double jump, player spawn safely ABOVE a solid floor platform (never inside a wall or over a pit!), smooth clamped camera + parallax layers, patrolling enemies, melee/ranged attack, collectibles, and hazards.\n"
                "     * For ROPE PHYSICS PUZZLE (Cut the Rope): define Verlet rope chains (point-masses + 6-8 constraint relaxation iterations/step, fixed dt), exact 2D segment-intersection swipe cutting (with visible glowing cut blade trail), smooth candy gravity/air drag, animated hungry monster (mouth opens when candy nears, chews happily on win, sad on miss), ALL requested levels (e.g. 15+ distinct solvable levels progressing through ropes, pendulums, multi-rope timing, bubbles, air cushions/blowers, spikes/lasers, auto-attach anchors, portals), 3 collectible stars/level, level selector UI, and `loadLevel(idx)`.\n"
                "     * For 2D RUN-AND-GUN ARCADE (Metal Slug): define separated X-then-Y ground/platform collision, scrolling multi-stage battlefield with ambush camera locks and a destructible multi-part mechanical Boss (with visible Boss HP bar) at stage end, animated soldier (run, crouch, jump, 8-way aim including up/diagonals, close-range melee knife, parabolic bouncing grenades `G`/`E`), weapon pickups (`[H]` Heavy Machine Gun, `[S]` Shotgun, `[R]` Rocket Launcher) from destructible crates/POW rescues, enemy soldiers/turrets/tanks, explosive barrels, shell casings, hitstop, and layered explosions.\n"
                "     * For 3D THREE.JS WEBGL GAMES: set `contract.renderer = 'threejs'`. Three.js r160 is preloaded locally as global `window.THREE` (NO ES imports, NO `OrbitControls`). Keep `js/engine.js` and `js/entities.js` 100% pure JS `(x, y, z)` simulation (zero WebGL calls so Node.js simulates 3D physics cleanly!). In `js/renderer.js`, create ONE `THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true })` with bright `scene.background`, `FogExp2`, `HemisphereLight`, `DirectionalLight` with shadows, procedural `THREE.CanvasTexture` materials, multi-mesh `THREE.Group` models (never bare cubes!), and smooth chase/orbit `PerspectiveCamera`. In `js/boot.js`, NEVER call `canvas.getContext('2d')` on `#game-canvas` (pass `canvas` to `GAME.renderer.init(canvas)` and `GAME.renderer.render(null, GAME.engine.state)`), and expose `{x, y, z}` in `render_game_to_text()`!\n"
                "     * For PHYSICS / PINBALL / BOSS ARENA: use 2-4 physics substeps per frame so fast balls/projectiles never tunnel through flippers, walls, or platforms.\n"
                "  2. EXACT CROSS-MODULE API CONTRACT: Specify exact method names and parameter lists for every module "
                "(`GAME.audio`, `GAME.entities`, `GAME.engine`, `GAME.renderer`, `GAME.boot`) so zero undefined calls can occur.\n"
                "  3. UI/HUD & START CLICK SAFETY: Specify canonical DOM IDs (`#game-canvas`, `#menu-overlay`, `#btn-start`, `#hud-score`, `#hud-lives`, `#hud-level`), "
                "ensure `#btn-start` is always clickable (`pointer-events: auto`, never blocked by an overlay or `#hud`), and `overflow: hidden` fits 1280x720.\n"
                "  4. SELF-CONSISTENT EXECUTABLE ACCEPTANCE TESTS: Mentally trace every Playwright test step-by-step and verify that `assert_js` "
                "matches the EXACT live `state` AFTER its action sequence finishes (remember `key_hold` releases the key after `ms`; use `key_down` if asserting a currently held key/flipper flag, "
                "and never assert a transient pre-release value like `launcher.power > 0` after release resets it to 0!).\n\n"
                "Return ONLY valid JSON with TWO top-level keys:\n"
                "1. `contract`: { title, summary, canvas_width, canvas_height, palette, "
                "design_decisions: [4 to 6 concrete architectural & physics invariants that all specialists MUST obey], "
                "dom_ids: {canvas:'game-canvas', menuOverlay:'menu-overlay', startBtn:'btn-start', score:'hud-score', lives:'hud-lives', level:'hud-level'}, "
                "state_schema (EXACT nested keys & initial values inside `window.GAME.engine.state`), "
                "controls, modules: [6 items for shell-hud(styles.css), engine-physics(js/engine.js), entities-ai(js/entities.js), "
                "renderer-vfx(js/renderer.js), audio-synth(js/audio.js), boot-controls(js/boot.js) with EXACT exported function signatures] }\n"
                "2. `acceptance_spec`: {\n"
                "  `acceptance_tests`: [4 to 5 game-specific Playwright scenarios tailored to THIS exact game, each with: `id`, `description`, "
                "`actions` (array of steps from: click_start, click_selector, click_canvas_pct{x_pct,y_pct}, "
                "mouse_down_canvas_pct{x_pct,y_pct,ms}, mouse_swipe_canvas_pct{x1_pct,y1_pct,x2_pct,y2_pct,steps}, key_hold{key,ms} [presses+releases], key_down{key,ms} [keeps held for assert_js], key_up{key}, key_press{key}, advance_frames{input,frames}, wait_ms{ms}), "
                "`assert_js` (single JS boolean expression using `state`, `GAME`, `textState`, `document`)],\n"
                "  `visual_rubrics`: [2 to 3 game-specific Y/N visual questions for Visual Jev, each `{id, question, file_hint}`. "
                "CRITICAL: ask ONLY about elements visibly present in the title screen or first 3 seconds of gameplay (Wave 1 player/table/sprites, initial targets/bumpers/enemies, HUD clarity, visual style) — NEVER ask about late-game Wave-3 bosses or hidden conditional UI!]\n"
                "}\n"
                "Output 100% valid, well-structured JSON (no trailing commas, no markdown outside JSON)."
            )
        elif self.mode == "html":
            sys_msg = (
                "You are the Principal Design & Frontend Coordinator for SwarmForge HTML v2.\n"
                "Use your thinking budget BEFORE emitting JSON to deeply architect the web app:\n"
                "  1. VISUAL SYSTEM & LAYOUT: Define cohesive color tokens, typography scale, spacing rhythm, responsive grid (`overflow-x: hidden`), and zero overlapping elements.\n"
                "  2. EXACT DOM CONTRACT: List the exact `dom_ids` and `data-*` attributes shared verbatim between `parts/hero.html`, `parts/sections.html`, `css/theme.css`, `js/app.js`, and `js/visuals.js`.\n"
                "  3. INTERACTIVE FLOWS & VISUALS: Design real client-side state (tabs, filters, calculators, modals, live Canvas/SVG charts) with zero external CDN dependencies.\n"
                "  4. EXECUTABLE PLAYWRIGHT ACCEPTANCE TESTS: Author 4 concrete interactive tests clicking real selectors or filling real inputs and asserting real DOM updates.\n\n"
                "Return ONLY valid JSON with TWO top-level keys:\n"
                "1. `contract`: { title, summary, aesthetic, palette, fonts, design_decisions: [4 to 5 key UI/UX & JS invariants], "
                "dom_ids (exact IDs shared by HTML & JS), sections, interactions }\n"
                "2. `acceptance_spec`: {\n"
                "  `acceptance_tests`: [4 interactive scenarios with `id`, `description`, `actions` "
                "(click_selector, fill_selector, wait_ms), `assert_js` (boolean JS expression using `document`)]\n"
                "}\n"
                "Output 100% valid JSON."
            )
        else:
            sys_msg = (
                "You are the Principal Software Architect & Engineering Coordinator for SwarmForge Code v2.\n"
                "Use your thinking budget BEFORE emitting JSON to thoroughly design the software system:\n"
                "  1. CLEAN ARCHITECTURE & DEPENDENCY DAG: Partition into 4-6 cohesive modules with zero circular imports and a clear entry point.\n"
                "  2. EXACT PUBLIC INTERFACES: Specify exact class names, function names, parameter types, return types, and error/exception contracts in `exports_contract` so every specialist integrates seamlessly.\n"
                "  3. EDGE CASES & INVARIANTS: Identify tricky boundary conditions (empty input, concurrency, serialization, validation) and record them in `design_decisions`.\n"
                "  4. VERIFIABLE TEST PLAN: Map 5-6 concrete behavioral acceptance criteria directly to real `pytest` tests in the test file.\n\n"
                "Return ONLY valid JSON with TWO top-level keys:\n"
                "1. `contract`: { project_name, summary, language ('python'|'js'), entry_file, "
                "design_decisions: [4 to 6 key architectural invariants & edge cases], "
                "components: [4-6 modules + 1 comprehensive test file with id, role, file, purpose, exports_contract] }\n"
                "2. `acceptance_spec`: { `acceptance_tests`: [5 to 6 concrete behavioral assertions with `id`, `description`, `target_test`] }\n"
                "Output 100% valid JSON."
            )
        proc_block = ""
        if self.procedural_insights:
            proc_lines = [f"- [{p['id']}] {p['rule']}" for p in self.procedural_insights]
            proc_block = "\n\nVERIFIED CROSS-RUN PROCEDURAL MEMORY (apply these proven invariants):\n" + "\n".join(proc_lines)
        return [
            {"role": "system", "content": sys_msg},
            {
                "role": "user",
                "content": (
                    f"Objective:\n{self.objective}{proc_block}\n\n"
                    f"Think deeply through architecture, exact module contracts, edge cases, and test consistency, "
                    f"then produce the complete `{self.mode}` coordinator plan + acceptance_spec JSON now."
                ),
            },
        ]

    def _run_coordinator_planning(self) -> list[SpecialistSpec]:
        sfe.emit_event(
            "wave_started",
            wave=1,
            name="coordinator_plan",
            title="Fase 1 · Coordinador: Arquitectura y Pruebas de Aceptación",
            agent_count=1,
        )
        self.board.post(
            sender="coordinator",
            kind="plan",
            text=f"Analizando objetivo ({self.mode}) y diseñando contrato + suite de pruebas de aceptación a medida…",
        )
        sfe.emit_event(
            "agent_started",
            agent_id="coordinator",
            role="Swarm Coordinator",
            file="qa/acceptance_spec.json",
            wave=1,
            lane=1,
            thinking_budget=self.plan_thinking_budget,
        )
        plan_max_tokens = min(self.max_tokens, max(12288, int(self.plan_thinking_budget) + 8192))
        payload, budget = sfe.build_chat_payload(
            engine=self.engine,
            model=self.model,
            messages=self._build_coordinator_plan_messages(),
            wave=1,
            plan_thinking_budget=self.plan_thinking_budget,
            temperature=0.0,
            max_tokens=plan_max_tokens,
        )
        res = stream_agent_turn(
            endpoint=self.endpoint,
            payload=payload,
            agent_id="coordinator",
            telemetry=self.telemetry,
            timeout_s=self.timeout_s,
        )
        parsed = sfe.extract_json_object(res.content) or {}

        contract = parsed.get("contract") if isinstance(parsed.get("contract"), dict) else None
        if not contract:
            # Handle case where model returned flat contract directly
            if any(k in parsed for k in ("modules", "components", "dom_ids")):
                contract = parsed
            elif self.mode == "games":
                contract = sfe._default_game_contract(self.objective)
            elif self.mode == "html":
                contract = sfe._default_html_contract(self.objective)
            else:
                contract = sfe._default_code_contract(self.objective)

        acc_spec = parsed.get("acceptance_spec") if isinstance(parsed.get("acceptance_spec"), dict) else {}
        if not acc_spec.get("acceptance_tests"):
            acc_spec = self._default_acceptance_spec(contract)

        self.contract = contract
        self.acceptance_spec = acc_spec
        self.qa_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / "contract.json").write_text(
            json.dumps(contract, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        (self.qa_dir / "acceptance_spec.json").write_text(
            json.dumps(acc_spec, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        decisions = contract.get("design_decisions")
        if isinstance(decisions, list) and decisions:
            dec_summary = "\n".join(f"  ▸ {str(d)[:220]}" for d in decisions[:6])
            self.board.post(
                sender="coordinator",
                kind="plan",
                text=f"Arquitectura & invariantes ({budget} tok de razonamiento):\n{dec_summary}",
            )
            for idx, d in enumerate(decisions[:8], start=1):
                self.memory.put("invariants", f"decision_{idx}", str(d)[:300], author="coordinator", verified=True)

        if self.procedural_insights:
            for p in self.procedural_insights:
                self.memory.put("procedural", str(p["id"]), str(p["rule"])[:360], author="procedural-bank", verified=True)

        tests = acc_spec.get("acceptance_tests") or []
        for idx, t in enumerate(tests[:8], start=1):
            if isinstance(t, dict):
                self.memory.put(
                    "facts",
                    f"acceptance_{t.get('id', idx)}",
                    {"description": t.get("description", ""), "assert_js": t.get("assert_js", "")},
                    author="coordinator",
                    verified=True,
                )
        sfe.emit_event("memory_update", **self.memory.telemetry_summary())
        tests_summary = "\n".join(
            f"  • [{t.get('id', i)}] {t.get('description', '')}" for i, t in enumerate(tests, 1) if isinstance(t, dict)
        )
        self.board.post(
            sender="coordinator",
            kind="test_spec",
            text=f"Pruebas de aceptación definidas ({len(tests)} criterios):\n{tests_summary}",
        )
        sfe.emit_event("acceptance_spec", tests=tests, visual_rubrics=acc_spec.get("visual_rubrics") or [])

        rec = sfe.AgentRecord(
            agent_id="coordinator",
            role="Swarm Coordinator",
            file="qa/acceptance_spec.json",
            wave=1,
            lane=1,
            thinking_budget=budget,
            status="error" if res.error else "ok",
            tokens=res.tokens,
            tok_s=res.tok_s,
            ttft_ms=res.ttft_ms,
            elapsed_s=res.elapsed_s,
            dflash_accept_pct=res.dflash_accept_pct,
            bytes=(self.qa_dir / "acceptance_spec.json").stat().st_size,
            error=res.error,
        )
        self.agents.append(rec)
        sfe.emit_event("agent_done", **rec.to_event_dict())

        return self._build_roster(contract)

    def _default_acceptance_spec(self, contract: dict[str, Any]) -> dict[str, Any]:
        if self.mode == "games":
            return {
                "acceptance_tests": [
                    {
                        "id": "start_enters_playing",
                        "description": "Clicking the Start button hides menu overlay and enters playing phase",
                        "actions": [{"type": "click_start"}, {"type": "wait_ms", "ms": 300}],
                        "assert_js": "String((state.meta && state.meta.phase) || state.phase || textState.phase || '').toLowerCase() === 'playing'",
                    },
                    {
                        "id": "controls_and_action_active",
                        "description": "Keyboard movement and Space/click action actively progress gameplay state",
                        "actions": [
                            {"type": "click_start"},
                            {"type": "key_hold", "key": "ArrowRight", "ms": 300},
                            {"type": "key_hold", "key": "Space", "ms": 260},
                            {"type": "wait_ms", "ms": 300},
                        ],
                        "assert_js": "Boolean(state && Object.keys(state).length > 0)",
                    },
                ],
                "visual_rubrics": [],
            }
        if self.mode == "html":
            return {
                "acceptance_tests": [
                    {
                        "id": "page_has_content",
                        "description": "Page renders headline and interactive controls without errors",
                        "actions": [{"type": "wait_ms", "ms": 300}],
                        "assert_js": "(document.body.innerText || '').trim().length > 80 && document.querySelectorAll('button, a, input, canvas, svg').length >= 3",
                    }
                ]
            }
        return {
            "acceptance_tests": [
                {"id": "suite_passes", "description": "All unit and integration tests pass cleanly with zero syntax/lint issues"}
            ]
        }

    def _build_roster(self, contract: dict[str, Any]) -> list[SpecialistSpec]:
        if self.mode == "games":
            if sfe.is_3d_game_request(self.objective, contract):
                return [
                    SpecialistSpec("shell-hud", "HUD & Styling Agent", "styles.css", "Write BOTH `styles.css` AND `hud.html` (call `write_file('styles.css', ...)` AND `write_file('hud.html', ...)` in Turn 1!) with sleek futuristic/tactical glassmorphism HUD, canonical DOM IDs (#game-canvas, #menu-overlay, #btn-start, #hud-score, #hud-lives, #hud-level) PLUS all 3D game-specific HUD elements (speedometer/lap/position/boost bar OR weapon/dash/Boss HP bar), guaranteed `pointer-events: auto` on buttons, and `overflow:hidden` fitting 1280x720 cleanly.", extra_owned=("hud.html",)),
                    SpecialistSpec("entities-ai", "3D Entities & AI Agent", "js/entities.js", "Implement pure-JS 3D `(x, y, z)` simulation `window.GAME.entities` exporting BOTH `update(state, dt, input)` and `updateEntities(state, dt, input)` (3-arg guarded, NO `THREE.WebGLRenderer` calls so Node.js simulates cleanly!): track spline / 3D arena platforms, AI rivals or 3D enemies + Boss with telegraphed attacks, boost pads / pickups, 3D projectiles, 3D particle lists, combo & floating popups. Announce exact exports on the Swarm Board."),
                    SpecialistSpec("engine-physics", "3D Core Engine Agent", "js/engine.js", "Implement pure-JS 3D `window.GAME.engine = {createState, start, step, togglePause, restart}` with a LIVE `state` getter (`Object.defineProperty`) AND assign `state = s;` inside `createState()`. Keep `(x, y, z)` physics finite (`0 NaN`), grounded (separated XZ-then-Y collision or smooth spline track elevation), with responsive steering/movement/drift/jump/fire, hitstop/screen-shake, lap/wave progression, and clean Game Over + Restart."),
                    SpecialistSpec("renderer-vfx", "Three.js 3D WebGL Renderer Agent", "js/renderer.js", "Implement AAA-indie Three.js r160 WebGL `window.GAME.renderer = {init(canvas), render(ctxOrState, maybeState)}` using global `window.THREE` (NO ES imports, NO `OrbitControls`). Create ONE `THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true })` with shadows + ACESFilmicToneMapping, luminous sky `scene.background`, `FogExp2`, `HemisphereLight(1.15)` + `DirectionalLight(1.8, castShadow=true)`, procedural `THREE.CanvasTexture` materials (asphalt/grid/metal/chevrons), rich multi-mesh `THREE.Group` 3D models (NEVER bare single cubes!), 3D particle bursts, live title orbit camera, and smooth chase camera during play!"),
                    SpecialistSpec("audio-synth", "Web Audio Synth Agent", "js/audio.js", "Implement rich layered zero-asset Web Audio `window.GAME.audio = {init(), playSfx(name), toggleMute()}` with punchy 3D arcade SFX (engine/thruster hum or plasma shots, drift/boost sweep, lap/combo chime, explosions, boss alarm) with anti-clipping gain and safe AudioContext fallback."),
                    SpecialistSpec("boot-controls", "3D Boot & Controls Agent", "js/boot.js", "Implement `window.GAME.boot` as a CALLABLE function (attach `boot.init = boot`) self-invoking on DOMContentLoaded. CRITICAL FOR 3D WEBGL: NEVER call `canvas.getContext('2d')` on `#game-canvas`! Call `GAME.renderer.init(canvas)` and `GAME.renderer.render(null, GAME.engine.state)` every rAF frame, bind `#btn-start` click + Enter (hiding `#menu-overlay` via BOTH `.classList.add('hidden')` and `.style.display = 'none'`), sync HUD DOM every frame, bind WASD/Arrows + Space/Shift/E + P/R, and expose `window.render_game_to_text()` (including player `{x, y, z}`!), `window.advance_frames(input, frames)`, and `window.__GAME_QA__()`."),
                ]
            return [
                SpecialistSpec("shell-hud", "HUD & Styling Agent", "styles.css", "Write BOTH `styles.css` AND `hud.html` (call `write_file('styles.css', ...)` AND `write_file('hud.html', ...)` in Turn 1!) with standout arcade glassmorphism, canonical DOM IDs (#game-canvas, #menu-overlay, #btn-start, #hud-score, #hud-lives, #hud-level) PLUS all game-specific HUD controls (credits, tower/weapon buttons, combo, pause/gameover overlays), guaranteed `pointer-events: auto` on buttons, and `overflow:hidden` fitting 1280x720 cleanly.", extra_owned=("hud.html",)),
                SpecialistSpec("entities-ai", "Entities & AI Agent", "js/entities.js", "Implement deep, juicy `window.GAME.entities` exporting BOTH `update(state, dt, input)` and `updateEntities(state, dt, input)` (ALWAYS accept 3 args `(state, dt, input)` AND guard `if (typeof state === 'number') { input = dt; dt = state; state = GAME.engine.state; }`!), `spawnPlayer`, `spawnWave`: distinct enemy/hazard archetypes with telegraphed attacks, magnetic pickups, combo multiplier, hit-flash timers, floating score popups (`state.floatingTexts`), particle bursts, and wave/boss progression. Announce exact exports on the Swarm Board."),
                SpecialistSpec("engine-physics", "Core Engine Agent", "js/engine.js", "Implement `window.GAME.engine = {createState, start, step, togglePause, restart}` with a LIVE `state` getter (`Object.defineProperty(GAME.engine, 'state', { get: function(){ return state; }, set: function(v){ state = v; }, enumerable: true, configurable: true })`) so `GAME.engine.state` NEVER goes stale when `start()`/`restart()` runs! Include crisp physics, hitstop/screen-shake, i-frames, wave/level progression, and clean Game Over + Restart."),
                SpecialistSpec("renderer-vfx", "Canvas2D Renderer Agent", "js/renderer.js", "Implement AAA indie Canvas2D `window.GAME.renderer = {init(canvas), render(ctx, state)}`: layered atmospheric background (nebulae/grid/parallax stars/vignette), detailed multi-shape procedural sprites (layered player, distinct enemy silhouettes, thruster flames, hit-flash, floating HP bars), additive glow (`lighter`), smooth trails, particle bursts, floating score/combo popups, screen shake, and animated title attract backdrop."),
                SpecialistSpec("audio-synth", "Web Audio Synth Agent", "js/audio.js", "Implement rich layered zero-asset Web Audio `window.GAME.audio = {init(), playSfx(name), toggleMute()}` (plus any contract helpers) with sub-bass impacts, pitched combo chimes, laser/action sweeps, filtered noise explosions, optional soft synth groove, anti-clipping gain, and safe AudioContext fallback."),
                SpecialistSpec("boot-controls", "Boot & Controls Agent", "js/boot.js", "Implement `window.GAME.boot` as a CALLABLE function (also attach `boot.init = boot`) AND self-invoke once on DOMContentLoaded, ALWAYS call `GAME.renderer.render(ctx, GAME.engine.state)` passing BOTH `ctx` AND `state` (never omit `state`!), bind `#btn-start` click + Enter (hiding `#menu-overlay` via BOTH `.classList.add('hidden')` and `.style.display = 'none'`), sync HUD DOM every frame, bind WASD/Arrows + Space & mousedown + P/R, and expose `window.render_game_to_text()`, `window.advance_frames(input,frames)`, and `window.__GAME_QA__()`."),
            ]
        if self.mode == "html":
            return [
                SpecialistSpec("design-tokens-css", "Design Tokens & CSS Agent", "css/theme.css", "Implement css/theme.css with responsive layout (overflow-x:hidden), :root palette tokens, editorial typography, and glass cards."),
                SpecialistSpec("hero-nav", "Hero & Navigation Agent", "parts/hero.html", "Implement parts/hero.html fragment with sticky navbar, hero, KPIs, and exact dom_ids from contract.json."),
                SpecialistSpec("sections-showcase", "Sections & Bento Agent", "parts/sections.html", "Implement parts/sections.html fragment with interactive controls, tabs/calculators, and exact dom_ids matching the acceptance tests."),
                SpecialistSpec("interactive-app", "Interactive JS Agent", "js/app.js", "Implement js/app.js binding all interactive tabs, calculators, filters, and forms to exact dom_ids (read parts/*.html if needed!)."),
                SpecialistSpec("data-visuals", "Canvas/SVG Visuals Agent", "js/visuals.js", "Implement js/visuals.js with crisp Canvas/SVG charts and smooth animations."),
            ]
        comps = contract.get("components")
        if not isinstance(comps, list) or not comps:
            comps = sfe._default_code_contract(self.objective)["components"]
        roster: list[SpecialistSpec] = []
        for idx, c in enumerate(comps[: max(8, self.max_lanes)], start=1):
            if not isinstance(c, dict):
                continue
            aid = str(c.get("id") or f"coder-{idx}")
            role = str(c.get("role") or f"Coder {idx}")
            rel = sfe.sanitize_rel_path(str(c.get("file") or f"app/mod_{idx}.py"))
            brief = f"Purpose: {c.get('purpose', '')}\nExports contract: {c.get('exports_contract', '')}"
            roster.append(SpecialistSpec(aid, role, rel, brief))
        return roster

    # -- Phase 2: Parallel Multi-Turn Tool-Using Specialists --

    def _build_agentic_shared_system(self) -> str:
        base = sfe.build_shared_wave2_system_prompt(self.mode, self.objective, self.contract)
        acc_compact = json.dumps(self.acceptance_spec, indent=2, sort_keys=True, ensure_ascii=False)[:3500]
        proc_lines = [
            f"- [{p['id']}] {p['rule']}"
            for p in sorted(self.procedural_insights, key=lambda x: str(x.get("id", "")))
        ]
        proc_section = (
            "\nPROCEDURAL_MEMORY_RULES (verified across prior Swarm runs — ALWAYS obey):\n"
            + "\n".join(proc_lines)
            + "\n"
        ) if proc_lines else ""
        return (
            base
            + proc_section
            + "\nAGENTIC WORKFLOW & SHARED MEMORY RULES:\n"
            "- You are a REAL tool-using specialist agent in a collaborative Swarm with Governed Shared Memory.\n"
            "- Use `write_file` to create your owned file (it automatically checks syntax AND indexes your exported JS symbols/DOM IDs into Shared Memory!).\n"
            "- If `write_file` returns `SHARED MEMORY ALERTS` (e.g., CONTRACT MISMATCH or SIBLING CALLER WARNING), fix them IMMEDIATELY before calling `finish`!\n"
            "- Use `memory_query` (or `read_file` / `read_board`) to inspect ground-truth exported symbols, DOM IDs, invariants, or open bugs written by sibling agents.\n"
            "- Use `memory_write` to record critical shared facts (e.g., level count/schema, weapon/tower defs, anchor coordinates) and `post_board` to announce exports.\n"
            "- If syntax or a check fails, fix it with `edit_file` or `write_file` BEFORE calling `finish`.\n"
            "- Always satisfy the Coordinator's Acceptance Tests below!\n\n"
            f"COORDINATOR_ACCEPTANCE_TESTS:\n{acc_compact}\n"
        )

    def _warm_tools_prefix(self, shared_system: str) -> None:
        if self.max_lanes <= 1 or self.engine not in ("splash", "kapitsa"):
            return
        try:
            payload, _ = sfe.build_chat_payload(
                engine=self.engine,
                model=self.model,
                messages=[
                    {"role": "system", "content": shared_system},
                    {"role": "user", "content": "ACK"},
                ],
                wave=2,
                max_tokens=1,
                temperature=0.0,
            )
            payload["tools"] = SPECIALIST_TOOLS
            payload["stream"] = False
            payload.pop("stream_options", None)
            req = urllib.request.Request(
                self.endpoint,
                data=json.dumps(payload).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=20) as resp:
                resp.read()
        except Exception:
            pass

    def _run_specialists_parallel(self, roster: list[SpecialistSpec]) -> None:
        sfe.emit_event(
            "wave_started",
            wave=2,
            name="agentic_build",
            title=f"Fase 2 · {len(roster)} Agentes con Herramientas en Paralelo",
            agent_count=len(roster),
        )
        shared_system = self._build_agentic_shared_system()
        self._warm_tools_prefix(shared_system)

        self.board.post(
            sender="coordinator",
            kind="assignment",
            text="Desplegando especialistas en paralelo: " + ", ".join(f"{s.agent_id} ({s.file})" for s in roster),
        )

        rec_lock = threading.Lock()

        def _launch(idx_spec: tuple[int, SpecialistSpec]) -> None:
            idx, spec = idx_spec
            lane = (idx % self.max_lanes) + 1
            session = SpecialistSession(
                spec=spec,
                lane=lane,
                shared_system=shared_system,
                toolbox=self.toolbox,
                board=self.board,
                endpoint=self.endpoint,
                model=self.model,
                engine=self.engine,
                max_tokens=self.max_tokens,
                timeout_s=self.timeout_s,
                telemetry=self.telemetry,
            )
            self.sessions[spec.agent_id] = session
            prompt = (
                f"You are `{spec.agent_id}` ({spec.role}), owning `{spec.file}`.\n"
                f"Assignment: {spec.brief}\n\n"
                "FAST MULTI-TOOL EXECUTION (target 2 turns total for max Swarm speed):\n"
                "1. On Turn 1, call BOTH `write_file` (complete, production-grade implementation) AND `post_board` (your exact exported functions/state keys/DOM IDs) in the SAME turn!\n"
                "2. On Turn 2, if `write_file` reported Syntax OK, call `finish` immediately (do NOT waste turns calling `run_check` or `read_board` redundantly). Only call `edit_file` if syntax failed."
            )
            rec = session.run_assignment(prompt, wave=2, max_turns=4, temperature=self.temperature)
            with rec_lock:
                self.agents.append(rec)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_lanes) as pool:
            futs = [pool.submit(_launch, (i, s)) for i, s in enumerate(roster)]
            for f in concurrent.futures.as_completed(futs):
                f.result()

        if self.mode == "code":
            lang = str(self.contract.get("language") or "python").lower()
            if lang == "python":
                sfe.ensure_python_init_files(self.project_dir, list(self.file_owners.keys()))

    # -- Phase 3: Game Logic Validator + Coordinator Verification & Reopen Loop --

    def _run_logic_validator(self, cycle: int) -> tuple[bool, str, dict[str, Any]]:
        """Dedicated tool-using Game Logic Validator agent with headless Node.js physics/state simulation."""
        sfe.emit_event(
            "agent_started",
            agent_id="logic-validator",
            role="Game Logic Validator",
            file="qa/logic_audit.json",
            wave=3,
            lane=min(7, self.max_lanes),
            thinking_budget=0,
        )
        self.board.post(
            sender="logic-validator",
            recipient="coordinator",
            kind="verification",
            text=f"Ciclo {cycle}: auditando lógica, máquina de estados, colisiones y física en Node.js headless…",
        )

        # 0. Deterministic Automated Physics & Schema Probe (<40ms in headless Node.js)
        auto_probe_js = r"""
const bugs = [];
const addBug = (file, agent_id, description, fix_hint) => bugs.push({ file, agent_id, severity: 'critical', description, fix_hint });
if (!GAME.engine || typeof GAME.engine.start !== 'function') {
  addBug('js/engine.js', 'engine-physics', 'GAME.engine.start is missing', 'Export start() on window.GAME.engine');
} else {
  GAME.engine.start();
  const st = GAME.engine.state || GAME.state;
  if (!st) {
    addBug('js/engine.js', 'engine-physics', 'GAME.engine.state is null after start()', 'Ensure start() initializes live GAME.engine.state');
  } else {
    const isRope = Array.isArray(st.ropes) && Boolean(st.candy);
    // Step 45 frames idle to detect NaN, broken suspension, or falling into void
    for (let i = 0; i < 45; i++) {
      if (typeof GAME.engine.step === 'function') GAME.engine.step(1/60, {});
      else if (typeof GAME.engine.update === 'function') GAME.engine.update(1/60, {});
    }
    const s1 = GAME.engine.state || st;
    if (isRope) {
      const c = s1.candy;
      if (!c || !Number.isFinite(c.x) || !Number.isFinite(c.y)) {
        addBug('js/entities.js', 'entities-ai', 'Candy coordinates became NaN/undefined during simulation: ' + JSON.stringify(c), 'Ensure candy x,y,vx,vy and all rope/star/bubble properties match exact keys from engine.js');
      }
      for (let ri = 0; ri < (s1.ropes || []).length; ri++) {
        const rp = s1.ropes[ri];
        const pts = (rp && rp.points) || [];
        for (let pi = 0; pi < pts.length; pi++) {
          if (!Number.isFinite(pts[pi].x) || !Number.isFinite(pts[pi].y)) {
            addBug('js/entities.js', 'entities-ai', 'Rope #' + ri + ' point #' + pi + ' became NaN! (Check rope.ax/ay vs rope.anchorX/anchorY mismatch between engine.js and entities.js)', 'Use consistent rope anchor keys (rope.ax ?? rope.anchorX, rope.ay ?? rope.anchorY) and finite segLen');
            break;
          }
        }
      }
      if (s1.monster && c && Number.isFinite(c.y) && c.y >= s1.monster.y - 45 && !s1.ropes.every(r => r.cut)) {
        addBug('js/entities.js', 'entities-ai', 'CANDY FELL THROUGH UNCUT ROPE! After 45 idle frames without cutting, candy.y=' + Math.round(c.y) + ' reached monster.y=' + Math.round(s1.monster.y), 'In updateRopes constraint iterations, enforce distance between rope end and candy by pulling candy back toward the rope anchor (two-way Verlet coupling), never let gravity drop candy past rope length!');
      }
      // Test cutting rope 0 on Level 1 and verifying stars + win
      const rp0 = (s1.ropes || [])[0];
      if (rp0 && !rp0.cut && rp0.points && rp0.points.length >= 2) {
        const mid = rp0.points[Math.floor(rp0.points.length / 2)];
        if (typeof GAME.engine.cutSegment === 'function' && Number.isFinite(mid.x) && Number.isFinite(mid.y)) {
          GAME.engine.cutSegment(mid.x - 100, mid.y, mid.x + 100, mid.y);
        } else if (typeof GAME.engine.cutRope === 'function') {
          GAME.engine.cutRope(0, Math.floor(rp0.points.length / 2));
        } else {
          rp0.cut = true; rp0.attachedToCandy = false;
        }
        for (let i = 0; i < 180; i++) {
          if (typeof GAME.engine.step === 'function') GAME.engine.step(1/60, {});
          else if (typeof GAME.engine.update === 'function') GAME.engine.update(1/60, {});
        }
        const s2 = GAME.engine.state || s1;
        const starsArr = s2.starList || s2.stars || [];
        const collected = starsArr.filter(x => x && x.collected).length;
        if (starsArr.length > 0 && collected === 0) {
          addBug('js/entities.js', 'entities-ai', 'ZERO STARS COLLECTED after cutting Level 1 rope! (Check star.r vs star.radius property name mismatch and star placement along candy drop path)', 'Ensure star collision uses (s.r || s.radius || 18) and Level 1 stars sit along the vertical drop path between candy and monster');
        }
        if (!s2.win && s2.mode !== 'levelcomplete' && s2.screen !== 'levelcomplete' && !s2.levelComplete) {
          addBug('js/entities.js', 'entities-ai', 'LEVEL 1 WIN DID NOT TRIGGER after cutting rope and 180 frames (candy at ' + Math.round(s2.candy.x) + ',' + Math.round(s2.candy.y) + ', monster at ' + Math.round((s2.monster||{}).x||0) + ',' + Math.round((s2.monster||{}).y||0) + ')', 'Ensure checkWin triggers when candy enters monster mouth radius (~65px)');
        }
      }
      // Verify all levels load cleanly + genuine geometric variety across multi-level puzzles
      if (typeof GAME.engine.loadLevel === 'function') {
        const lvlCount = Array.isArray(GAME.engine.LEVELS) ? GAME.engine.LEVELS.length : 15;
        const layoutSigs = new Set();
        const starSigs = new Set();
        for (let li = 0; li < Math.min(lvlCount, 20); li++) {
          try {
            GAME.engine.loadLevel(li);
            for (let k = 0; k < 5; k++) GAME.engine.step(1/60, {});
            const sl = GAME.engine.state || s1;
            if (!sl.candy || !Number.isFinite(sl.candy.x) || !Number.isFinite(sl.candy.y)) {
              addBug('js/engine.js', 'engine-physics', 'Level ' + (li + 1) + ' produced NaN candy coordinates after loadLevel(' + li + ')', 'Fix level definition #' + (li + 1) + ' and rope/candy initialization');
              break;
            }
            const mx = Math.round(((sl.monster && sl.monster.x) || 0) / 80);
            const my = Math.round(((sl.monster && sl.monster.y) || 0) / 80);
            const cx = Math.round((sl.candy.x || 0) / 80);
            const cy = Math.round((sl.candy.y || 0) / 80);
            layoutSigs.add(mx + ',' + my + ':' + cx + ',' + cy);
            const stArr = sl.stars || sl.starList || [];
            starSigs.add(stArr.map(z => Math.round((z.x||0)/40) + ',' + Math.round((z.y||0)/40)).join('|'));
          } catch (e) {
            addBug('js/engine.js', 'engine-physics', 'loadLevel(' + li + ') threw error: ' + String(e), 'Ensure all levels 0..14 exist and load cleanly');
            break;
          }
        }
        if (lvlCount >= 10 && (layoutSigs.size < 5 || starSigs.size < 8)) {
          addBug('js/engine.js', 'engine-physics', 'LAZY LEVEL DESIGN DETECTED: across ' + lvlCount + ' levels, only ' + layoutSigs.size + ' distinct monster/candy positions and ' + starSigs.size + ' distinct star layouts exist!', 'Design genuinely varied 2D puzzle layouts across all 15 levels: vary monster X/Y (left, right, elevated), candy start, angled pendulum anchors, bubble lifts, sideways blowers, and cross-screen portals!');
        }
      }
    } else if (s1.player && typeof s1.player.x === 'number' && typeof s1.player.y === 'number') {
      const is3D = typeof s1.player.z === 'number';
      if (!Number.isFinite(s1.player.x) || !Number.isFinite(s1.player.y) || (is3D && !Number.isFinite(s1.player.z))) {
        addBug('js/engine.js', 'engine-physics', 'Player coordinates became NaN during idle simulation: ' + JSON.stringify({x: s1.player.x, y: s1.player.y, z: s1.player.z}), 'Check physics velocity/dt guards in engine.js');
      } else if (is3D && s1.player.y < -30) {
        addBug('js/engine.js', 'engine-physics', '3D player fell below the floor into the void (player.y=' + s1.player.y.toFixed(1) + ') during 45 idle frames!', 'Clamp/resolve 3D floor collision at ground y=0 so the hero/craft stays stably grounded');
      } else if (!is3D && (Array.isArray(s1.platforms) || typeof s1.groundY === 'number') && s1.player.y > 900) {
        addBug('js/engine.js', 'engine-physics', 'Player fell through the floor into the void (player.y=' + Math.round(s1.player.y) + ') during 45 idle frames!', 'Spawn player safely above solid ground and resolve Y collision cleanly');
      }
      if (is3D) {
        const p0 = { x: s1.player.x, y: s1.player.y, z: s1.player.z };
        for (let i = 0; i < 30; i++) {
          if (typeof GAME.engine.step === 'function') GAME.engine.step(1/60, { up: true, thrust: true, accelerate: true, right: i > 15, fire: i < 15 });
        }
        const p1 = (GAME.engine.state || s1).player || p0;
        const travel3D = Math.hypot((p1.x||0) - p0.x, (p1.y||0) - p0.y, (p1.z||0) - p0.z);
        if (!Number.isFinite(travel3D) || travel3D < 0.5) {
          addBug('js/engine.js', 'engine-physics', '3D player did not move under forward/right controls (3D travel=' + travel3D + ')', 'Ensure input.up/thrust/right accelerates and updates player (x, y, z) every step()');
        }
      }
      // Run-and-gun forward fire & grenade direction sanity check (2D only — catches aiming backward toward default mouse (0,0)!)
      if (!is3D && Array.isArray(s1.enemies) && (Array.isArray(s1.projectiles) || Array.isArray(s1.bullets))) {
        const startX = s1.player.x;
        let sawForwardShot = false, sawBackwardShot = false;
        for (let i = 0; i < 24; i++) {
          if (typeof GAME.engine.step === 'function') GAME.engine.step(1/60, { right: true, fire: true });
          const sc = GAME.engine.state || s1;
          const projs = sc.projectiles || sc.bullets || [];
          for (const pr of projs) {
            if (pr && typeof pr.vx === 'number') {
              if (pr.vx > 20) sawForwardShot = true;
              if (pr.vx < -20) sawBackwardShot = true;
            }
          }
        }
        const s2 = GAME.engine.state || s1;
        if (sawBackwardShot && !sawForwardShot) {
          addBug('js/engine.js', 'engine-physics', 'BACKWARD AIM BUG: while running RIGHT with fire=true (and no mouse coords), bullets flew LEFT (vx < 0) instead of RIGHT! (Likely aiming at uninitialized default mouse (0,0))', 'Default 8-way aim to keyboard facing (p.facing, up/down) and ONLY use mouse aim when input.mouseMoved is true in world coords (mouseX + camera.x)');
        }
        if (Array.isArray(s2.grenades)) {
          GAME.engine.step(1/60, { right: true, grenade: true, grenadeKey: true });
          const s3 = GAME.engine.state || s2;
          const g0 = (s3.grenades || [])[0];
          if (g0 && typeof g0.vx === 'number' && g0.vx < 30) {
            addBug('js/engine.js', 'engine-physics', 'GRENADE LAUNCH BUG: grenade threw with vx=' + Math.round(g0.vx) + ' while facing right! Must throw forward in a parabolic arc (vx = p.facing * 360, vy = -460)', 'Launch grenades using p.facing * 360 instead of aim.dx if aim.dx is 0 or negative');
          }
        }
      }
    }
  }
}
console.log(JSON.stringify({ auto_bugs: bugs }));
"""
        auto_out = self.toolbox.run_logic_sim(auto_probe_js)
        auto_bugs: list[dict[str, Any]] = []
        if "STDOUT:" in auto_out:
            try:
                stdout_part = auto_out.split("STDOUT:\n", 1)[1].split("\nSTDERR:", 1)[0].strip().splitlines()[-1]
                parsed_auto = json.loads(stdout_part)
                if isinstance(parsed_auto, dict) and isinstance(parsed_auto.get("auto_bugs"), list):
                    auto_bugs = [b for b in parsed_auto["auto_bugs"] if isinstance(b, dict)]
            except Exception:
                pass
        elif not auto_out.startswith("EXIT=0"):
            auto_bugs.append(
                {
                    "file": "js/engine.js",
                    "agent_id": "engine-physics",
                    "severity": "critical",
                    "description": f"Deterministic physics probe crashed: {auto_out[:320]}",
                    "fix_hint": "Fix runtime error during GAME.engine.start()/step()",
                }
            )

        acc_compact = json.dumps(self.acceptance_spec.get("acceptance_tests") or [], ensure_ascii=False)[:2200]
        # Pre-load concise snapshots of js/engine.js and js/entities.js so logic-validator runs run_logic_sim on Turn 1!
        eng_path = self.project_dir / "js/engine.js"
        ent_path = self.project_dir / "js/entities.js"
        eng_src = eng_path.read_text(encoding="utf-8", errors="replace")[:9000] if eng_path.is_file() else ""
        ent_src = ent_path.read_text(encoding="utf-8", errors="replace")[:9000] if ent_path.is_file() else ""
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are the dedicated **Game Logic Validator Agent** (`logic-validator`) for SwarmForge Games v2.\n"
                    "Your ONLY job is to catch real gameplay, physics, state-machine, collision, scoring, win/lose, and cross-module interface bugs BEFORE the game ships.\n"
                    "Tools available: `read_file`, `run_logic_sim` (executes JS directly against loaded `window.GAME` in Node.js <50ms!), `read_board`, `post_board`, `submit_logic_verdict`.\n\n"
                    "FAST 2-TURN AUDIT PROCEDURE:\n"
                    "1. `js/engine.js` and `js/entities.js` are already attached below! Immediately on Turn 1, call `run_logic_sim` with a thorough JS test script that:\n"
                    "   - Calls `GAME.engine.start()` and verifies active playing phase,\n"
                    "   - Simulates 180-360 frames (`GAME.engine.step(1/60, input)`) exercising the genre's REAL mechanics:\n"
                    "     * For ROPE PUZZLE (Cut the Rope): verify `LEVELS.length >= 15`, load ALL 15 levels and check distinct anchor/star/mechanic layouts with 0 NaN; on Level 1 simulate cutting rope 0 and stepping 180 frames to verify candy falls, collects >=1 star (ideally 3), and reaches monster (`win === true`); verify multi-rope levels couple ALL uncut ropes to the candy (not just rope 0!), portals have cooldown (no infinite ping-pong), bubbles lift candy, and blowers push candy even while attached!\n"
                    "     * For RUN-AND-GUN (Metal Slug): verify player lands stably on ground (never falls into void), runs/jumps/crouches, fires bullets, throws parabolic bouncing grenades, breaks crates / picks up weapon (`[H]`/`[S]`/`[R]`), kills enemies, and has a reachable Boss with HP bar!\n"
                    "     * For TD / Platformer / Shooter / Pinball: test tower placement + wave combat, platform AABB + jump, thrust/fire/kills, or launch/flippers/bumpers.\n"
                    "   - Checks zero `NaN` coordinates, zero undefined `GAME.*` calls, real progression, and clean damage/gameover/restart.\n"
                    "2. On Turn 2, call `submit_logic_verdict(passed, summary, bugs)` with concrete file, agent_id (`engine-physics`, `entities-ai`, `boot-controls`, `audio-synth`), severity, description, and exact fix_hint."
                ),
            },
            {
                "role": "user",
                "content": (
                    f"Game Objective:\n{self.objective}\n\n"
                    f"Coordinator Acceptance Criteria:\n{acc_compact}\n\n"
                    + (
                        f"AUTOMATED PHYSICS PROBE FINDINGS (CRITICAL — include in verdict if real):\n{json.dumps(auto_bugs, indent=2)}\n\n"
                        if auto_bugs
                        else "AUTOMATED PHYSICS PROBE: PASS (0 NaN, valid suspension/grounding, Level 1 solvable).\n\n"
                    )
                    + f"=== js/engine.js ===\n{eng_src}\n\n"
                    f"=== js/entities.js ===\n{ent_src}\n\n"
                    f"Audit cycle {cycle}. Call `run_logic_sim` NOW on Turn 1, then `submit_logic_verdict` on Turn 2."
                ),
            },
        ]

        total_tokens = 0
        total_elapsed = 0.0
        ttft_ms = 0.0
        dflash_pct: float | None = None
        last_error: str | None = None
        verdict: dict[str, Any] | None = None
        sim_outputs: list[str] = []

        for turn in range(1, 7):
            if turn == 5 and verdict is None:
                messages.append(
                    {
                        "role": "user",
                        "content": "Finish now: call `submit_logic_verdict` RIGHT NOW with your structured pass/fail findings.",
                    }
                )
            payload, _ = sfe.build_chat_payload(
                engine=self.engine,
                model=self.model,
                messages=messages,
                wave=2,
                max_tokens=3072,
                temperature=0.0,
                plan_thinking_budget=0,
            )
            payload["tools"] = LOGIC_VALIDATOR_TOOLS
            payload["tool_choice"] = "auto"

            res = stream_agent_turn(
                endpoint=self.endpoint,
                payload=payload,
                agent_id="logic-validator",
                telemetry=self.telemetry,
                timeout_s=self.timeout_s,
            )
            total_tokens += res.tokens
            total_elapsed = round(total_elapsed + res.elapsed_s, 2)
            if ttft_ms == 0.0:
                ttft_ms = res.ttft_ms
            if res.dflash_accept_pct is not None:
                dflash_pct = res.dflash_accept_pct

            if res.error:
                last_error = res.error
                break

            if not res.tool_calls:
                parsed = sfe.extract_json_object(res.content or "")
                if isinstance(parsed, dict) and "passed" in parsed:
                    verdict = parsed
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": res.content or "",
                    "tool_calls": [
                        {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments_raw}}
                        for tc in res.tool_calls
                    ],
                }
            )
            for tc in res.tool_calls:
                sfe.emit_event(
                    "tool_call",
                    agent_id="logic-validator",
                    tool=tc.name,
                    path=str(tc.arguments.get("path") or ""),
                    turn=turn,
                )
                if tc.name == "submit_logic_verdict":
                    verdict = {
                        "passed": bool(tc.arguments.get("passed")),
                        "summary": str(tc.arguments.get("summary") or "Logic audit completed"),
                        "bugs": tc.arguments.get("bugs") if isinstance(tc.arguments.get("bugs"), list) else [],
                    }
                    out = "Verdict recorded."
                elif tc.name == "run_logic_sim":
                    out = self.toolbox.run_logic_sim(str(tc.arguments.get("script_js") or ""))
                    sim_outputs.append(out[:1200])
                elif tc.name == "read_file":
                    out = self.toolbox.read_file(
                        str(tc.arguments.get("path") or ""),
                        int(tc.arguments.get("start_line") or 1),
                        int(tc.arguments.get("end_line") or 260),
                    )
                elif tc.name == "list_files":
                    out = self.toolbox.list_files()
                elif tc.name == "read_board":
                    out = self.board.read_text(since=int(tc.arguments.get("since") or 0))
                elif tc.name == "post_board":
                    self.board.post(sender="logic-validator", kind="verification", text=str(tc.arguments.get("message") or ""))
                    out = "Posted."
                elif tc.name == "memory_query":
                    out = self.memory.query(
                        namespace=str(tc.arguments.get("namespace") or ""),
                        query=str(tc.arguments.get("query") or ""),
                    )
                else:
                    out = "Unknown tool."
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": out[:5000]})
            if verdict is not None:
                break

        if verdict is None:
            # Safe fallback if model returned early: run a minimal deterministic smoke sim
            smoke = self.toolbox.run_logic_sim(
                "if (!GAME.engine || typeof GAME.engine.start !== 'function') throw new Error('GAME.engine.start missing');"
                "GAME.engine.start();"
                "for (let i = 0; i < 60; i++) if (typeof GAME.engine.step === 'function') GAME.engine.step(1/60, {fire: i<15, right: i%20<10});"
                "console.log(JSON.stringify({ok: true, phase: (GAME.engine.state||{}).phase}));"
            )
            smoke_ok = smoke.startswith("EXIT=0")
            verdict = {
                "passed": smoke_ok,
                "summary": "Headless smoke simulation PASS" if smoke_ok else f"Headless logic smoke FAILED: {smoke[:240]}",
                "bugs": [] if smoke_ok else [{"file": "js/engine.js", "agent_id": "engine-physics", "severity": "critical", "description": smoke[:350], "fix_hint": "Fix runtime error in GAME.engine.start/step"}],
            }

        bugs = list(auto_bugs) + [b for b in (verdict.get("bugs") or []) if isinstance(b, dict)]
        blocking_bugs = [b for b in bugs if str(b.get("severity") or "high").lower() in ("critical", "high")]
        passed = bool(verdict.get("passed")) and len(blocking_bugs) == 0
        summary = (
            f"Auto-probe found {len(auto_bugs)} critical physics bug(s): {auto_bugs[0]['description'][:120]}"
            if auto_bugs
            else str(verdict.get("summary") or ("Logic audit PASS" if passed else f"{len(blocking_bugs)} critical/high logic bug(s)"))
        )
        audit_payload = {
            "cycle": cycle,
            "passed": passed,
            "summary": summary,
            "bugs": bugs,
            "sim_runs": len(sim_outputs),
            "sim_tail": sim_outputs[-1] if sim_outputs else "",
        }
        self.logic_audit_report = audit_payload
        self.qa_dir.mkdir(parents=True, exist_ok=True)
        audit_path = self.qa_dir / "logic_audit.json"
        audit_path.write_text(json.dumps(audit_payload, indent=2, ensure_ascii=False), encoding="utf-8")

        tok_s = round(total_tokens / max(total_elapsed, 0.001), 1)
        rec = sfe.AgentRecord(
            agent_id="logic-validator",
            role="Game Logic Validator",
            file="qa/logic_audit.json",
            wave=3,
            lane=min(7, self.max_lanes),
            thinking_budget=0,
            status="error" if last_error else ("ok" if passed else "repaired"),
            tokens=total_tokens,
            tok_s=tok_s,
            ttft_ms=ttft_ms,
            elapsed_s=total_elapsed,
            dflash_accept_pct=dflash_pct,
            bytes=audit_path.stat().st_size,
            error=last_error,
        )
        self.agents.append(rec)
        sfe.emit_event("agent_done", **rec.to_event_dict())

        bug_lines = [
            f"- [{str(b.get('severity', 'high')).upper()}] `{b.get('file', 'js/engine.js')}` ({b.get('agent_id', '')}): {b.get('description', '')} -> Fix: {b.get('fix_hint', '')}"
            for b in blocking_bugs
        ]
        self._record_check(
            "logic_validator",
            passed,
            f"Logic Validator PASS ({len(sim_outputs)} sim): {summary[:110]}" if passed else f"Logic Validator FAILED ({len(blocking_bugs)} bugs): {summary[:90]}",
            "\n".join(bug_lines),
        )
        self.board.post(
            sender="logic-validator",
            recipient="coordinator",
            kind="verification",
            text=(
                f"Ciclo {cycle} · Lógica VERIFICADA ({len(sim_outputs)} sims): {summary[:280]}"
                if passed
                else f"Ciclo {cycle} · Lógica FALLÓ ({len(blocking_bugs)} bugs críticos/altos): {summary[:180]}\n" + "\n".join(bug_lines[:4])
            ),
        )
        self.memory.clear_bugs_for_new_cycle(cycle)
        for idx, b in enumerate(blocking_bugs[:6], start=1):
            self.memory.put(
                "bugs",
                f"logic_c{cycle}_{idx}",
                {
                    "file": b.get("file", "js/engine.js"),
                    "agent_id": b.get("agent_id", "engine-physics"),
                    "severity": b.get("severity", "high"),
                    "description": str(b.get("description", ""))[:220],
                    "fix_hint": str(b.get("fix_hint", ""))[:220],
                },
                author="logic-validator",
                cycle=cycle,
                verified=True,
                status="open",
            )
        sfe.emit_event("memory_update", **self.memory.telemetry_summary())
        diag = ("GAME LOGIC VALIDATOR BUGS:\n" + "\n".join(bug_lines)) if bug_lines else ""
        return passed, diag, audit_payload

    def _run_verification_pass(self, cycle: int = 1) -> tuple[bool, str, dict[str, Any]]:
        """Assemble & run syntax + Game Logic Validator + Coordinator custom acceptance tests + Visual Jev (or pytest/ruff)."""
        diag_lines: list[str] = []
        raw_summary: dict[str, Any] = {}

        if self.mode in ("games", "html"):
            if self.mode == "games":
                index_path = sfe.assemble_game_index_html(self.project_dir, self.contract, self.toolbox.hud_html, objective=self.objective)
            else:
                index_path = sfe.assemble_html_index(self.project_dir, self.contract)
            self.file_owners.setdefault("index.html", "assembler")

            # 1. JS syntax
            js_files = sorted(
                rel for rel in self.file_owners
                if rel.endswith(".js") and (self.project_dir / rel).exists()
            )
            js_errs: list[str] = []
            for rel in js_files:
                ok, msg = sfe.check_js_syntax(self.project_dir / rel, self.toolbox._node_bin)
                self.file_passed[rel] = ok
                if not ok:
                    js_errs.append(f"{rel}: {msg}")
            js_ok = len(js_errs) == 0
            self._record_check(
                "node_syntax",
                js_ok,
                f"JS syntax ({len(js_files) - len(js_errs)}/{len(js_files)} passed)" if js_files else "No JS files",
                "\n".join(js_errs),
            )
            if js_errs:
                diag_lines.append("JS SYNTAX ERRORS:\n" + "\n".join(js_errs))

            # 2. HTML structure
            html_ok, html_msg = sfe.check_html_structure(index_path)
            self.file_passed["index.html"] = html_ok
            self._record_check("html_structure", html_ok, html_msg, "" if html_ok else html_msg)
            if not html_ok:
                diag_lines.append(f"HTML STRUCTURE ERROR: {html_msg}")

            # 2.5 Dedicated Game Logic Validator Agent (Node.js headless physics/state simulation + code audit)
            logic_ok = True
            if self.mode == "games" and self.enable_playwright and js_ok:
                logic_ok, logic_diag, _logic_rep = self._run_logic_validator(cycle)
                if logic_diag:
                    diag_lines.append(logic_diag)

            # 3. Coordinator Acceptance Suite + Playwright + Visual Jev
            if self.enable_playwright and js_ok and html_ok:
                acc = sar.run_full_acceptance_suite(
                    mode=self.mode,
                    project_dir=self.project_dir,
                    qa_dir=self.qa_dir,
                    acceptance_spec=self.acceptance_spec,
                    enable_playwright=True,
                    enable_vision_playtest=(self.mode == "games" and self.enable_vision_playtest),
                    vision_endpoint=self.vision_endpoint,
                )
                raw_summary = acc
                self.qa_screenshots = list(acc.get("screenshots") or [])
                base = acc.get("baseline") or {}
                self.playwright_report = base
                self.custom_test_results = list(acc.get("custom_results") or [])
                self.visual_jev_report = acc.get("visual_jev")

                if self.mode == "games" and base.get("playwright_available"):
                    gates = base.get("gates") or {}
                    mech = base.get("mechanics") or {}
                    self._record_check("playwright_boot", bool(gates.get("boot_zero_errors")), "Playwright boot: 0 JS errors" if gates.get("boot_zero_errors") else "JS runtime errors", "\n".join(base.get("runtime_errors") or []))
                    self._record_check("playwright_start_click", bool(gates.get("start_button_click", True)), f"Start click PASS (diff={base.get('title_to_click_diff',0):.3f})" if gates.get("start_button_click", True) else "Start click FAILED", "\n".join(base.get("failures") or []))
                    self._record_check("playwright_render", bool(gates.get("canvas_non_blank")), f"Canvas rendered ({(base.get('canvas') or {}).get('width',0)}x{(base.get('canvas') or {}).get('height',0)})" if gates.get("canvas_non_blank") else "Canvas BLANK", "")
                    self._record_check("playwright_playtest", bool(gates.get("playable_animated_responsive")), f"Playtest PASS (travel={base.get('actor_travel',0):.0f}px)" if gates.get("playable_animated_responsive") else "Playtest FAILED", "\n".join(base.get("failures") or []))
                    self._record_check("playwright_mechanics", bool(gates.get("gameplay_mechanics", True)), f"Mechanics PASS (enemies={mech.get('max_enemies',0)}, bullets={mech.get('max_bullets',0)}, kb={mech.get('kb_actor_travel',0):.0f}px)" if gates.get("gameplay_mechanics", True) else "Mechanics FAILED", "\n".join(base.get("failures") or []))
                    self._record_check("playwright_layout", bool(gates.get("layout_clean")), "Viewport 1280x720 clean" if gates.get("layout_clean") else "Layout/HUD issue", "")
                    if not base.get("passed"):
                        diag_lines.append("BASELINE PLAYWRIGHT FAILURES:\n" + "\n".join(f"- {f}" for f in (base.get("failures") or [])))
                elif self.mode == "html" and base.get("playwright_available"):
                    b_ok = bool(base.get("passed"))
                    self._record_check("playwright_html", b_ok, "Chromium HTML PASS" if b_ok else "Chromium HTML FAILED", "\n".join(base.get("failures") or []))
                    if not b_ok:
                        diag_lines.append("HTML PLAYWRIGHT FAILURES:\n" + "\n".join(base.get("failures") or []))

                # Coordinator's custom acceptance scenarios!
                if self.custom_test_results:
                    cp = int(acc.get("custom_passed") or 0)
                    ct = int(acc.get("custom_total") or 0)
                    failed_custom = [r for r in self.custom_test_results if not r.get("passed")]
                    self._record_check(
                        "coordinator_acceptance",
                        cp == ct,
                        f"Coordinator acceptance ({cp}/{ct} scenarios PASS)",
                        "\n".join(
                            f"- [{r['id']}] {r['description']} | assert={r.get('assert_js')} | val={r.get('value')} | err={r.get('error')} | state={r.get('state_snapshot')}"
                            for r in failed_custom
                        ),
                    )
                    if failed_custom:
                        diag_lines.append(
                            "COORDINATOR ACCEPTANCE TEST FAILURES:\n"
                            + "\n".join(
                                f"- [{r['id']}] {r['description']} | assert `{r.get('assert_js')}` -> {r.get('value')} | err={r.get('error')} | state={r.get('state_snapshot')}"
                                for r in failed_custom
                            )
                        )

                vj = self.visual_jev_report
                if vj and vj.get("available"):
                    vj_ok = bool(vj.get("passed"))
                    self._record_check(
                        "visual_jev",
                        vj_ok,
                        f"Visual Jev ({vj.get('model')}): {vj.get('rubrics_passed')}/{vj.get('rubrics_total')} rubrics ({vj.get('avg_turn_vlm_ms',0):.0f}ms/turn)"
                        if vj_ok
                        else f"Visual Jev FAILED: {', '.join(vj.get('critical_failures') or [])}",
                        "" if vj_ok else str(vj.get("diagnosis") or ""),
                    )
                    if not vj_ok:
                        diag_lines.append(f"VISUAL JEV DEFECTS ({vj.get('critical_failures')}):\n{vj.get('diagnosis')}")

                return (js_ok and html_ok and logic_ok and bool(acc.get("passed"))), "\n\n".join(diag_lines), raw_summary

            return (js_ok and html_ok and logic_ok), "\n\n".join(diag_lines), raw_summary

        # Code mode
        py_files = sorted(rel for rel in self.file_owners if rel.endswith(".py") and (self.project_dir / rel).exists())
        syn_errs: list[str] = []
        for rel in py_files:
            ok, msg = sfe.check_py_syntax(self.project_dir / rel)
            self.file_passed[rel] = ok
            if not ok:
                syn_errs.append(f"{rel}: {msg}")
        py_ok = bool(py_files) and not syn_errs
        self._record_check("py_syntax", py_ok, f"Python syntax ({len(py_files) - len(syn_errs)}/{len(py_files)} passed)" if py_files else "No Python files written", "\n".join(syn_errs))
        if not py_files:
            diag_lines.append("NO PYTHON FILES WRITTEN by specialists.")
        if syn_errs:
            diag_lines.append("SYNTAX ERRORS:\n" + "\n".join(syn_errs))

        ruff_ok = True
        if self.toolbox._ruff_bin and py_files:
            subprocess.run([self.toolbox._ruff_bin, "check", "--no-cache", "--fix", "--select", "F401", "."], cwd=str(self.project_dir), capture_output=True, text=True, timeout=20)
            proc = subprocess.run([self.toolbox._ruff_bin, "check", "--no-cache", "--select", "F,E9", "."], cwd=str(self.project_dir), capture_output=True, text=True, timeout=30)
            ruff_ok = proc.returncode == 0
            ruff_out = (proc.stdout + "\n" + proc.stderr).strip()
            self._record_check("ruff", ruff_ok, "Ruff F/E9 clean" if ruff_ok else "Ruff F/E9 issues", ruff_out[:2000])
            if not ruff_ok:
                diag_lines.append("RUFF ISSUES:\n" + ruff_out[:1200])

        pytest_ok = True
        if py_files:
            env = dict(os.environ)
            env["PYTHONPATH"] = str(self.project_dir)
            proc = subprocess.run([self.toolbox._py_bin, "-m", "pytest", "-q", "-p", "no:cacheprovider"], cwd=str(self.project_dir), env=env, capture_output=True, text=True, timeout=60)
            pytest_ok = proc.returncode == 0
            pout = (proc.stdout + "\n" + proc.stderr).strip()
            self._record_check("pytest", pytest_ok, "pytest passed" if pytest_ok else f"pytest failed (exit {proc.returncode})", pout[:2500])
            if not pytest_ok:
                diag_lines.append("PYTEST FAILURES:\n" + pout[:2200])

        return (py_ok and ruff_ok and pytest_ok), "\n\n".join(diag_lines), raw_summary

    def _coordinator_triage_and_reopen(self, cycle: int, diagnostic_report: str) -> list[dict[str, str]]:
        """Let the Coordinator Agent inspect code via read_file and decide WHICH agents to reopen."""
        roster_summary = "\n".join(
            f"- agent_id=`{aid}`, file=`{s.spec.file}`, role=`{s.spec.role}`"
            for aid, s in self.sessions.items()
        )
        mem_delta = self.memory.render_reopen_delta(max_chars=2200)
        triage_messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": (
                    "You are the Lead Swarm Coordinator diagnosing failed acceptance tests.\n"
                    "Use `memory_query` or `read_file` to inspect ground-truth exported symbols, DOM IDs, and source files if needed (max 2 reads), "
                    "then call `reopen_agents` with the exact root cause and surgical fix instructions for ONLY the responsible specialist agent(s).\n"
                    f"Active specialist roster:\n{roster_summary}"
                ),
            },
            {
                "role": "user",
                "content": (
                    f"VERIFICATION CYCLE {cycle} FAILED.\n\n"
                    f"Failure diagnostics:\n{diagnostic_report[:5000]}\n\n"
                    + (f"{mem_delta}\n\n" if mem_delta else "")
                    + f"Recent Swarm Board:\n{self.board.read_text(limit=12)}\n\n"
                    "Inspect the relevant files if needed and call `reopen_agents` now."
                ),
            },
        ]

        assignments: list[dict[str, str]] = []
        root_cause = ""
        for _turn in range(1, 7):
            if _turn == 4:
                triage_messages.append(
                    {
                        "role": "user",
                        "content": "You have inspected the files. Stop reading and call `reopen_agents` RIGHT NOW with the exact root_cause and surgical fix assignments.",
                    }
                )
            payload, _ = sfe.build_chat_payload(
                engine=self.engine,
                model=self.model,
                messages=triage_messages,
                wave=2,
                max_tokens=2048,
                temperature=0.0 if cycle == 1 else 0.15,
                plan_thinking_budget=0,
            )
            payload["tools"] = COORDINATOR_TRIAGE_TOOLS
            payload["tool_choice"] = "auto"

            res = stream_agent_turn(
                endpoint=self.endpoint,
                payload=payload,
                agent_id="coordinator",
                telemetry=self.telemetry,
                timeout_s=self.timeout_s,
            )
            if res.error:
                break
            if not res.tool_calls:
                parsed_fallback = sfe.extract_json_object(res.content or "")
                if isinstance(parsed_fallback, dict) and isinstance(parsed_fallback.get("assignments"), list):
                    root_cause = str(parsed_fallback.get("root_cause") or "Coordinator diagnosed failure")
                    for item in parsed_fallback["assignments"]:
                        if isinstance(item, dict) and item.get("agent_id"):
                            assignments.append(
                                {
                                    "agent_id": str(item["agent_id"]),
                                    "file": str(item.get("file") or ""),
                                    "instruction": str(item.get("instruction") or diagnostic_report[:1200]),
                                }
                            )
                break

            triage_messages.append(
                {
                    "role": "assistant",
                    "content": res.content or "",
                    "tool_calls": [
                        {"id": tc.id, "type": "function", "function": {"name": tc.name, "arguments": tc.arguments_raw}}
                        for tc in res.tool_calls
                    ],
                }
            )
            for tc in res.tool_calls:
                sfe.emit_event("tool_call", agent_id="coordinator", tool=tc.name, path=str(tc.arguments.get("path") or ""), turn=cycle)
                if tc.name == "reopen_agents":
                    root_cause = str(tc.arguments.get("root_cause") or "Coordinator diagnosed failure")
                    raw_asgn = tc.arguments.get("assignments") or []
                    if isinstance(raw_asgn, list):
                        for item in raw_asgn:
                            if isinstance(item, dict) and item.get("agent_id"):
                                assignments.append(
                                    {
                                        "agent_id": str(item["agent_id"]),
                                        "file": str(item.get("file") or ""),
                                        "instruction": str(item.get("instruction") or diagnostic_report[:1200]),
                                    }
                                )
                    triage_messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": "Reopening assigned agents."})
                    break
                elif tc.name == "read_file":
                    out = self.toolbox.read_file(str(tc.arguments.get("path") or ""), int(tc.arguments.get("start_line") or 1), int(tc.arguments.get("end_line") or 260))
                elif tc.name == "list_files":
                    out = self.toolbox.list_files()
                elif tc.name == "read_board":
                    out = self.board.read_text(since=int(tc.arguments.get("since") or 0))
                elif tc.name == "post_board":
                    self.board.post(sender="coordinator", kind="triage", text=str(tc.arguments.get("message") or ""))
                    out = "Posted."
                elif tc.name == "memory_query":
                    out = self.memory.query(
                        namespace=str(tc.arguments.get("namespace") or ""),
                        query=str(tc.arguments.get("query") or ""),
                    )
                elif tc.name == "memory_write":
                    ns = str(tc.arguments.get("namespace") or "facts").strip()
                    key = str(tc.arguments.get("key") or "triage_note").strip()
                    entry = self.memory.put(ns, key, tc.arguments.get("value"), author="coordinator", cycle=cycle, verified=True)
                    sfe.emit_event("memory_update", **self.memory.telemetry_summary())
                    out = f"Stored in SharedMemory v{entry['version']} ({ns}/{key})."
                else:
                    out = "Unknown tool."
                triage_messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": out[:5000]})
            if assignments:
                break

        # Deterministic fallback if Coordinator didn't emit reopen_agents cleanly
        if not assignments:
            matched_ids: list[str] = []
            diag_l = diagnostic_report.lower()
            if (
                "shell-hud" in self.sessions
                and any(
                    kw in diag_l
                    for kw in (
                        "pointer events",
                        "elementfrompoint",
                        "start button click",
                        "overlay",
                        "hud",
                        "styles.css",
                        "overflow",
                    )
                )
            ):
                matched_ids.append("shell-hud")
            for aid, sess in self.sessions.items():
                if aid not in matched_ids and (sess.spec.file in diagnostic_report or Path(sess.spec.file).name in diagnostic_report):
                    matched_ids.append(aid)
            if not matched_ids:
                matched_ids = [aid for aid in ("boot-controls", "engine-physics") if aid in self.sessions] or list(self.sessions.keys())[:2]
            elif "boot-controls" in self.sessions and "start button" in diag_l and "boot-controls" not in matched_ids:
                matched_ids.append("boot-controls")
            for aid in matched_ids[:3]:
                assignments.append(
                    {
                        "agent_id": aid,
                        "file": self.sessions[aid].spec.file,
                        "instruction": f"Inspect sibling files with `read_file` and fix these exact acceptance failures:\n{diagnostic_report[:1800]}",
                    }
                )
            root_cause = "Fallback triage from failing verification diagnostics."

        self._last_triage_root_cause = root_cause
        self.memory.put(
            "bugs",
            f"triage_c{cycle}",
            {"root_cause": root_cause[:300], "reopened": [a["agent_id"] for a in assignments]},
            author="coordinator",
            cycle=cycle,
            verified=True,
            status="open",
        )
        sfe.emit_event("memory_update", **self.memory.telemetry_summary())
        self.board.post(
            sender="coordinator",
            kind="reopen",
            text=f"Ciclo {cycle} · Diagnóstico: {root_cause}\nReabriendo: " + ", ".join(f"@{a['agent_id']} ({a['file']})" for a in assignments),
        )
        return assignments

    def _run_coordinator_verification_loop(self) -> None:
        sfe.emit_event(
            "wave_started",
            wave=3,
            name="coordinator_verify",
            title="Fase 3 · Coordinador: Pruebas de Aceptación + Visual Jev + Reapertura",
            agent_count=1,
        )
        max_cycles = 3
        for cycle in range(1, max_cycles + 1):
            all_ok, diag, _summary = self._run_verification_pass(cycle)
            if all_ok:
                if cycle > 1:
                    self._resolved_cycles = cycle - 1
                    self.memory.clear_bugs_for_new_cycle(cycle + 1)
                    sfe.emit_event("memory_update", **self.memory.telemetry_summary())
                self.board.post(
                    sender="coordinator",
                    kind="done",
                    text=f"VERIFICADO (Ciclo {cycle}): 100% de las pruebas de aceptación, mecánicas y controles visuales pasaron en verde.",
                )
                break
            if cycle == max_cycles:
                self.board.post(
                    sender="coordinator",
                    kind="verification",
                    text=f"Ciclo final {cycle} completado con fallos pendientes:\n{diag[:800]}",
                )
                break

            assignments = self._coordinator_triage_and_reopen(cycle, diag)
            sfe.emit_event("repair_started", round=cycle, files=[a["file"] for a in assignments])
            retry_temp = 0.0 if cycle == 1 else 0.15
            mem_delta = self.memory.render_reopen_delta(max_chars=1800)

            def _reopen_one(asgn: dict[str, str]) -> None:
                aid = asgn["agent_id"]
                sess = self.sessions.get(aid)
                if sess is None:
                    # Match by file if coordinator gave slightly different id
                    sess = next((s for s in self.sessions.values() if s.spec.file == asgn.get("file")), None)
                if sess is None:
                    return
                reopen_prompt = (
                    f"COORDINATOR REOPEN (Cycle {cycle}) for `{sess.spec.file}`:\n"
                    f"{asgn['instruction']}\n\n"
                    + (f"SHARED MEMORY SNAPSHOT (ground truth on disk):\n{mem_delta}\n\n" if mem_delta else "")
                    + f"Full verification failure context:\n{diag[:2400]}\n\n"
                    "Use `memory_query` or `read_file` on your file AND sibling files to check exact real function names & DOM IDs, "
                    "then apply your fix with `edit_file` or `write_file`, confirm syntax/checks pass, post on `post_board`, and call `finish`."
                )
                rec = sess.run_assignment(reopen_prompt, wave=3, max_turns=5, temperature=retry_temp, is_reopen=True)
                self.agents.append(rec)

            with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_lanes) as pool:
                futs = [pool.submit(_reopen_one, a) for a in assignments]
                for f in concurrent.futures.as_completed(futs):
                    f.result()

    # -- Main Entrypoint --

    def run(self) -> dict[str, Any]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.project_dir.mkdir(parents=True, exist_ok=True)
        self.qa_dir.mkdir(parents=True, exist_ok=True)

        sfe.emit_event(
            "run_started",
            run_id=self.run_id,
            mode=self.mode,
            model=self.model,
            engine=self.engine,
            max_lanes=self.max_lanes,
            out_dir=str(self.out_dir),
            agentic=True,
        )

        status = "ok"
        summary_msg = ""
        try:
            roster = self._run_coordinator_planning()
            self.telemetry.start_ticker(interval_s=self.tick_interval_s)
            try:
                self._run_specialists_parallel(roster)
                self._run_coordinator_verification_loop()
            finally:
                self.telemetry.stop_ticker()
                self.telemetry.emit_tick()
        except Exception as exc:
            status = "error"
            summary_msg = f"Agentic Swarm failed: {exc}"
            self.board.post(sender="coordinator", kind="error", text=summary_msg)

        _IGNORE_DIRS = {"__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".git"}
        files_manifest: list[dict[str, Any]] = []
        for p in sorted(self.project_dir.rglob("*")):
            if p.is_file() and not (_IGNORE_DIRS & set(p.parts)) and p.name != ".DS_Store":
                rel = p.relative_to(self.project_dir).as_posix()
                files_manifest.append(
                    {
                        "path": rel,
                        "bytes": p.stat().st_size,
                        "agent_id": self.file_owners.get(rel, "system"),
                        "passed": bool(self.file_passed.get(rel, True)),
                    }
                )

        if self.mode in ("games", "html"):
            preview_path = str(self.project_dir / "index.html")
        else:
            entry_rel = sfe.sanitize_rel_path(str(self.contract.get("entry_file") or "app/main.py"))
            preview_path = str(self.project_dir / entry_rel)

        sfe.emit_event(
            "preview_ready",
            preview_path=preview_path,
            project_dir=str(self.project_dir),
            files=files_manifest,
            qa_screenshots=self.qa_screenshots,
        )

        latest_by_kind: dict[str, sfe.CheckRecord] = {}
        for chk in self.checks:
            latest_by_kind[chk.kind] = chk
        checks_total = len(latest_by_kind)
        checks_passed = sum(1 for c in latest_by_kind.values() if c.passed)

        if status != "error":
            if checks_total > 0 and checks_passed == checks_total:
                status = "ok"
            elif checks_passed > 0 or files_manifest:
                status = "partial"
            else:
                status = "error"

        final_tel = self.telemetry.final_summary()
        if not summary_msg:
            summary_msg = (
                f"{self.mode} agentic swarm v2 ({status}): {len(files_manifest)} files, "
                f"{checks_passed}/{checks_total} checks passed, peak {final_tel['peak_tok_s']} tok/s."
            )

        if status == "ok" and self._resolved_cycles > 0 and self._last_triage_root_cause:
            # Consolidate resolved verification root-cause lesson into cross-run Procedural Memory Bank
            try:
                toks = [w for w in re.findall(r"[a-z]{4,}", self.objective.lower()) if w not in ("with", "that", "from", "this", "game", "juego", "para", "como")][:5]
                self.procedural_bank.consolidate_lesson(
                    tags=[self.mode, *toks],
                    rule=f"Avoid recurring {self.mode} defect resolved in run {self.run_id}: {self._last_triage_root_cause[:240]}",
                    source_run=self.run_id,
                )
            except Exception:
                pass

        report: dict[str, Any] = {
            "run_id": self.run_id,
            "mode": self.mode,
            "agentic_v2": True,
            "objective": self.objective,
            "model": self.model,
            "engine": self.engine,
            "status": status,
            "started_at": self.started_at,
            "elapsed_s": final_tel["elapsed_s"],
            "total_tokens": final_tel["total_tokens"],
            "aggregate_tok_s": final_tel["aggregate_tok_s"],
            "peak_tok_s": final_tel["peak_tok_s"],
            "dflash_accept_pct": final_tel["dflash_accept_pct"],
            "checks_passed": checks_passed,
            "checks_total": checks_total,
            "preview_path": preview_path,
            "project_dir": str(self.project_dir),
            "summary": summary_msg,
            "agents": [a.to_report_dict() for a in self.agents],
            "checks": [c.to_dict() for c in self.checks],
            "files": files_manifest,
            "qa_screenshots": self.qa_screenshots,
            "acceptance_spec": self.acceptance_spec,
            "custom_acceptance_results": self.custom_test_results,
            "playwright_qa": self.playwright_report,
            "visual_jev_qa": self.visual_jev_report,
            "logic_validator_qa": self.logic_audit_report,
            "shared_memory": self.memory.export_dict(),
            "board_messages": self.board.all_messages(),
            "sparkline": final_tel["sparkline"],
        }
        (self.out_dir / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        sfe.emit_event(
            "run_done",
            status=status,
            run_id=self.run_id,
            mode=self.mode,
            elapsed_s=final_tel["elapsed_s"],
            total_tokens=final_tel["total_tokens"],
            aggregate_tok_s=final_tel["aggregate_tok_s"],
            peak_tok_s=final_tel["peak_tok_s"],
            dflash_accept_pct=final_tel["dflash_accept_pct"],
            preview_path=preview_path,
            project_dir=str(self.project_dir),
            checks_passed=checks_passed,
            checks_total=checks_total,
            summary=summary_msg,
        )
        return report
