"""PHOTON RecGen Hierarchical Context Compactor & Table-5 Parallel Query Diversifier.

Implements two complementary mechanisms inspired by PHOTON (ACL 2026):
1. `RecGenContextCompactor` (PHOTON §2.3.3 Recursive Generation):
   Partitions long agent/tool message histories into fixed-size meta-contexts of
   size `B`, compresses older meta-contexts into compact persistent top-level
   latent summaries (`meta_summaries`) that preserve critical technical facts
   (file paths, symbol names, errors, test results, git hashes, and decisions)
   while discarding verbose raw stdout / file dumps, and retains a strictly
   bounded local active window (`R + C` recent messages). Guarantees strict
   causality and never drops system prompts or the active user goal.
2. Table-5 Perturbed Parallel Query Diversifier (`photon_perturb_prompt`,
   `build_perturbed_variants`, `aggregate_self_consistency`):
   Faithful implementation of PHOTON Table 5 query-perturbation self-consistency
   (`token_insert`, `span_insert` up to 15 tokens, and deterministic
   semantic-preserving `paraphrase` / structural framing fallback) with strict
   protected-span guardrails so fenced code blocks, inline code, JSON schemas,
   exact identifiers, file paths, URLs, and numeric literals are never corrupted.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import json
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Callable, Sequence

# ---------------------------------------------------------------------------
# Pre-compiled linear-time regexes for fast (<5ms) pure-Python fact extraction
# ---------------------------------------------------------------------------

# File extension anchor (literal `.` triggers CPython fast memchr scan; then expand left)
_FILE_EXT_RE = re.compile(
    r"\.(?:py|js|ts|tsx|jsx|json|jsonl|md|txt|sh|yaml|yml|toml|rs|go|swift|c|cpp|h|hpp|html|css|sql|csv|safetensors|pt|pth|npz)\b"
)
_PATH_LEFT_CHARS = frozenset("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_./-~")

# Code definitions (Python / JS / TS / Swift / Rust) and backticked symbols
_DEF_SYMBOL_RE = re.compile(
    r"\b(?:def|class|function|struct|enum|interface)\s+([A-Za-z_][A-Za-z0-9_]{1,63})\b"
)
_BACKTICK_SYMBOL_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_.:-]{1,63})`")
_CAMEL_OR_SNAKE_RE = re.compile(
    r"\b(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]{1,48}|[a-z][a-z0-9]*_[a-z0-9_]{2,48})\b"
)

# Error keyword anchor (no leading `^[^\n]*` backtracking -> O(1) line slice on hit)
_ERROR_KW_RE = re.compile(
    r"(?:Error|Exception|Traceback \(most recent call last\)|FAILED|exit code [1-9]|returncode[=:]\s*[1-9]|ERROR:)"
)

# Pytest / unittest / verification outcomes & concise numeric benchmarks (anchored tokens)
_TEST_KW_RE = re.compile(
    r"(?:\b\d+\s+(?:passed|failed|errors?|skipped)\b"
    r"|\bRan\s+\d+\s+tests?\b"
    r"|ALL TESTS? PASSED"
    r"|(?:PASS|PASSED|FAIL|FAILED)\s*[:\-]"
    r"|smoke\s+(?:pass(?:ed|es)?|ok|verified)"
    r"|(?:tok/s|TPM|kv_bytes|kv_cache_bytes|KV\s*(?:cache|bytes|MB|ratio)|cosine_sim|L_token|L_rec|pass_rate)\s*[:=~]?\s*[-+]?\d)"
)
_ERR_GUARDS = ("Error", "Exception", "Traceback", "FAILED", "exit code", "returncode", "ERROR")
_TEST_GUARDS = ("passed", "failed", "PASSED", "FAILED", "Ran ", "tok/s", "TPM", "kv_bytes", "kv_cache_bytes", "smoke", "cosine_sim", "L_rec", "L_token", "pass_rate", "KV ")

# Git commit hashes & branches (context-anchored to avoid random UUID hex)
_GIT_HASH_RE = re.compile(
    r"(?:commit|HEAD|merged?|cherry-pick|revert)\s+[`'\"]?([0-9a-f]{7,40})[`'\"]?"
    r"|\[[A-Za-z0-9/_.-]{1,40}\s+([0-9a-f]{7,12})\]"
    r"|\b([0-9a-f]{7,12})\.\.([0-9a-f]{7,12})\b"
)
_GIT_BRANCH_RE = re.compile(
    r"(?:swarm|feat|fix)/[A-Za-z0-9/_.-]{2,64}\b"
)

# Decisions / milestones / swarm coordination posts (keyword anchor -> O(1) line slice)
_DECISION_KW_RE = re.compile(
    r"(?:\[done\]|@[a-z0-9][a-z0-9_-]{1,23}\b|\b(?:decided|decision|created|implemented|fixed|verified|merged|completed|resolved|root cause|switched|configured|saved|wrote)\b)"
)

# Fallback path matcher for short command arguments
_FILE_PATH_RE = re.compile(
    r"(?:/|\.{1,2}/)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,10}\b"
)

_MENTION_RE = re.compile(r"@[a-zA-Z0-9][a-zA-Z0-9_-]{0,23}")

# Noisy system/boilerplate paths to deprioritize when ranking paths
_NOISE_PATH_PREFIXES = (
    "/usr/lib/",
    "/usr/share/",
    "/System/",
    "/Library/Frameworks/",
    "/dev/",
)

# Common English words that look like symbols or noise when backticked/matched
_SYMBOL_STOPWORDS = frozenset(
    {
        "true",
        "false",
        "none",
        "null",
        "self",
        "cls",
        "args",
        "kwargs",
        "return",
        "import",
        "from",
        "pass",
        "break",
        "continue",
        "bash",
        "text",
        "json",
        "python",
        "python3",
        "utf",
        "main",
    }
)


def estimate_tokens(text: str) -> int:
    """Fast deterministic token estimator (~4 chars/token floor, whitespace-aware)."""
    if not text:
        return 0
    # Matches standard BPE density on mixed code/prose within ~10% at O(1) cost
    return max(1, (len(text) + 3) // 4)


def _approx_obj_len(obj: Any) -> int:
    if obj is None:
        return 0
    if isinstance(obj, str):
        return len(obj)
    if isinstance(obj, dict):
        return sum(len(str(k)) + _approx_obj_len(v) + 4 for k, v in obj.items())
    if isinstance(obj, (list, tuple)):
        return sum(_approx_obj_len(x) + 2 for x in obj)
    return len(str(obj))


def _message_char_len(msg: dict[str, Any]) -> int:
    """Estimate serialized character footprint of a chat/tool message in O(fields)."""
    total = len(str(msg.get("role") or ""))
    content = msg.get("content")
    if isinstance(content, str):
        total += len(content)
    elif isinstance(content, list):
        for blk in content:
            if isinstance(blk, dict):
                btype = blk.get("type")
                if btype == "text":
                    total += len(str(blk.get("text") or ""))
                elif btype == "thinking":
                    total += len(str(blk.get("thinking") or ""))
                elif btype == "toolCall":
                    total += len(str(blk.get("name") or "")) + _approx_obj_len(blk.get("arguments"))
                else:
                    total += _approx_obj_len(blk)
            else:
                total += len(str(blk))
    elif content is not None:
        total += len(str(content))
    if msg.get("tool_calls"):
        total += _approx_obj_len(msg["tool_calls"])
    if msg.get("name") or msg.get("toolName"):
        total += len(str(msg.get("name") or msg.get("toolName")))
    return total


def _enclosing_line(text: str, pos: int, max_len: int = 150) -> str:
    ls = text.rfind("\n", 0, pos) + 1
    le = text.find("\n", pos)
    if le == -1:
        le = len(text)
    if (le - ls) <= max_len:
        return text[ls:le].strip()
    if (pos - ls) < max_len - 35:
        return text[ls : ls + max_len].strip()
    start = max(ls, pos - 35)
    end = min(le, start + max_len)
    return text[start:end].strip()


def _fast_extract_paths(text: str, limit: int = 32) -> list[str]:
    if "." not in text:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for m in _FILE_EXT_RE.finditer(text):
        end = m.end()
        start = m.start()
        while start > 0 and text[start - 1] in _PATH_LEFT_CHARS:
            start -= 1
        raw = text[start:end].lstrip(".")
        if not raw or raw.startswith(".") or raw.isdigit():
            continue
        np = _normalize_path(raw)
        if np and np not in seen and not np.startswith(_NOISE_PATH_PREFIXES):
            seen.add(np)
            out.append(np)
            if len(out) >= limit:
                break
    return out


def _dedupe_keep_order(items: Sequence[str], limit: int) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        clean = item.strip()
        if not clean or clean in seen:
            continue
        seen.add(clean)
        out.append(clean)
        if len(out) >= limit:
            break
    return out


def _normalize_path(raw: str) -> str:
    p = raw.strip().strip("`'\"(),;:[]{}<>")
    # Collapse verbose worktree/workspace prefixes while retaining project-relative path
    for marker in (
        "/.swarm_worktrees/",
        "/workspace/",
        "/ApexSwarm/",
        "/engine/",
    ):
        idx = p.find(marker)
        if idx != -1:
            tail = p[idx + len(marker) :]
            if marker == "/.swarm_worktrees/":
                parts = tail.split("/", 1)
                if len(parts) == 2 and parts[1]:
                    return parts[1]
            elif tail:
                return tail
    return p


def _extract_tool_actions(msg: dict[str, Any]) -> tuple[list[str], list[str], list[str]]:
    """Return (tool_names, action_summaries, arg_paths) from assistant/tool messages."""
    tools: list[str] = []
    actions: list[str] = []
    paths: list[str] = []

    # OpenAI tool_calls style
    tcs = msg.get("tool_calls")
    if isinstance(tcs, list):
        for tc in tcs:
            if not isinstance(tc, dict):
                continue
            fn = tc.get("function") if isinstance(tc.get("function"), dict) else tc
            tname = str(fn.get("name") or "").strip()
            if not tname:
                continue
            tools.append(tname)
            raw_args = fn.get("arguments")
            arg_obj: dict[str, Any] = {}
            if isinstance(raw_args, dict):
                arg_obj = raw_args
            elif isinstance(raw_args, str) and raw_args.strip().startswith("{"):
                try:
                    parsed = json.loads(raw_args)
                    if isinstance(parsed, dict):
                        arg_obj = parsed
                except Exception:
                    pass
            _collect_tool_arg_hints(tname, arg_obj, actions, paths)

    # OMP / Anthropic content-block toolCall style
    content = msg.get("content")
    if isinstance(content, list):
        for blk in content:
            if not isinstance(blk, dict) or blk.get("type") != "toolCall":
                continue
            tname = str(blk.get("name") or "").strip()
            if not tname:
                continue
            tools.append(tname)
            arg_obj = blk.get("arguments") if isinstance(blk.get("arguments"), dict) else {}
            _collect_tool_arg_hints(tname, arg_obj, actions, paths)

    # toolResult / tool role metadata
    tname_direct = str(msg.get("toolName") or msg.get("name") or "").strip()
    if tname_direct:
        tools.append(tname_direct)

    return tools, actions, paths


def _collect_tool_arg_hints(
    tname: str,
    arg_obj: dict[str, Any],
    actions: list[str],
    paths: list[str],
) -> None:
    if not arg_obj:
        actions.append(f"{tname}()")
        return
    # Path arguments
    for key in ("path", "file_path", "Path", "target", "filename"):
        val = arg_obj.get(key)
        if isinstance(val, str) and val.strip():
            np = _normalize_path(val)
            paths.append(np)
            actions.append(f"{tname}({np})")
            return
    # Edit tool input header e.g. "[photon/generation.py#F951]"
    if "input" in arg_obj and isinstance(arg_obj["input"], str):
        first_line = arg_obj["input"].splitlines()[0][:100] if arg_obj["input"] else ""
        m_ed = re.search(r"\[([^\]]+?)(?:#[^\]]+)?\]", first_line)
        if m_ed:
            np = _normalize_path(m_ed.group(1))
            paths.append(np)
            actions.append(f"{tname}({np})")
            return
    # Shell command head
    for key in ("command", "cmd", "CommandLine"):
        val = arg_obj.get(key)
        if isinstance(val, str) and val.strip():
            cmd_head = " ".join(val.strip().splitlines()[:2])[:110]
            for mp in _FILE_PATH_RE.findall(cmd_head):
                paths.append(_normalize_path(mp))
            actions.append(f"{tname}({cmd_head})")
            return
    # Swarm messaging
    if "message" in arg_obj or "to" in arg_obj:
        to_v = str(arg_obj.get("to") or "").strip()
        msg_v = str(arg_obj.get("message") or "").strip().replace("\n", " ")[:120]
        prefix = f"@{to_v}: " if to_v else ""
        actions.append(f"{tname}({prefix}{msg_v})")
        return
    actions.append(f"{tname}()")


def _extract_scan_slices(msg: dict[str, Any]) -> tuple[str, str, bool]:
    """Extract (primary_text, bounded_tool_text, is_error) in O(bounded) time.

    Drops huge raw file dumps / thinking walls while keeping head+tail and
    error/test-bearing lines so fact recall stays high at <5ms latency.
    """
    role = str(msg.get("role") or "").lower()
    is_err = bool(msg.get("isError"))
    primary_parts: list[str] = []
    tool_parts: list[str] = []

    def _slice_large(txt: str, head: int = 2400, tail: int = 3200) -> str:
        if len(txt) <= head + tail + 512:
            return txt
        # Scan middle cheaply for high-signal error / pytest / git / def lines
        mid = txt[head:-tail]
        signal_lines: list[str] = []
        if len(mid) <= 200_000:
            for ln in mid.splitlines():
                if len(signal_lines) >= 24:
                    break
                if (
                    "Error" in ln
                    or "Exception" in ln
                    or "FAILED" in ln
                    or "passed" in ln
                    or "Traceback" in ln
                    or "assert " in ln
                    or "commit " in ln
                    or ln.startswith(("def ", "class ", "async def "))
                ):
                    signal_lines.append(ln[:180])
        mid_excerpt = ("\n" + "\n".join(signal_lines) + "\n") if signal_lines else "\n"
        return txt[:head] + mid_excerpt + txt[-tail:]

    content = msg.get("content")
    if isinstance(content, str):
        if role in ("tool", "toolresult"):
            tool_parts.append(_slice_large(content))
        else:
            primary_parts.append(_slice_large(content, head=2800, tail=2000))
    elif isinstance(content, list):
        for blk in content:
            if isinstance(blk, str):
                primary_parts.append(_slice_large(blk))
                continue
            if not isinstance(blk, dict):
                continue
            btype = blk.get("type")
            if btype == "text":
                txt = str(blk.get("text") or "")
                if role in ("tool", "toolresult"):
                    tool_parts.append(_slice_large(txt))
                else:
                    primary_parts.append(_slice_large(txt, head=2800, tail=2000))
            elif btype == "thinking":
                th = str(blk.get("thinking") or "")
                if th:
                    # Keep only high-signal decision/conclusion lines from thinking
                    th_slice = _slice_large(th, head=800, tail=1200)
                    primary_parts.append(th_slice)
            elif btype == "toolCall":
                args = blk.get("arguments")
                if isinstance(args, dict):
                    # Scan short command/message/path fields, skip huge file body writes
                    for k, v in args.items():
                        if k in ("content", "Content", "file_content") and isinstance(v, str) and len(v) > 2000:
                            # Scan only def/class headers from written code
                            defs = _DEF_SYMBOL_RE.findall(v[:16000])
                            if defs:
                                primary_parts.append("defined: " + ", ".join(defs[:12]))
                        elif isinstance(v, str):
                            primary_parts.append(v[:1000])

    # Include compact error details if present
    details = msg.get("details")
    if isinstance(details, dict):
        trace = details.get("trace")
        if isinstance(trace, dict) and isinstance(trace.get("status"), int) and trace["status"] != 0:
            is_err = True
            tool_parts.append(f"exit code {trace['status']}")

    return "\n".join(primary_parts), "\n".join(tool_parts), is_err


# ---------------------------------------------------------------------------
# Part A: RecGen-Style Hierarchical Agentic Context Compactor
# ---------------------------------------------------------------------------


@dataclass
class MetaSummary:
    """Compact persistent top-level latent summary for one RecGen meta-context."""

    chunk_index: int
    start_msg_idx: int
    end_msg_idx: int
    roles: list[str]
    tools_used: list[str] = field(default_factory=list)
    file_paths: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    test_results: list[str] = field(default_factory=list)
    git_hashes: list[str] = field(default_factory=list)
    decisions: list[str] = field(default_factory=list)
    summary_text: str = ""
    raw_chars: int = 0
    compacted_chars: int = 0
    est_raw_tokens: int = 0
    est_compacted_tokens: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CompactionResult:
    """Output of `RecGenContextCompactor.compact(...)`."""

    messages: list[dict[str, Any]]
    meta_summaries: list[MetaSummary]
    stats: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "messages": self.messages,
            "meta_summaries": [m.to_dict() for m in self.meta_summaries],
            "stats": dict(self.stats),
        }


def load_omp_session_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load an OMP agent session `.jsonl` file into normalized chat/tool messages."""
    p = Path(path)
    messages: list[dict[str, Any]] = []
    with p.open("r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if not isinstance(rec, dict):
                continue
            if rec.get("type") == "message" and isinstance(rec.get("message"), dict):
                messages.append(rec["message"])
            elif "role" in rec and "content" in rec:
                messages.append(rec)
    return messages


def normalize_board_post_to_message(post: dict[str, Any]) -> dict[str, Any]:
    """Convert a Swarm board post dict into a standard chat message dict."""
    author = str(post.get("author") or "agent").strip()
    kind = str(post.get("kind") or "message").strip()
    ts = str(post.get("ts") or "").strip()
    content = str(post.get("content") or "").strip()
    role = "user" if author == "user" or kind == "goal" else ("system" if author == "system" else "assistant")
    header = f"[{author}|{kind}{'|' + ts if ts else ''}]"
    return {
        "role": role,
        "name": author,
        "content": f"{header} {content}",
        "_post_id": post.get("id", ""),
        "_kind": kind,
    }



_CONTRACT_LINE_RE = re.compile(
    r"(?:^\s*(?:\d+[\.)]|[-*]\s+\*\*)|\b(?:MUST|NEVER|ONLY|REQUIRED|EXACT|FILE:|<<<<<<<\s*SEARCH|"
    r"return\s+only|output\s+contract|schema|json\s+object|def\s+\w+|class\s+\w+)\b)",
    re.I,
)


def extract_task_contract_anchor(
    messages: Sequence[dict[str, Any]],
    *,
    max_chars: int = 900,
) -> str:
    """Extract a compact, deterministic task/contract anchor for post-compaction re-attachment.

    Grounded in arXiv:2612.04609 (*The Agent Amendments*, +8.4 pp on Qwen3.8-27B by preventing
    compaction from erasing task specifications) and arXiv:2612.11030 (*Remembering Is Not Being
    Right*, verifying held state against ground-truth sources rather than trusting stale notes).
    """
    if not messages:
        return ""
    goal = ""
    for msg in messages:
        if str(msg.get("role") or "").strip().lower() == "user":
            txt = _flatten_msg_for_engram(msg).strip()
            if txt:
                goal = txt
                break
    if not goal:
        return ""
    lines = [ln.strip() for ln in goal.splitlines() if ln.strip()]
    picked: list[str] = []
    seen: set[str] = set()
    if lines:
        head = lines[0][:220]
        picked.append(head)
        seen.add(head)
    for ln in lines[1:]:
        if _CONTRACT_LINE_RE.search(ln):
            s = ln[:220]
            if s not in seen:
                picked.append(s)
                seen.add(s)
            if len(picked) >= 10:
                break
    for ln in lines[-3:]:
        s = ln[:220]
        if s not in seen and any(
            tok in s.lower()
            for tok in ("file:", "search", "json", "return", "output", "must", "only", "format", "contract", "fix")
        ):
            picked.append(s)
            seen.add(s)
    guard_line = (
        "STATE-VS-SOURCE GUARD: Before editing or answering, verify all file paths, "
        "exact substrings, and values against live tool output/source rather than trusting compacted notes."
    )
    body = "\n".join(picked)
    budget = max(200, int(max_chars) - len(guard_line) - 2)
    if len(body) > budget:
        body = body[:budget].rstrip() + "..."
    return f"{body}\n{guard_line}" if body else guard_line


class RecGenContextCompactor:
    """PHOTON §2.3.3 RecGen-style Hierarchical Agentic Context Compactor.

    Organizes long message/tool histories into:
      - Preserved causal prefix: all leading system/developer prompts + active user goal.
      - Top-level persistent latent stream (`meta_summaries`): non-overlapping older
        meta-contexts of size `B` (`chunk_size`), each summarized causally and
        incrementally without re-encoding prior chunks.
      - Strictly bounded local active window: the most recent `R + C` messages
        (`local_conditioning + local_window`).
    """

    def __init__(
        self,
        *,
        chunk_size: int = 4,
        local_conditioning: int = 2,
        local_window: int = 4,
        max_summary_chars_per_chunk: int = 620,
        max_total_meta_chars: int = 12000,
        preserve_initial_user_goal: bool = True,
        max_goal_chars: int = 6000,
        summarizer_fn: Callable[[list[dict[str, Any]], int], str] | None = None,
        summary_role: str = "system",
        reattach_contract_anchor: bool | None = None,
        max_contract_anchor_chars: int = 900,
    ) -> None:
        self.chunk_size = max(1, int(chunk_size))
        self.local_conditioning = max(0, int(local_conditioning))
        self.local_window = max(1, int(local_window))
        self.active_window_size = self.local_conditioning + self.local_window
        self.max_summary_chars_per_chunk = max(160, int(max_summary_chars_per_chunk))
        self.max_total_meta_chars = max(800, int(max_total_meta_chars))
        self.preserve_initial_user_goal = bool(preserve_initial_user_goal)
        self.max_goal_chars = max(512, int(max_goal_chars))
        self.summarizer_fn = summarizer_fn
        self.summary_role = summary_role if summary_role in ("system", "user", "developer") else "system"
        if reattach_contract_anchor is None:
            _env_anc = os.environ.get("APEX_PHOTON_CONTRACT_ANCHOR", "1").strip().lower()
            self.reattach_contract_anchor = _env_anc not in ("0", "false", "no", "off")
        else:
            self.reattach_contract_anchor = bool(reattach_contract_anchor)
        self.max_contract_anchor_chars = max(240, int(max_contract_anchor_chars))

    @staticmethod
    def _is_system_role(msg: dict[str, Any]) -> bool:
        return str(msg.get("role") or "").strip().lower() in ("system", "developer")

    @staticmethod
    def _is_tool_result_role(msg: dict[str, Any]) -> bool:
        return str(msg.get("role") or "").strip().lower() in ("tool", "toolresult", "tool_result")

    def summarize_chunk(
        self,
        chunk: Sequence[dict[str, Any]],
        chunk_index: int,
        start_msg_idx: int,
    ) -> MetaSummary:
        """Causally compress a single meta-context of `B` messages into a `MetaSummary`."""
        roles: list[str] = []
        tools: list[str] = []
        paths: list[str] = []
        symbols: list[str] = []
        errors: list[str] = []
        tests: list[str] = []
        git_hashes: list[str] = []
        decisions: list[str] = []
        raw_chars = 0

        chunk_primary_parts: list[str] = []
        chunk_all_parts: list[str] = []
        chunk_decision_parts: list[str] = []

        for msg in chunk:
            raw_chars += _message_char_len(msg)
            role = str(msg.get("role") or "unknown")
            roles.append(role)

            t_names, t_actions, arg_paths = _extract_tool_actions(msg)
            tools.extend(t_names)
            paths.extend(arg_paths)
            decisions.extend(t_actions[:4])

            primary_txt, tool_txt, is_err = _extract_scan_slices(msg)
            if primary_txt:
                chunk_primary_parts.append(primary_txt)
                chunk_all_parts.append(primary_txt)
                if role.lower() in ("assistant", "user"):
                    chunk_decision_parts.append(primary_txt)
            if tool_txt:
                chunk_all_parts.append(tool_txt)
                if is_err:
                    first_err_line = next((ln.strip() for ln in tool_txt.splitlines() if ln.strip()), "")
                    if first_err_line:
                        errors.append(first_err_line[:140])

        chunk_primary = "\n".join(chunk_primary_parts)
        chunk_all = "\n".join(chunk_all_parts)
        chunk_decisions_txt = "\n".join(chunk_decision_parts)

        # 1. File paths (fast literal-dot memchr scan)
        if "." in chunk_all:
            paths.extend(_fast_extract_paths(chunk_all, limit=24))

        # 2. Symbols (fast guarded scan)
        if "def " in chunk_all or "class " in chunk_all or "function " in chunk_all:
            for m_def in _DEF_SYMBOL_RE.findall(chunk_all):
                if m_def.lower() not in _SYMBOL_STOPWORDS:
                    symbols.append(m_def)
                    if len(symbols) >= 32:
                        break
        if "`" in chunk_primary:
            for m_bt in _BACKTICK_SYMBOL_RE.findall(chunk_primary):
                clean_bt = m_bt.strip()
                if "/" not in clean_bt and clean_bt.lower() not in _SYMBOL_STOPWORDS:
                    symbols.append(clean_bt)
                    if len(symbols) >= 40:
                        break
        if len(symbols) < 12 and "_" in chunk_primary:
            for m_cs in _CAMEL_OR_SNAKE_RE.findall(chunk_primary[:4000]):
                if m_cs.lower() not in _SYMBOL_STOPWORDS:
                    symbols.append(m_cs)
                    if len(symbols) >= 24:
                        break

        # 3. Errors (fast substring guard + keyword-anchored scan -> O(1) enclosing line)
        if any(g in chunk_all for g in _ERR_GUARDS):
            last_err_line_pos = -1
            for m_err in _ERROR_KW_RE.finditer(chunk_all):
                ls_pos = chunk_all.rfind("\n", 0, m_err.start()) + 1
                if ls_pos == last_err_line_pos:
                    continue
                last_err_line_pos = ls_pos
                line = _enclosing_line(chunk_all, m_err.start(), 140)
                if line:
                    errors.append(line)
                    if len(errors) >= 10:
                        break

        # 4. Test results & benchmark metrics (fast substring guard)
        if any(g in chunk_all for g in _TEST_GUARDS):
            for m_tr in _TEST_KW_RE.finditer(chunk_all):
                snippet = _enclosing_line(chunk_all, m_tr.start(), 110)
                if snippet:
                    tests.append(" ".join(snippet.split())[:110])
                    if len(tests) >= 10:
                        break

        # 5. Git hashes & branches (cheap substring guards)
        if any(g in chunk_all for g in ("commit ", "Commit", "HEAD", "..", "merged", "[")):
            for m_gh in _GIT_HASH_RE.finditer(chunk_all):
                for grp in m_gh.groups():
                    if grp:
                        git_hashes.append(grp)
                        if len(git_hashes) >= 8:
                            break
        if "swarm/" in chunk_all or "feat/" in chunk_all or "fix/" in chunk_all:
            for m_br in _GIT_BRANCH_RE.findall(chunk_all):
                git_hashes.append(m_br)

        # 6. Decisions / conclusions (keyword-anchored scan -> O(1) enclosing line)
        if chunk_decisions_txt:
            last_dec_pos = -1
            for m_dec in _DECISION_KW_RE.finditer(chunk_decisions_txt):
                ls_pos = chunk_decisions_txt.rfind("\n", 0, m_dec.start()) + 1
                if ls_pos == last_dec_pos:
                    continue
                last_dec_pos = ls_pos
                ls = _enclosing_line(chunk_decisions_txt, m_dec.start(), 150)
                if len(ls) >= 8 and not ls.startswith(("```", "{", "[", "|---")):
                    decisions.append(ls)
                    if len(decisions) >= 10:
                        break

        u_tools = _dedupe_keep_order(tools, 8)
        u_paths = _dedupe_keep_order(paths, 10)
        u_symbols = _dedupe_keep_order(symbols, 10)
        u_errors = _dedupe_keep_order(errors, 5)
        u_tests = _dedupe_keep_order(tests, 5)
        u_git = _dedupe_keep_order(git_hashes, 5)
        u_decisions = _dedupe_keep_order(decisions, 5)

        end_idx = start_msg_idx + len(chunk)

        # Optional LLM summarizer hook with deterministic structured-fact preservation
        llm_note = ""
        if self.summarizer_fn is not None:
            try:
                raw_note = self.summarizer_fn(list(chunk), chunk_index)
                if isinstance(raw_note, str) and raw_note.strip():
                    llm_note = " ".join(raw_note.strip().split())[:280]
            except Exception:
                llm_note = ""

        summary_text = self._render_meta_summary(
            chunk_index=chunk_index,
            start_idx=start_msg_idx,
            end_idx=end_idx,
            tools=u_tools,
            paths=u_paths,
            symbols=u_symbols,
            errors=u_errors,
            tests=u_tests,
            git_hashes=u_git,
            decisions=u_decisions,
            llm_note=llm_note,
        )

        return MetaSummary(
            chunk_index=chunk_index,
            start_msg_idx=start_msg_idx,
            end_msg_idx=end_idx,
            roles=roles,
            tools_used=u_tools,
            file_paths=u_paths,
            symbols=u_symbols,
            errors=u_errors,
            test_results=u_tests,
            git_hashes=u_git,
            decisions=u_decisions,
            summary_text=summary_text,
            raw_chars=raw_chars,
            compacted_chars=len(summary_text),
            est_raw_tokens=estimate_tokens("x" * raw_chars) if raw_chars else 0,
            est_compacted_tokens=estimate_tokens(summary_text),
        )

    def _render_meta_summary(
        self,
        *,
        chunk_index: int,
        start_idx: int,
        end_idx: int,
        tools: list[str],
        paths: list[str],
        symbols: list[str],
        errors: list[str],
        tests: list[str],
        git_hashes: list[str],
        decisions: list[str],
        llm_note: str = "",
    ) -> str:
        parts = [f"[Meta#{chunk_index} msgs {start_idx}..{end_idx - 1}]"]
        if tools:
            parts.append("tools=" + ",".join(tools[:6]))
        if paths:
            parts.append("files=" + ",".join(paths[:8]))
        if symbols:
            parts.append("syms=" + ",".join(symbols[:8]))
        if tests:
            parts.append("tests=" + " ; ".join(tests[:4]))
        if errors:
            parts.append("errors=" + " ; ".join(errors[:3]))
        if git_hashes:
            parts.append("git=" + ",".join(git_hashes[:4]))
        if llm_note:
            parts.append("note=" + llm_note)
        elif decisions:
            parts.append("act=" + " | ".join(decisions[:3]))
        rendered = " | ".join(parts)
        if len(rendered) > self.max_summary_chars_per_chunk:
            # Trim act/note tail first so critical files/tests/errors/git stay intact
            rendered = rendered[: self.max_summary_chars_per_chunk - 1].rstrip() + "…"
        return rendered

    def _fold_meta_summaries(self, summaries: list[MetaSummary]) -> str:
        """Render top-level latent stream, recursively folding oldest chunks if over cap."""
        if not summaries:
            return ""
        lines = [m.summary_text for m in summaries]
        body = "\n".join(lines)
        if len(body) <= self.max_total_meta_chars or len(summaries) <= 2:
            return body

        # Level-2 recursive fold: merge oldest half into a super-meta-summary
        # preserving union of unique paths, tests, errors, git hashes, and latest decisions.
        split = max(2, len(summaries) // 2)
        older = summaries[:split]
        newer = summaries[split:]

        super_paths = _dedupe_keep_order([p for m in older for p in m.file_paths], 18)
        super_syms = _dedupe_keep_order([s for m in older for s in m.symbols], 16)
        super_tests = _dedupe_keep_order([t for m in older for t in m.test_results], 10)
        super_errs = _dedupe_keep_order([e for m in older for e in m.errors], 8)
        super_git = _dedupe_keep_order([g for m in older for g in m.git_hashes], 8)
        super_dec = _dedupe_keep_order([d for m in reversed(older) for d in m.decisions], 5)

        super_parts = [f"[SuperMeta#0..{older[-1].chunk_index} msgs {older[0].start_msg_idx}..{older[-1].end_msg_idx - 1}]"]
        if super_paths:
            super_parts.append("files=" + ",".join(super_paths))
        if super_syms:
            super_parts.append("syms=" + ",".join(super_syms))
        if super_tests:
            super_parts.append("tests=" + " ; ".join(super_tests))
        if super_errs:
            super_parts.append("errors=" + " ; ".join(super_errs))
        if super_git:
            super_parts.append("git=" + ",".join(super_git))
        if super_dec:
            super_parts.append("latest=" + " | ".join(super_dec))
        super_line = " | ".join(super_parts)

        kept_newer = [m.summary_text for m in newer]
        combined = "\n".join([super_line, *kept_newer])
        if len(combined) > self.max_total_meta_chars:
            # Keep super_line + most recent meta-summaries within strict budget
            budget = self.max_total_meta_chars - len(super_line) - 2
            tail_lines: list[str] = []
            used = 0
            for ln in reversed(kept_newer):
                if used + len(ln) + 1 > budget:
                    break
                tail_lines.append(ln)
                used += len(ln) + 1
            tail_lines.reverse()
            combined = "\n".join([super_line, *tail_lines])
        return combined

    def compact(
        self,
        messages: Sequence[dict[str, Any]],
        *,
        incremental_state: Sequence[MetaSummary] | None = None,
        query: str | None = None,
        query_evidence_chars: int = 3600,
        boundary_halo: int = 180,
    ) -> CompactionResult:
        """Compact a conversation/tool history using PHOTON RecGen hierarchy.

        Invariants:
        - All leading system/developer prompts are preserved verbatim.
        - Active initial user goal is preserved (never dropped).
        - Strict causality: meta-context `g` inspects only messages `[start, end)`.
        - Incremental reuse: matching sealed chunks from `incremental_state` are
          reused without re-encoding (O(1) per newly sealed meta-context).
        - Local active window is strictly bounded by `R + C` messages.
        """
        t0 = time.perf_counter()
        msgs = list(messages)
        orig_chars = sum(_message_char_len(m) for m in msgs)
        orig_tokens = estimate_tokens("x" * orig_chars) if orig_chars else 0

        if not msgs:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CompactionResult(
                messages=[],
                meta_summaries=[],
                stats={
                    "original_messages": 0,
                    "compacted_messages": 0,
                    "original_chars": 0,
                    "compacted_chars": 0,
                    "char_reduction_pct": 0.0,
                    "est_original_tokens": 0,
                    "est_compacted_tokens": 0,
                    "token_reduction_pct": 0.0,
                    "meta_chunks_count": 0,
                    "local_window_count": 0,
                    "preserved_prefix_count": 0,
                    "latency_ms": round(elapsed_ms, 3),
                    "extracted_facts": {},
                },
            )

        # 1. Preserve leading system/developer messages verbatim
        idx = 0
        prefix: list[dict[str, Any]] = []
        while idx < len(msgs) and self._is_system_role(msgs[idx]):
            prefix.append(msgs[idx])
            idx += 1

        # 2. Preserve active initial user goal (never drop the user's objective)
        if self.preserve_initial_user_goal and idx < len(msgs):
            if str(msgs[idx].get("role") or "").strip().lower() == "user":
                goal_msg = msgs[idx]
                # Keep verbatim unless an astronomically large pasted dump is inside goal
                if isinstance(goal_msg.get("content"), str) and len(goal_msg["content"]) > self.max_goal_chars:
                    half = self.max_goal_chars // 2
                    trimmed = (
                        goal_msg["content"][:half]
                        + "\n...[RecGen goal excerpt trimmed]...\n"
                        + goal_msg["content"][-half:]
                    )
                    goal_msg = {**goal_msg, "content": trimmed}
                prefix.append(goal_msg)
                idx += 1

        body_start = idx
        remaining = msgs[body_start:]

        # If remaining fits inside local active window (R + C), no compaction needed!
        if len(remaining) <= self.active_window_size:
            out_msgs = prefix + remaining
            comp_chars = sum(_message_char_len(m) for m in out_msgs)
            comp_tokens = estimate_tokens("x" * comp_chars) if comp_chars else 0
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return CompactionResult(
                messages=out_msgs,
                meta_summaries=[],
                stats={
                    "original_messages": len(msgs),
                    "compacted_messages": len(out_msgs),
                    "original_chars": orig_chars,
                    "compacted_chars": comp_chars,
                    "char_reduction_pct": round((1.0 - comp_chars / orig_chars) * 100.0, 2) if orig_chars else 0.0,
                    "est_original_tokens": orig_tokens,
                    "est_compacted_tokens": comp_tokens,
                    "token_reduction_pct": round((1.0 - comp_tokens / orig_tokens) * 100.0, 2) if orig_tokens else 0.0,
                    "meta_chunks_count": 0,
                    "local_window_count": len(remaining),
                    "preserved_prefix_count": len(prefix),
                    "latency_ms": round(elapsed_ms, 3),
                    "extracted_facts": {
                        "paths": 0,
                        "symbols": 0,
                        "errors": 0,
                        "test_results": 0,
                        "git_hashes": 0,
                        "decisions": 0,
                    },
                },
            )

        # 3. Split remaining into older compactable region vs strictly bounded local window (R + C)
        split_offset = len(remaining) - self.active_window_size
        # Avoid starting local active window with an orphaned tool/toolResult message
        while split_offset < len(remaining) - 1 and self._is_tool_result_role(remaining[split_offset]):
            split_offset += 1

        older_msgs = remaining[:split_offset]
        local_msgs = remaining[split_offset:]

        # Build lookup for incremental RecGen cache reuse
        cached_by_span: dict[tuple[int, int], MetaSummary] = {}
        if incremental_state:
            for prev in incremental_state:
                cached_by_span[(prev.start_msg_idx, prev.end_msg_idx)] = prev

        # 4. Partition older_msgs into causal meta-contexts of size B
        meta_summaries: list[MetaSummary] = []
        chunk_idx = 0
        pos = 0
        n_older = len(older_msgs)
        while pos < n_older:
            end = min(pos + self.chunk_size, n_older)
            abs_start = body_start + pos
            abs_end = body_start + end
            cached = cached_by_span.get((abs_start, abs_end))
            if cached is not None:
                meta_summaries.append(cached)
            else:
                meta_summaries.append(
                    self.summarize_chunk(older_msgs[pos:end], chunk_idx, abs_start)
                )
            pos = end
            chunk_idx += 1

        # 5. Assemble compacted message list: [prefix, top-level RecGen meta-summary, optional query evidence, local window]
        rendered_meta = self._fold_meta_summaries(meta_summaries)
        evidence_block = ""
        query_retrieval_meta: dict[str, Any] = {}
        if query and query.strip() and older_msgs and query_evidence_chars > 0:
            older_texts = [
                f"[msg {body_start + i} | {str(m.get('role') or 'msg')}]\n" + _flatten_msg_for_engram(m)
                for i, m in enumerate(older_msgs)
            ]
            ev_res = retrieve_query_evidence_spans(
                older_texts,
                query,
                total_char_budget=int(query_evidence_chars),
                boundary_halo=int(boundary_halo),
            )
            if ev_res["evidence_text"]:
                evidence_block = (
                    "\n\n<recgen_engram_evidence "
                    f"matched_blocks=\"{len(ev_res['selected_blocks'])}\" "
                    f"rescued_terms=\"{len(ev_res['rescued_terms'])}\">\n"
                    f"{ev_res['evidence_text']}\n"
                    "</recgen_engram_evidence>"
                )
            query_retrieval_meta = {
                "query_terms": ev_res["query_terms"],
                "selected_blocks": ev_res["selected_blocks"],
                "rescued_terms": ev_res["rescued_terms"],
                "evidence_chars": len(ev_res["evidence_text"]),
            }

        contract_block = ""
        if self.reattach_contract_anchor:
            _anchor = extract_task_contract_anchor(msgs, max_chars=self.max_contract_anchor_chars)
            if _anchor:
                contract_block = f"\n\n<task_contract_reanchor>\n{_anchor}\n</task_contract_reanchor>"

        meta_msg = {
            "role": self.summary_role,
            "content": (
                "<recgen_meta_context "
                f"chunks=\"{len(meta_summaries)}\" "
                f"chunk_size=\"{self.chunk_size}\" "
                f"compacted_msgs=\"{len(older_msgs)}\">\n"
                f"{rendered_meta}"
                f"{evidence_block}"
                f"{contract_block}\n"
                "</recgen_meta_context>"
            ),
        }

        out_msgs = [*prefix, meta_msg, *local_msgs]
        comp_chars = sum(_message_char_len(m) for m in out_msgs)
        comp_tokens = estimate_tokens("x" * comp_chars) if comp_chars else 0
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        all_paths = {p for m in meta_summaries for p in m.file_paths}
        all_syms = {s for m in meta_summaries for s in m.symbols}
        all_errs = {e for m in meta_summaries for e in m.errors}
        all_tests = {t for m in meta_summaries for t in m.test_results}
        all_git = {g for m in meta_summaries for g in m.git_hashes}
        all_dec = {d for m in meta_summaries for d in m.decisions}

        return CompactionResult(
            messages=out_msgs,
            meta_summaries=meta_summaries,
            stats={
                "original_messages": len(msgs),
                "compacted_messages": len(out_msgs),
                "original_chars": orig_chars,
                "compacted_chars": comp_chars,
                "char_reduction_pct": round((1.0 - comp_chars / orig_chars) * 100.0, 2) if orig_chars else 0.0,
                "est_original_tokens": orig_tokens,
                "est_compacted_tokens": comp_tokens,
                "token_reduction_pct": round((1.0 - comp_tokens / orig_tokens) * 100.0, 2) if orig_tokens else 0.0,
                "meta_chunks_count": len(meta_summaries),
                "local_window_count": len(local_msgs),
                "preserved_prefix_count": len(prefix),
                "latency_ms": round(elapsed_ms, 3),
                "extracted_facts": {
                    "paths": len(all_paths),
                    "symbols": len(all_syms),
                    "errors": len(all_errs),
                    "test_results": len(all_tests),
                    "git_hashes": len(all_git),
                    "decisions": len(all_dec),
                },
                "contract_reanchored": bool(contract_block),
                "contract_anchor_chars": len(contract_block),
                **({"query_retrieval": query_retrieval_meta} if query_retrieval_meta else {}),
            },
        )

    def compact_board_posts(
        self,
        posts: Sequence[dict[str, Any]],
        *,
        goal: str = "",
        title: str = "",
        query: str | None = None,
        query_evidence_chars: int = 3600,
    ) -> CompactionResult:
        """Compact a Swarm board's post feed while preserving goal & recent posts."""
        msgs: list[dict[str, Any]] = []
        if title or goal:
            msgs.append(
                {
                    "role": "system",
                    "content": f"Swarm: {title}".strip() + (f"\nGoal: {goal}" if goal else ""),
                }
            )
        for p in posts:
            msgs.append(normalize_board_post_to_message(p))
        return self.compact(msgs, query=query, query_evidence_chars=query_evidence_chars)

    def compact_for_query(
        self,
        source: str | Sequence[dict[str, Any]] | Sequence[str],
        query: str,
        *,
        max_chars: int = 8000,
        block_chars: int = 1200,
        halo: int = 180,
        sharp_temp: float = 1.0,
    ) -> dict[str, Any]:
        """Query-guided exact Byte-Engram + 2-Hop Proximity + KKT Water-Filling + Boundary-Snapped compactor."""
        t0 = time.perf_counter()
        if isinstance(source, str):
            raw_text = source
            blocks = chunk_text_for_engram(raw_text, block_chars=block_chars)
        elif source and isinstance(source[0], dict):
            blocks = [
                f"[msg {i} | {str(m.get('role') or 'msg')}]\n" + _flatten_msg_for_engram(m)
                for i, m in enumerate(source)  # type: ignore[arg-type]
            ]
            raw_text = "\n\n".join(blocks)
        else:
            blocks = [str(x) for x in source]
            raw_text = "\n\n".join(blocks)

        res = retrieve_query_evidence_spans(
            blocks,
            query,
            total_char_budget=int(max_chars),
            boundary_halo=int(halo),
            sharp_temp=float(sharp_temp),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        orig_len = len(raw_text)
        comp_text = res["evidence_text"]
        comp_len = len(comp_text)
        return {
            "compacted_text": comp_text,
            "selected_blocks": res["selected_blocks"],
            "allocations": res["allocations"],
            "query_terms": res["query_terms"],
            "rescued_terms": res["rescued_terms"],
            "block_scores": res["block_scores"],
            "stats": {
                "original_chars": orig_len,
                "compacted_chars": comp_len,
                "char_reduction_pct": round((1.0 - comp_len / orig_len) * 100.0, 2) if orig_len else 0.0,
                "num_blocks": len(blocks),
                "selected_block_count": len(res["selected_blocks"]),
                "latency_ms": round(elapsed_ms, 3),
            },
        }


# ---------------------------------------------------------------------------
# Part B: PHOTON Table-5 Perturbed Parallel Query Diversifier
# ---------------------------------------------------------------------------

# Logic/quantifier/polarity words excluded from random Token-Insert sampling so
# duplicating a single word never flips negation or boundary conditions.
_LOGIC_SENSITIVE_WORDS = frozenset(
    {
        "not",
        "no",
        "never",
        "none",
        "neither",
        "nor",
        "without",
        "except",
        "only",
        "unless",
        "false",
        "true",
        "null",
        "zero",
        "all",
        "every",
        "each",
        "any",
        "minimum",
        "maximum",
        "min",
        "max",
        "least",
        "most",
        "more",
        "less",
        "fewer",
        "greater",
        "smaller",
        "larger",
        "before",
        "after",
        "first",
        "last",
        "increase",
        "decrease",
        "plus",
        "minus",
        "times",
        "divided",
        "modulo",
        "mod",
        "even",
        "odd",
        "unique",
        "distinct",
        "strictly",
        "exactly",
        "cannot",
        "must",
        "dont",
        "doesnt",
        "isnt",
        "arent",
        "wont",
    }
)

# Deterministic zero-external-model semantic-preserving structural framings
# (fallback when prompt has no safe prose or when `paraphrase` strategy is used).
_STRUCTURAL_FRAMINGS: tuple[tuple[str, str], ...] = (
    (
        "Analyze the problem below carefully, check all constraints and edge cases, and produce the exact requested output.\n\n",
        "",
    ),
    (
        "Read every requirement in the prompt below precisely and verify your reasoning before answering:\n\n",
        "",
    ),
    (
        "",
        "\n\nDouble-check all boundary conditions, exact types, and required formatting before finalizing your response.",
    ),
    (
        "Work through the specification below methodically without skipping any constraint:\n\n",
        "",
    ),
    (
        "",
        "\n\nVerify every intermediate calculation and ensure the final answer strictly satisfies the prompt.",
    ),
    (
        "Solve the following task with rigorous step-by-step verification:\n\n",
        "",
    ),
)

# Block-level protected patterns (fenced code, XML/HTML tags)
_FENCED_CODE_RE = re.compile(r"(```[^\n]*\n[\s\S]*?```|~~~[^\n]*\n[\s\S]*?~~~)")

# Inline protected patterns applied to non-fenced/non-JSON regions
_INLINE_PROTECTED_RE = re.compile(
    r"("
    r"`[^`\n]+`"                                                                 # inline code
    r"|https?://[^\s<>\"'\)\]]+"                                                 # URLs
    r"|<[/?!]?[A-Za-z_][A-Za-z0-9_:-]*(?:\s+[^<>]{0,200})?>"                     # XML/HTML tags
    r"|\$\$[\s\S]{1,300}?\$\$|\$[^$\n]{1,160}\$"                                 # LaTeX math
    r"|(?<![A-Za-z0-9_])(?:\.{0,2}/)?(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.*-]+"      # slash file paths
    r"|(?<![A-Za-z0-9_])[A-Za-z0-9_-]+\.(?:py|js|ts|tsx|jsx|json|jsonl|md|txt|sh|yaml|yml|toml|rs|go|swift|c|cpp|h|hpp|html|css|sql|csv)"
    r"|(?<![A-Za-z0-9_])\"(?:[^\"\\\n]|\\.){1,160}\""                            # double-quoted literals
    r"|(?<![A-Za-z0-9_])'(?:[^'\\\n]|\\.){1,160}'"                               # single-quoted literals (not contractions)
    r"|(?<![A-Za-z0-9_])@[A-Za-z0-9][A-Za-z0-9_-]{0,23}"                         # @mentions
    r"|(?<![A-Za-z0-9_])--[A-Za-z0-9][A-Za-z0-9_-]*"                             # CLI flags
    r"|(?<![A-Za-z0-9_])0x[0-9a-fA-F]+"                                          # hex literals
    r"|(?<![A-Za-z0-9_])(?:[A-Za-z_][A-Za-z0-9_]*\.[A-Za-z_][A-Za-z0-9_.]*)"     # dotted module/attr identifiers
    r"|(?<![A-Za-z0-9_])(?:[A-Za-z][A-Za-z0-9]*_[A-Za-z0-9_]+|_[A-Za-z0-9_]+)"   # snake_case / _private / ALL_CAPS_CONST
    r"|(?<![A-Za-z0-9_])(?:[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z]+[A-Z][A-Za-z0-9]*)"  # camelCase / PascalCase
    r"|(?<![A-Za-z0-9_])[+-]?\d+(?:[.,:/-]\d+)*(?:[eE][+-]?\d+)?%?"              # numbers, decimals, dates, fractions, sci notation
    r")"
)

_PROSE_WORD_RE = re.compile(r"[A-Za-z]{2,20}")


@dataclass(frozen=True)
class _Segment:
    kind: str  # "protected" or "prose"
    text: str


def _find_json_spans(text: str) -> list[tuple[int, int]]:
    """Find balanced JSON object/array spans `{...}` / `[...]` containing JSON structure."""
    spans: list[tuple[int, int]] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        if ch in ("{", "["):
            open_ch = ch
            close_ch = "}" if ch == "{" else "]"
            depth = 0
            in_str = False
            esc = False
            j = i
            while j < n:
                c = text[j]
                if in_str:
                    if esc:
                        esc = False
                    elif c == "\\":
                        esc = True
                    elif c == '"':
                        in_str = False
                else:
                    if c == '"':
                        in_str = True
                    elif c == open_ch:
                        depth += 1
                    elif c == close_ch:
                        depth -= 1
                        if depth == 0:
                            cand = text[i : j + 1]
                            is_json_like = False
                            if '"' in cand and (":" in cand or open_ch == "["):
                                try:
                                    json.loads(cand)
                                    is_json_like = True
                                except Exception:
                                    # Also protect JSON schema templates like {"key": <type>, ...}
                                    if open_ch == "{" and re.search(r'"[^"\n]{1,60}"\s*:', cand):
                                        is_json_like = True
                            if is_json_like:
                                spans.append((i, j + 1))
                                i = j
                            break
                j += 1
        i += 1
    return spans


def _segment_prompt(prompt: str) -> list[_Segment]:
    """Partition `prompt` into immutable `protected` segments and editable `prose` segments."""
    if not prompt:
        return []

    # Layer 1: fenced code blocks
    raw_blocks: list[_Segment] = []
    pos = 0
    for m in _FENCED_CODE_RE.finditer(prompt):
        if m.start() > pos:
            raw_blocks.append(_Segment("prose", prompt[pos : m.start()]))
        raw_blocks.append(_Segment("protected", m.group(0)))
        pos = m.end()
    if pos < len(prompt):
        raw_blocks.append(_Segment("prose", prompt[pos:]))

    # Layer 2: balanced JSON object / schema blocks inside remaining prose
    json_split: list[_Segment] = []
    for seg in raw_blocks:
        if seg.kind == "protected":
            json_split.append(seg)
            continue
        jspans = _find_json_spans(seg.text)
        if not jspans:
            json_split.append(seg)
            continue
        cur = 0
        for s_idx, e_idx in jspans:
            if s_idx > cur:
                json_split.append(_Segment("prose", seg.text[cur:s_idx]))
            json_split.append(_Segment("protected", seg.text[s_idx:e_idx]))
            cur = e_idx
        if cur < len(seg.text):
            json_split.append(_Segment("prose", seg.text[cur:]))

    # Layer 3: inline code, paths, URLs, XML tags, quoted literals, identifiers, numbers
    final_segs: list[_Segment] = []
    for seg in json_split:
        if seg.kind == "protected":
            final_segs.append(seg)
            continue
        cur = 0
        for m in _INLINE_PROTECTED_RE.finditer(seg.text):
            if m.start() > cur:
                final_segs.append(_Segment("prose", seg.text[cur : m.start()]))
            final_segs.append(_Segment("protected", m.group(0)))
            cur = m.end()
        if cur < len(seg.text):
            final_segs.append(_Segment("prose", seg.text[cur:]))

    return final_segs


def extract_protected_spans(prompt: str) -> list[str]:
    """Return the exact ordered list of protected spans in `prompt`."""
    return [seg.text for seg in _segment_prompt(prompt) if seg.kind == "protected"]


def verify_protected_invariants(original: str, perturbed: str) -> bool:
    """Verify that every protected span in `original` appears identically in `perturbed`."""
    orig_protected = extract_protected_spans(original)
    if not orig_protected:
        return True
    pert_protected = extract_protected_spans(perturbed)
    # Exact multiset and order preservation guarantees zero corruption, splitting, or duplication
    return orig_protected == pert_protected


def _safe_prose_words_in_segment(text: str) -> list[tuple[int, int, str]]:
    """Return `(start, end, word)` for safe natural-language prose words in a prose segment."""
    out: list[tuple[int, int, str]] = []
    for m in _PROSE_WORD_RE.finditer(text):
        w = m.group(0)
        if w.lower() in _LOGIC_SENSITIVE_WORDS:
            continue
        # Ensure word is not glued to math/code punctuation on either side
        before = text[m.start() - 1] if m.start() > 0 else " "
        after = text[m.end()] if m.end() < len(text) else " "
        if before in (" ", "\t", "\n", "(", "[", "\r") and after in (" ", "\t", "\n", ",", ".", ";", ":", ")", "]", "?", "!", "\r"):
            out.append((m.start(), m.end(), w))
    return out


def _safe_insertion_offsets(text: str) -> list[int]:
    """Return whitespace boundary offsets strictly inside a prose segment."""
    offsets: list[int] = []
    # Match single spaces between prose characters (never inside indentation or newlines)
    for m in re.finditer(r"(?<=[A-Za-z,;:]) (?=[A-Za-z])", text):
        offsets.append(m.start())
    return offsets


def _apply_structural_framing(prompt: str, variant_idx: int) -> str:
    prefix, suffix = _STRUCTURAL_FRAMINGS[variant_idx % len(_STRUCTURAL_FRAMINGS)]
    return f"{prefix}{prompt}{suffix}"


def _perturb_token_insert(
    prompt: str,
    rng: random.Random,
    *,
    num_inserts: int = 1,
) -> str | None:
    """PHOTON Table 5 `Token-Insert`: sample a safe prose token and insert at a safe prose boundary."""
    segs = _segment_prompt(prompt)
    token_pool: list[str] = []
    insert_sites: list[tuple[int, int]] = []

    for idx, seg in enumerate(segs):
        if seg.kind != "prose":
            continue
        for _, _, w in _safe_prose_words_in_segment(seg.text):
            token_pool.append(w)
        for off in _safe_insertion_offsets(seg.text):
            insert_sites.append((idx, off))

    if not token_pool or not insert_sites:
        return None

    # Apply `num_inserts` insertions (Table 5 standard is 1 token)
    for _attempt in range(8):
        mut_texts = [s.text for s in segs]
        chosen_sites = sorted(
            rng.sample(insert_sites, k=min(max(1, num_inserts), len(insert_sites))),
            reverse=True,
        )
        for seg_idx, off in chosen_sites:
            tok = rng.choice(token_pool)
            t = mut_texts[seg_idx]
            mut_texts[seg_idx] = t[:off] + " " + tok + t[off:]
        candidate = "".join(mut_texts)
        if candidate != prompt and verify_protected_invariants(prompt, candidate):
            return candidate
    return None


def _perturb_span_insert(
    prompt: str,
    rng: random.Random,
    *,
    max_span_tokens: int = 15,
) -> str | None:
    """PHOTON Table 5 `Span-Insert`: copy a contiguous 1..15-token prose span to a safe prose boundary."""
    segs = _segment_prompt(prompt)
    max_span = max(1, min(15, int(max_span_tokens)))

    prose_word_lists: list[tuple[int, list[tuple[int, int, str]]]] = []
    insert_sites: list[tuple[int, int]] = []

    for idx, seg in enumerate(segs):
        if seg.kind != "prose":
            continue
        words = _safe_prose_words_in_segment(seg.text)
        if words:
            prose_word_lists.append((idx, words))
        for off in _safe_insertion_offsets(seg.text):
            insert_sites.append((idx, off))

    if not prose_word_lists or not insert_sites:
        return None

    weights = [len(wlist) for _, wlist in prose_word_lists]
    for _attempt in range(8):
        seg_idx_src, wlist = rng.choices(prose_word_lists, weights=weights, k=1)[0]
        # Sample contiguous span length in [1, min(max_span, len(wlist))]
        upper = min(max_span, len(wlist))
        span_len = rng.randint(min(2, upper), upper)
        start_w = rng.randint(0, len(wlist) - span_len)
        span_words = [w for _, _, w in wlist[start_w : start_w + span_len]]
        span_text = " ".join(span_words)
        if not span_text:
            continue

        seg_idx_dst, off = rng.choice(insert_sites)
        mut_texts = [s.text for s in segs]
        t = mut_texts[seg_idx_dst]
        mut_texts[seg_idx_dst] = t[:off] + " " + span_text + t[off:]
        candidate = "".join(mut_texts)
        if candidate != prompt and verify_protected_invariants(prompt, candidate):
            return candidate
    return None


@dataclass(frozen=True)
class PerturbedVariant:
    """One parallel query variant generated by PHOTON Table-5 diversification."""

    index: int
    strategy: str
    prompt: str
    seed: int
    protected_spans_preserved: bool


def photon_perturb_prompt(
    prompt: str,
    *,
    strategy: str = "span_insert",
    seed: int = 42,
    max_span_tokens: int = 15,
    variant_index: int = 1,
    paraphrase_fn: Callable[[str, int], str] | None = None,
) -> str:
    """Apply a single PHOTON Table-5 perturbation to `prompt` with strict guardrails.

    Supported strategies:
      - `"original"` / `"none"`: returns `prompt` unchanged.
      - `"token_insert"`: PHOTON Table-5 Token-Insert in safe prose regions.
      - `"span_insert"`: PHOTON Table-5 Span-Insert (up to 15 tokens) in safe prose regions.
      - `"paraphrase"` / `"framing"`: optional `paraphrase_fn` with invariant verification,
        or deterministic semantic-preserving structural framing.

    Guaranteed invariant: fenced code blocks, inline code, JSON schemas/literals,
    exact identifiers, file paths, URLs, and numbers are NEVER modified or split.
    Falls back cleanly to deterministic structural framing when a prompt has no
    safe prose region (e.g., pure code or pure JSON).
    """
    strat = str(strategy or "span_insert").strip().lower()
    if strat in ("original", "none", "identity") or not prompt:
        return prompt

    rng = random.Random(int(seed))

    if strat == "token_insert":
        cand = _perturb_token_insert(prompt, rng)
        if cand is not None:
            return cand
        return _apply_structural_framing(prompt, variant_index)

    if strat == "span_insert":
        cand = _perturb_span_insert(prompt, rng, max_span_tokens=max_span_tokens)
        if cand is not None:
            return cand
        # Secondary fallback to token_insert before structural framing
        cand2 = _perturb_token_insert(prompt, rng)
        if cand2 is not None:
            return cand2
        return _apply_structural_framing(prompt, variant_index)

    if strat in ("paraphrase", "framing"):
        if paraphrase_fn is not None:
            try:
                rewritten = paraphrase_fn(prompt, variant_index)
                if (
                    isinstance(rewritten, str)
                    and rewritten.strip()
                    and rewritten != prompt
                    and verify_protected_invariants(prompt, rewritten)
                ):
                    return rewritten
            except Exception:
                pass
        return _apply_structural_framing(prompt, variant_index)

    raise ValueError(f"Unknown PHOTON perturbation strategy: {strategy!r}")


def build_perturbed_variants_with_meta(
    prompt: str,
    n: int = 5,
    *,
    strategy: str = "mixed",
    seed: int = 42,
    max_span_tokens: int = 15,
    paraphrase_fn: Callable[[str, int], str] | None = None,
) -> list[PerturbedVariant]:
    """Generate `n` deterministic parallel variants `[q_0, q~_1, ..., q~_{n-1}]` with metadata.

    Per PHOTON ACL 2026 Table 5, index 0 is ALWAYS the exact unmodified original prompt `q_0 = q`.
    """
    count = max(1, int(n))
    strat = str(strategy or "mixed").strip().lower()
    mixed_cycle = ("span_insert", "token_insert", "span_insert", "paraphrase", "token_insert")

    # Derive stable base seed blended with prompt hash for determinism across runs
    digest = int(hashlib.blake2b(prompt.encode("utf-8", errors="ignore"), digest_size=4).hexdigest(), 16)
    base_seed = (int(seed) * 2654435761 ^ digest) & 0xFFFFFFFF

    variants: list[PerturbedVariant] = [
        PerturbedVariant(
            index=0,
            strategy="original",
            prompt=prompt,
            seed=base_seed,
            protected_spans_preserved=True,
        )
    ]
    seen_prompts = {prompt}

    for i in range(1, count):
        lane_strat = mixed_cycle[(i - 1) % len(mixed_cycle)] if strat in ("mixed", "auto", "1", "true") else strat
        lane_seed = (base_seed + i * 104729) & 0xFFFFFFFF

        chosen_prompt = prompt
        chosen_strat = lane_strat
        for retry in range(4):
            cand = photon_perturb_prompt(
                prompt,
                strategy=lane_strat,
                seed=lane_seed + retry * 9973,
                max_span_tokens=max_span_tokens,
                variant_index=i + retry,
                paraphrase_fn=paraphrase_fn,
            )
            if cand not in seen_prompts and verify_protected_invariants(prompt, cand):
                chosen_prompt = cand
                break
        else:
            # Ensure distinct variant even on ultra-short/code-only prompts
            chosen_prompt = _apply_structural_framing(prompt, i - 1)
            chosen_strat = "paraphrase"

        seen_prompts.add(chosen_prompt)
        variants.append(
            PerturbedVariant(
                index=i,
                strategy=chosen_strat,
                prompt=chosen_prompt,
                seed=lane_seed,
                protected_spans_preserved=verify_protected_invariants(prompt, chosen_prompt),
            )
        )

    return variants


def build_perturbed_variants(
    prompt: str,
    n: int = 5,
    *,
    strategy: str = "mixed",
    seed: int = 42,
    max_span_tokens: int = 15,
    paraphrase_fn: Callable[[str, int], str] | None = None,
) -> list[str]:
    """Generate `n` parallel query strings `[q_0, q~_1, ..., q~_{n-1}]` per PHOTON Table 5."""
    return [
        v.prompt
        for v in build_perturbed_variants_with_meta(
            prompt,
            n=n,
            strategy=strategy,
            seed=seed,
            max_span_tokens=max_span_tokens,
            paraphrase_fn=paraphrase_fn,
        )
    ]


def aggregate_self_consistency(
    answers: Sequence[str],
    *,
    scores: Sequence[float] | None = None,
    mode: str = "majority",
) -> dict[str, Any]:
    """Aggregate parallel self-consistency answers via majority vote or Table-5 max-logprob.

    - `mode="majority"`: majority count across valid answers, tie-broken by best score (logprob)
      then earliest lane (favoring `q_0`).
    - `mode="max_logprob"`: PHOTON Table 5 exact rule `argmax_y max_i log p(y | q_i)`.
    """
    valid: list[tuple[int, str, float]] = []
    for idx, ans in enumerate(answers):
        clean = str(ans or "").strip()
        if not clean:
            continue
        sc = float(scores[idx]) if (scores is not None and idx < len(scores) and scores[idx] is not None) else 0.0
        valid.append((idx, clean, sc))

    if not valid:
        return {
            "winner": "",
            "votes": {},
            "unique_answers": 0,
            "total_valid": 0,
            "agreement_ratio": 0.0,
        }

    counts = Counter(ans for _, ans, _ in valid)
    best_score_by_ans: dict[str, float] = {}
    first_idx_by_ans: dict[str, int] = {}
    for idx, ans, sc in valid:
        if ans not in best_score_by_ans or sc > best_score_by_ans[ans]:
            best_score_by_ans[ans] = sc
        if ans not in first_idx_by_ans:
            first_idx_by_ans[ans] = idx

    if mode == "max_logprob" and scores is not None:
        winner = max(
            counts.keys(),
            key=lambda a: (best_score_by_ans[a], counts[a], -first_idx_by_ans[a]),
        )
    else:
        winner = max(
            counts.keys(),
            key=lambda a: (counts[a], best_score_by_ans[a], -first_idx_by_ans[a]),
        )

    return {
        "winner": winner,
        "votes": dict(counts),
        "unique_answers": len(counts),
        "total_valid": len(valid),
        "agreement_ratio": round(counts[winner] / len(valid), 4),
    }


# ---------------------------------------------------------------------------
# Part C: Clean-Room Byte-Engram (F_{2^61-1}) + 2-Hop Proximity + Boundary
#         Snapping + KKT Water-Filling Context Retrieval & Compaction
# ---------------------------------------------------------------------------

MERSENNE_61: int = (1 << 61) - 1
ENGRAM_HASH_BASE: int = 1315423911  # fixed odd base in (256, 2^61 - 2)
_FP40_MASK: int = (1 << 40) - 1
_BLK24_MASK: int = (1 << 24) - 1

_ENGRAM_STOPWORDS: frozenset[str] = frozenset(
    {
        "self", "none", "true", "false", "return", "import", "from", "class",
        "elif", "else", "while", "break", "continue", "pass", "with", "yield",
        "lambda", "raise", "except", "finally", "assert", "global", "nonlocal",
        "async", "await", "const", "function", "public", "private", "static",
        "void", "string", "number", "boolean", "null", "undefined", "struct",
        "this", "that", "what", "when", "where", "which", "whose", "whom",
        "were", "been", "have", "does", "about", "after", "before", "between",
        "into", "over", "under", "their", "there", "these", "those", "would",
        "could", "should", "based", "only", "following", "document", "passage",
        "question", "answer", "text", "provided", "given", "also", "more",
        "most", "some", "such", "than", "then", "them", "they", "very", "will",
        "your", "other", "according", "many", "much", "mentioned", "explain",
        "describe", "provide", "read", "above", "against", "among", "because",
        "both", "during", "each", "same", "through", "within", "without",
        "code", "file", "line", "value", "type", "name", "list", "dict",
        "exact", "reply", "find", "show", "tell",
    }
)

_ENGRAM_TERM_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./:-]{2,63}")
_ENGRAM_DEF_RE = re.compile(
    r"(?:^|\n)[ \t]*(?:(?:async[ \t]+)?def|class|struct|interface|fn|pub[ \t]+fn|type|enum)\s+([A-Za-z_][A-Za-z0-9_]{2,63})"
)
_ENGRAM_SENT_END = frozenset(".?!:\n\r")


def _flatten_msg_for_engram(msg: dict[str, Any]) -> str:
    content = msg.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                txt = item.get("text") or item.get("content") or item.get("input") or ""
                if isinstance(txt, str) and txt:
                    parts.append(txt)
                else:
                    parts.append(json.dumps(item, ensure_ascii=False, default=str)[:1200])
            elif isinstance(item, str):
                parts.append(item)
        return "\n".join(parts)
    if content is None:
        return ""
    return str(content)


def poly_hash_f61(data: bytes, base: int = ENGRAM_HASH_BASE) -> int:
    """Polynomial hash over Mersenne prime field F_{2^61 - 1} with non-zero byte shift (b + 1)."""
    acc = 0
    mod = MERSENNE_61
    for b in data:
        acc = (acc * base + (b + 1)) % mod
    return acc


def rolling_hashes_f61(data: bytes, window: int, base: int = ENGRAM_HASH_BASE) -> list[int]:
    """O(L) rolling polynomial hashes over F_{2^61 - 1} for contiguous w-byte windows."""
    n = len(data)
    if window <= 0 or n < window:
        return []
    mod = MERSENNE_61
    base_pow = pow(base, window - 1, mod)
    h = 0
    for i in range(window):
        h = (h * base + (data[i] + 1)) % mod
    out = [h]
    for i in range(window, n):
        lead = (data[i - window] + 1) * base_pow % mod
        h = ((h - lead) * base + (data[i] + 1)) % mod
        out.append(h)
    return out


def pack_engram_entry(fingerprint_hash: int, block_id: int) -> int:
    """Pack (40-bit fingerprint << 24) | 24-bit block_id into a single 64-bit integer."""
    return ((fingerprint_hash & _FP40_MASK) << 24) | (block_id & _BLK24_MASK)


def unpack_engram_entry(packed: int) -> tuple[int, int]:
    """Unpack 64-bit engram entry into (40-bit fingerprint, 24-bit block_id)."""
    return (packed >> 24) & _FP40_MASK, packed & _BLK24_MASK


def _is_salient_entity(raw: str, start: int, tok: str) -> bool:
    """Detect code identifiers, numbers, paths, acronyms, or mid-sentence proper nouns."""
    if "_" in tok or "/" in tok or "." in tok or "-" in tok or ":" in tok:
        return True
    if any(ch.isdigit() for ch in tok):
        return True
    if any(ch.isupper() for ch in tok[1:]):  # CamelCase or ALLCAPS
        return True
    if tok and tok[0].isupper():
        j = start - 1
        while j >= 0 and raw[j] in (" ", "\t"):
            j -= 1
        if j < 0 or raw[j] in _ENGRAM_SENT_END:
            return False
        return True
    return False


def extract_query_terms(text: str, *, max_terms: int = 32) -> list[tuple[str, float]]:
    """Extract deduplicated (term, salience_weight) pairs from a query or text block."""
    if not text:
        return []
    seen: dict[str, float] = {}
    for m in _ENGRAM_TERM_RE.finditer(text):
        raw_tok = m.group(0).strip(".:/-")
        if len(raw_tok) < 3:
            continue
        low = raw_tok.lower()
        if low in _ENGRAM_STOPWORDS:
            continue
        salient = _is_salient_entity(text, m.start(), raw_tok)
        weight = 2.0 if salient else 1.0
        if any(ch.isdigit() for ch in raw_tok) and any(ch.isalpha() for ch in raw_tok):
            weight = 2.6  # code token / vault ID / version / hex-like key
        elif "_" in raw_tok or "/" in raw_tok:
            weight = 2.4
        # Keep exact-case salient token AND lowercase fold if different
        if raw_tok not in seen or weight > seen[raw_tok]:
            seen[raw_tok] = weight
        if low != raw_tok and (low not in seen or weight * 0.85 > seen[low]):
            seen[low] = weight * 0.85
    ranked = sorted(seen.items(), key=lambda kv: (-kv[1], -len(kv[0]), kv[0]))
    return ranked[:max_terms]


class ByteEngramIndex:
    """Tokenizer-agnostic exact Byte-Engram index over F_{2^61 - 1} with 64-bit packed postings.

    Indexes:
      1. Exact w-byte rolling fingerprints (for substring/code/UTF-8 needle matching)
         packed as `(40-bit fp << 24) | 24-bit block_id`.
      2. Salient identifier / entity terms (exact + case-folded) with IDF weighting.
      3. Code definition-site boosts (`def`, `class`, `struct`, `interface`, `fn`, `type`).
    """

    def __init__(
        self,
        blocks: Sequence[str],
        *,
        window_bytes: int = 12,
        stride_bytes: int = 4,
        base: int = ENGRAM_HASH_BASE,
        max_df_ratio: float = 0.65,
    ) -> None:
        import bisect

        self.blocks: list[str] = list(blocks)
        self.num_blocks: int = len(self.blocks)
        self.window_bytes: int = max(4, int(window_bytes))
        self.stride_bytes: int = max(1, int(stride_bytes))
        self.base: int = int(base)
        self.max_df_ratio: float = float(max_df_ratio)

        # Packed 64-bit sorted array for exact byte-window lookup
        packed_set: set[int] = set()
        self._term_postings: dict[str, set[int]] = {}
        self._def_postings: dict[str, set[int]] = {}

        for bid, blk in enumerate(self.blocks):
            bdata = blk.encode("utf-8", errors="ignore")
            if len(bdata) >= self.window_bytes:
                rhashes = rolling_hashes_f61(bdata, self.window_bytes, base=self.base)
                for off in range(0, len(rhashes), self.stride_bytes):
                    packed_set.add(pack_engram_entry(rhashes[off], bid))
                # Always include the final window of each block so end-of-block needles are indexed
                if rhashes:
                    packed_set.add(pack_engram_entry(rhashes[-1], bid))

            # Identifier / entity terms
            for m in _ENGRAM_TERM_RE.finditer(blk):
                raw_tok = m.group(0).strip(".:/-")
                if len(raw_tok) < 3:
                    continue
                low = raw_tok.lower()
                if low in _ENGRAM_STOPWORDS:
                    continue
                self._term_postings.setdefault(raw_tok, set()).add(bid)
                if low != raw_tok:
                    self._term_postings.setdefault(low, set()).add(bid)

            # Code definition sites
            for dm in _ENGRAM_DEF_RE.finditer(blk):
                sym = dm.group(1)
                if sym:
                    self._def_postings.setdefault(sym, set()).add(bid)
                    self._def_postings.setdefault(sym.lower(), set()).add(bid)

        self.packed_entries: list[int] = sorted(packed_set)
        self._bisect = bisect

    def lookup_fingerprint(self, fp40: int) -> list[int]:
        """Binary-search all block IDs containing the 40-bit fingerprint in O(log E + hits)."""
        fp40 = fp40 & _FP40_MASK
        lo_key = fp40 << 24
        hi_key = (fp40 << 24) | _BLK24_MASK
        idx = self._bisect.bisect_left(self.packed_entries, lo_key)
        out: list[int] = []
        n = len(self.packed_entries)
        while idx < n and self.packed_entries[idx] <= hi_key:
            out.append(self.packed_entries[idx] & _BLK24_MASK)
            idx += 1
        return out

    def _idf(self, df: int) -> float:
        import math

        if df <= 0 or self.num_blocks <= 0:
            return 0.0
        return math.log((self.num_blocks + 1.0) / (df + 0.5)) + 1.0

    def score_blocks_detailed(self, query_text: str) -> dict[str, Any]:
        """Return base block scores + per-term postings for 2-hop proximity & uncovered-term rescue."""
        scores = [0.0] * self.num_blocks
        term_postings: dict[str, list[int]] = {}
        terms = extract_query_terms(query_text)
        if not self.num_blocks:
            return {"scores": scores, "term_postings": term_postings, "query_terms": [t for t, _ in terms]}

        df_cap = max(3, int(self.num_blocks * self.max_df_ratio)) if self.num_blocks >= 6 else self.num_blocks

        # 1. Exact term + definition-site scoring with IDF
        for term, sal_w in terms:
            hits = self._term_postings.get(term)
            if not hits:
                continue
            df = len(hits)
            if df > df_cap and sal_w < 2.2:
                continue
            idf = self._idf(df)
            sorted_hits = sorted(hits)
            term_postings[term] = sorted_hits
            def_hits = self._def_postings.get(term, set())
            for bid in sorted_hits:
                boost = 1.65 if bid in def_hits else 1.0
                scores[bid] += sal_w * idf * boost

        # 2. Exact byte-engram rolling fingerprint hits (catches arbitrary substrings / UTF-8 / punctuation!)
        q_bytes = query_text.encode("utf-8", errors="ignore")
        if len(q_bytes) >= self.window_bytes:
            q_hashes = rolling_hashes_f61(q_bytes, self.window_bytes, base=self.base)
            seen_fp: set[int] = set()
            for h in q_hashes:
                fp40 = h & _FP40_MASK
                if fp40 in seen_fp:
                    continue
                seen_fp.add(fp40)
                matched_bids = self.lookup_fingerprint(fp40)
                if matched_bids and len(matched_bids) <= df_cap:
                    idf = self._idf(len(matched_bids))
                    for bid in matched_bids:
                        scores[bid] += 0.45 * idf

        # Also hash long salient terms directly if >= window_bytes
        for term, sal_w in terms:
            tb = term.encode("utf-8", errors="ignore")
            if len(tb) >= self.window_bytes:
                fp40 = poly_hash_f61(tb[: self.window_bytes], base=self.base) & _FP40_MASK
                matched_bids = self.lookup_fingerprint(fp40)
                if matched_bids and len(matched_bids) <= df_cap:
                    idf = self._idf(len(matched_bids))
                    for bid in matched_bids:
                        scores[bid] += 0.9 * sal_w * idf

        return {
            "scores": scores,
            "term_postings": term_postings,
            "query_terms": [t for t, _ in terms],
        }

    def score_blocks(self, query_text: str) -> list[float]:
        """Compute exact Byte-Engram + IDF + definition-site relevance score per block."""
        return self.score_blocks_detailed(query_text)["scores"]


def two_hop_proximity_boost(
    base_scores: Sequence[float],
    term_postings: dict[str, Sequence[int]],
    *,
    proximity_radius: int = 2,
    synergy_weight: float = 0.85,
    two_hop_decay: float = 0.40,
    top_k_budget: int | None = None,
) -> tuple[list[float], list[str]]:
    """Multi-Term Proximity Synergy (2-hop bridge) + Zero-Regression Uncovered-Term Rescue.

    1. Multi-term synergy: blocks where >= 2 distinct query terms land within `proximity_radius`
       blocks receive a super-linear co-occurrence bonus (and bridge neighbors receive decayed
       2-hop credit so multi-paragraph code/reasoning chains stay connected).
    2. Uncovered-term rescue: if a rare query term has valid postings but none of its blocks
       would land in the top `top_k_budget`, its highest-scoring block is lifted so secondary
       entities in multi-hop queries are never silently dropped!
    """
    n = len(base_scores)
    scores = [float(s) for s in base_scores]
    if n == 0 or not term_postings:
        return scores, []

    # Collapse case-variants so ("Foo", "foo") count as one logical term
    canonical_postings: dict[str, set[int]] = {}
    for term, bids in term_postings.items():
        key = term.lower()
        canonical_postings.setdefault(key, set()).update(int(b) for b in bids if 0 <= int(b) < n)

    block_terms: list[set[str]] = [set() for _ in range(n)]
    for cname, bids in canonical_postings.items():
        for b in bids:
            block_terms[b].add(cname)

    # 1. Multi-term proximity synergy & 2-hop bridging
    rad = max(0, int(proximity_radius))
    for b in range(n):
        lo = max(0, b - rad)
        hi = min(n, b + rad + 1)
        window_terms: set[str] = set()
        for nb in range(lo, hi):
            window_terms.update(block_terms[nb])
        distinct_here = len(block_terms[b])
        distinct_win = len(window_terms)
        if distinct_win >= 2:
            # Direct multi-term hit gets full synergy; adjacent bridge gets decayed 2-hop boost
            if distinct_here >= 2:
                scores[b] += synergy_weight * (distinct_here - 1) * (1.0 + 0.25 * (distinct_win - distinct_here))
            elif distinct_here == 1:
                scores[b] += synergy_weight * 0.65 * (distinct_win - 1)
            else:
                # Empty gap block sitting directly between two matched entities (2-hop bridge)
                left_has = any(block_terms[j] for j in range(lo, b))
                right_has = any(block_terms[j] for j in range(b + 1, hi))
                if left_has and right_has:
                    scores[b] += synergy_weight * two_hop_decay * (distinct_win - 1)

    # 2. Zero-Regression Uncovered-Term Rescue
    rescued: list[str] = []
    if top_k_budget is not None and top_k_budget > 0 and len(canonical_postings) >= 2:
        ranked_idx = sorted(range(n), key=lambda i: (-scores[i], i))
        top_set = set(ranked_idx[:top_k_budget])
        floor_score = scores[ranked_idx[min(top_k_budget - 1, n - 1)]] if ranked_idx else 0.0
        # Sort rarest terms first
        rare_terms = sorted(canonical_postings.items(), key=lambda kv: (len(kv[1]), kv[0]))
        for cname, bids in rare_terms:
            if not bids or (bids & top_set):
                continue
            best_bid = max(bids, key=lambda b: (scores[b], -b))
            lift = max(0.0, floor_score - scores[best_bid]) + 0.15
            scores[best_bid] += lift
            top_set.add(best_bid)
            rescued.append(cname)

    return scores, rescued


def snap_span_to_boundary(
    text: str,
    start: int,
    end: int,
    *,
    halo: int = 180,
) -> tuple[int, int]:
    """Snap character span `[start, end)` to clean paragraph/code-block/sentence boundaries within `halo`.

    Prevents slicing functions, classes, JSON objects, headings, or sentences in half.
    """
    n = len(text)
    s = max(0, min(int(start), n))
    e = max(s, min(int(end), n))
    if n == 0 or halo <= 0:
        return s, e

    lo_lim = max(0, s - int(halo))
    hi_lim = min(n, e + int(halo))

    # Snap start backward to nearest blank line, def/class header, newline, or sentence end
    new_s = s
    if s > 0:
        prefix_win = text[lo_lim:s]
        dbl_nl = prefix_win.rfind("\n\n")
        if dbl_nl != -1:
            new_s = lo_lim + dbl_nl + 2
        else:
            nl = prefix_win.rfind("\n")
            if nl != -1:
                new_s = lo_lim + nl + 1
            else:
                for pos in range(s - 1, lo_lim - 1, -1):
                    if text[pos] in ".?!;":
                        new_s = pos + 1
                        while new_s < s and text[new_s] in (" ", "\t"):
                            new_s += 1
                        break

    # Snap end forward to nearest blank line, newline, or sentence boundary
    new_e = e
    if e < n:
        suffix_win = text[e:hi_lim]
        dbl_nl = suffix_win.find("\n\n")
        if dbl_nl != -1:
            new_e = e + dbl_nl
        else:
            nl = suffix_win.find("\n")
            if nl != -1:
                new_e = e + nl
            else:
                for off, ch in enumerate(suffix_win):
                    if ch in ".?!;":
                        new_e = e + off + 1
                        break

    return new_s, max(new_s, new_e)


def kkt_water_filling_budget(
    scores: Sequence[float],
    total_budget: int,
    *,
    min_alloc: int = 0,
    max_alloc: Sequence[int] | int | None = None,
    sharp_temp: float = 1.0,
) -> list[int]:
    """Exact convex KKT Water-Filling budget allocator over blocks.

    Solves the strictly concave utility maximization:
        max_{a_i}  sum_i  w_i * log(a_i + eps)
        s.t.       min_i <= a_i <= max_i,   sum_i a_i <= total_budget
    where `w_i = max(0, score_i)^sharp_temp` (with uniform fallback when all scores == 0).
    KKT stationarity gives exact water-filling `a_i(lambda) = clip(w_i / lambda - eps, min_i, max_i)`,
    found via monotone bisection on `lambda > 0`:
      - Sharp needle scores -> concentrates budget onto the peak blocks.
      - Flat summarization scores -> distributes budget evenly across all blocks.
      - Strictly satisfies `sum(alloc) <= total_budget` with zero ad-hoc entropy switches!
    """
    n = len(scores)
    budget = max(0, int(total_budget))
    if n == 0 or budget == 0:
        return [0] * n

    if isinstance(max_alloc, int):
        caps = [max(0, int(max_alloc))] * n
    elif max_alloc is not None:
        caps = [max(0, int(c)) for c in max_alloc]
        if len(caps) != n:
            raise ValueError(f"max_alloc length {len(caps)} != scores length {n}")
    else:
        caps = [budget] * n

    floors = [min(max(0, int(min_alloc)), caps[i]) for i in range(n)]
    if sum(floors) >= budget:
        # Scale floors proportionally if total floor exceeds budget
        alloc = [0] * n
        rem = budget
        for i in range(n):
            take = min(floors[i], rem)
            alloc[i] = take
            rem -= take
            if rem <= 0:
                break
        return alloc

    if sum(caps) <= budget:
        return list(caps)

    temp = max(0.1, float(sharp_temp))
    raw_pos = [max(0.0, float(s)) for s in scores]
    max_s = max(raw_pos)
    if max_s <= 1e-12:
        # Flat/zero scores -> uniform global summarization water-filling
        weights = [1.0] * n
    else:
        # Normalize and raise to sharp_temp while keeping tiny baseline only if distribution is nearly flat
        norm = [s / max_s for s in raw_pos]
        weights = [v ** temp for v in norm]

    sum_w = sum(weights)
    if sum_w <= 1e-12:
        weights = [1.0] * n
        sum_w = float(n)

    # KKT bisection on Lagrange multiplier lam > 0: a_i(lam) = clip(w_i / lam, floor_i, cap_i)
    eps = 1e-9
    lo = 0.0
    hi = max(weights) / max(1.0, float(min(c for c in caps if c > 0) if any(c > 0 for c in caps) else 1)) + 1.0
    # Ensure hi yields allocation <= budget
    while sum(min(caps[i], max(floors[i], weights[i] / hi)) for i in range(n)) > budget:
        hi *= 2.0
    # Ensure lo yields allocation >= budget
    lo = hi
    while lo > 1e-12 and sum(min(caps[i], max(floors[i], weights[i] / lo)) for i in range(n)) < budget:
        lo *= 0.5

    for _ in range(60):
        mid = 0.5 * (lo + hi)
        tot = sum(min(caps[i], max(floors[i], weights[i] / max(mid, eps))) for i in range(n))
        if tot > budget:
            lo = mid
        else:
            hi = mid

    cont = [min(float(caps[i]), max(float(floors[i]), weights[i] / max(hi, eps))) for i in range(n)]
    alloc = [int(v) for v in cont]
    rem = budget - sum(alloc)
    if rem > 0:
        # Distribute remaining integer budget by largest fractional remainder (then highest weight)
        order = sorted(
            (i for i in range(n) if alloc[i] < caps[i] and weights[i] > 0.0),
            key=lambda i: (-(cont[i] - alloc[i]), -weights[i], i),
        )
        for i in order:
            if rem <= 0:
                break
            if alloc[i] < caps[i]:
                alloc[i] += 1
                rem -= 1
    return alloc


def chunk_text_for_engram(text: str, *, block_chars: int = 1200) -> list[str]:
    """Split a long document/codebase into boundary-respecting blocks of ~`block_chars`."""
    if not text:
        return []
    step = max(128, int(block_chars))
    n = len(text)
    if n <= step:
        return [text]
    blocks: list[str] = []
    pos = 0
    while pos < n:
        raw_end = min(n, pos + step)
        if raw_end < n:
            _, snapped_end = snap_span_to_boundary(text, pos, raw_end, halo=min(220, step // 3))
            end = snapped_end if snapped_end > pos else raw_end
        else:
            end = n
        blk = text[pos:end]
        if blk:
            blocks.append(blk)
        if end <= pos:
            break
        pos = end
    return blocks


def retrieve_query_evidence_spans(
    blocks: Sequence[str],
    query: str,
    *,
    total_char_budget: int = 4000,
    boundary_halo: int = 180,
    proximity_radius: int = 2,
    sharp_temp: float = 1.35,
    min_block_chars: int = 120,
) -> dict[str, Any]:
    """Run full clean-room Byte-Engram -> 2-Hop Proximity + Rescue -> KKT Water-Filling -> Boundary-Snapped packing."""
    blk_list = list(blocks)
    n = len(blk_list)
    if n == 0 or total_char_budget <= 0:
        return {
            "evidence_text": "",
            "selected_blocks": [],
            "allocations": [],
            "query_terms": [],
            "rescued_terms": [],
            "block_scores": [],
        }

    index = ByteEngramIndex(blk_list)
    det = index.score_blocks_detailed(query)
    approx_top_k = max(2, min(n, total_char_budget // max(min_block_chars * 2, 320)))
    boosted, rescued = two_hop_proximity_boost(
        det["scores"],
        det["term_postings"],
        proximity_radius=proximity_radius,
        top_k_budget=approx_top_k,
    )

    caps = [len(b) for b in blk_list]
    allocs = kkt_water_filling_budget(
        boosted,
        total_char_budget,
        min_alloc=0,
        max_alloc=caps,
        sharp_temp=sharp_temp,
    )

    # Extract chronological evidence spans, snapping sub-block slices cleanly to entity & line boundaries!
    selected_blocks: list[int] = []
    rendered_parts: list[str] = []
    q_terms = det["query_terms"]
    used = 0
    for bid, alloc in enumerate(allocs):
        if alloc < min(min_block_chars, len(blk_list[bid])):
            continue
        blk = blk_list[bid]
        if alloc >= len(blk):
            excerpt = blk.strip()
        else:
            # Center window around the best matched query term inside this block, then snap boundaries!
            blk_low = blk.lower()
            hit_pos = -1
            for qt in q_terms:
                idx_q = blk.find(qt)
                if idx_q == -1:
                    idx_q = blk_low.find(qt.lower())
                if idx_q != -1:
                    hit_pos = idx_q
                    break
            if hit_pos == -1:
                s0, e0 = 0, alloc
            else:
                half = alloc // 2
                s0 = max(0, hit_pos - half)
                e0 = min(len(blk), s0 + alloc)
                s0 = max(0, e0 - alloc)
            s_snap, e_snap = snap_span_to_boundary(blk, s0, e0, halo=min(boundary_halo, max(40, alloc // 4)))
            # Keep within generous cap so total budget stays bounded
            if e_snap - s_snap > alloc + boundary_halo:
                e_snap = min(len(blk), s_snap + alloc + boundary_halo)
            excerpt = blk[s_snap:e_snap].strip()
        if not excerpt:
            continue
        remaining_budget = total_char_budget - used
        if remaining_budget <= 40:
            break
        if len(excerpt) > remaining_budget:
            _, cut_e = snap_span_to_boundary(excerpt, 0, remaining_budget, halo=0)
            excerpt = excerpt[: max(remaining_budget, cut_e)].rstrip()
        selected_blocks.append(bid)
        rendered_parts.append(f"[block {bid}]\n{excerpt}")
        used += len(excerpt) + 14

    return {
        "evidence_text": "\n\n".join(rendered_parts),
        "selected_blocks": selected_blocks,
        "allocations": allocs,
        "query_terms": q_terms,
        "rescued_terms": rescued,
        "block_scores": [round(s, 4) for s in boosted],
    }


def compact_text_with_engram(
    text: str,
    *,
    query: str = "",
    max_chars: int = 1600,
    block_chars: int = 320,
) -> str:
    """Query-aware RecGen + ByteEngram compaction for a single oversized turn or tool output.

    Preserves the opening head, the highest-scoring Byte-Engram blocks matching `query`,
    and the closing tail (typically stack traces / return values).
    """
    t = text or ""
    budget = max(256, int(max_chars))
    if len(t) <= budget:
        return t

    head_cap = min(budget // 4, 420)
    tail_cap = min(budget // 4, 420)
    mid_budget = max(128, budget - head_cap - tail_cap - 48)
    head = t[:head_cap].rstrip()
    tail = t[-tail_cap:].lstrip()
    middle = t[head_cap : max(head_cap, len(t) - tail_cap)]

    selected_mid = ""
    if middle and query and query.strip():
        blocks = chunk_text_for_engram(
            middle, block_chars=max(128, min(int(block_chars), mid_budget // 2 or 128))
        )
        if blocks:
            idx = ByteEngramIndex(blocks)
            scores = idx.score_blocks(query)
            ranked = [i for i in sorted(range(len(scores)), key=lambda j: -scores[j]) if scores[i] > 0.0]
            chosen_indices: list[int] = []
            used = 0
            for bi in ranked:
                btxt = blocks[bi].strip()
                if not btxt:
                    continue
                if used + len(btxt) + 6 > mid_budget and chosen_indices:
                    continue
                chosen_indices.append(bi)
                used += len(btxt) + 6
                if used >= mid_budget:
                    break
            if chosen_indices:
                chosen_indices.sort()
                selected_mid = "\n...\n".join(blocks[i].strip() for i in chosen_indices)[:mid_budget]

    if selected_mid:
        return f"{head}\n...[engram-rescued]...\n{selected_mid}\n...[tail]...\n{tail}"[: budget + 64]
    return f"{head}\n...[compacted {len(t) - len(head) - len(tail)} chars]...\n{tail}"[: budget + 64]
