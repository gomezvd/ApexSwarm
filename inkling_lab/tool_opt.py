"""Deterministic tool-call optimization, context fitting, early consensus, and KV-prefix helpers.

Pure Python 3.12 stdlib-only module designed for zero-latency execution on the
ApexSwarm hot path:
  1. `validate_code_tool_args`: Instant syntax/structure validation for code-writing tool calls.
  2. `estimate_messages_tokens` & `fit_request_to_context`: Conservative context estimation,
     non-mutating old tool-output compaction, and `max_tokens` clamping to prevent HTTP 500 overflows.
  3. `gather_tool_consensus`: Parallel lane runner with immediate early cancellation once
     `consensus_k` valid completions agree on an exact action signature.
  4. `concise_continuation_overrides` & `build_shared_prefix_web_messages`: Low-overhead
     continuation overrides and Zero-Copy KV-prefix-preserving web-draft message builders.
"""

from __future__ import annotations

import ast
import asyncio
from collections import Counter
from collections.abc import Awaitable, Callable
import json
import math
import os
import re
from typing import Any

# Tool-name classification substrings (matched case-insensitively).
_WRITE_TOOL_KEYWORDS: tuple[str, ...] = ("write", "create", "save")
_EDIT_TOOL_KEYWORDS: tuple[str, ...] = ("edit", "patch")

# Keys indicating a partial / diff / hunk edit rather than a full-file write.
_PARTIAL_EDIT_KEYS: frozenset[str] = frozenset(
    {
        "old_string",
        "old_str",
        "old_text",
        "old_content",
        "target_content",
        "search",
        "find",
        "diff",
        "patch",
        "hunks",
        "edits",
        "start_line",
        "end_line",
        "line_start",
        "line_end",
        "line",
        "lines",
        "replacement",
        "replacement_content",
        "replace",
        "replace_all",
        "insert_line",
        "before",
        "after",
    }
)

_PATH_KEYS: tuple[str, ...] = ("path", "file_path", "target_file", "filename", "filePath")
_CONTENT_KEYS: tuple[str, ...] = ("content", "code", "text", "new_content")

_JS_REGEX_KEYWORDS: frozenset[str] = frozenset(
    {
        "return",
        "throw",
        "case",
        "in",
        "of",
        "typeof",
        "void",
        "delete",
        "new",
        "yield",
        "await",
        "else",
        "do",
    }
)
_JS_REGEX_PREV_CHARS: frozenset[str] = frozenset("({[,;=!&|?:+-*%^~<>")
_JS_OPEN_TO_CLOSE: dict[str, str] = {"(": ")", "[": "]", "{": "}"}
_JS_CLOSE_TO_OPEN: dict[str, str] = {")": "(", "]": "[", "}": "{"}

_IMAGE_BLOCK_TOKENS: int = 672
_CHARS_PER_TOKEN: float = 3.4
_PER_MESSAGE_OVERHEAD_TOKENS: int = 6
_COMPACT_THRESHOLD_CHARS: int = 1200
_COMPACT_HEAD_CHARS: int = 400
_COMPACT_TAIL_CHARS: int = 300
_RECENT_TOOL_MSGS_KEEP: int = 2

_CONCISE_BUDGET_MAP: dict[str, int] = {
    "none": 0,
    "minimal": 64,
    "low": 256,
}
_DISABLE_ENV_VALUES: frozenset[str] = frozenset({"0", "false", "no", "off"})

DESIGN_SCHOOL_MARKER: str = "\n\n[DESIGN SCHOOL DIRECTIVE]\n"


def _find_regex_end_on_line(code: str, start: int) -> int:
    """Return index of closing `/` for a JS regex literal starting at `start`, or -1 if none."""
    n = len(code)
    i = start + 1
    in_class = False
    while i < n:
        ch = code[i]
        if ch == "\n" or ch == "\r":
            return -1
        if ch == "\\":
            i += 2
            continue
        if ch == "[":
            in_class = True
        elif ch == "]" and in_class:
            in_class = False
        elif ch == "/" and not in_class:
            return i
        i += 1
    return -1


def _check_js_delimiters(code: str) -> list[str]:
    """Fast O(N) pure-Python JS brace/paren/bracket balance checker outside strings/comments/regex."""
    errors: list[str] = []
    stack: list[tuple[str, int]] = []  # (open_token, line_no) where open_token in "(", "[", "{", "${"
    n = len(code)
    i = 0
    line = 1
    in_template = False
    prev_allows_regex = True

    while i < n:
        ch = code[i]

        if in_template:
            if ch == "\n":
                line += 1
                i += 1
                continue
            if ch == "\\":
                if i + 1 < n and code[i + 1] == "\n":
                    line += 1
                i += 2
                continue
            if ch == "`":
                in_template = False
                prev_allows_regex = False
                i += 1
                continue
            if ch == "$" and i + 1 < n and code[i + 1] == "{":
                stack.append(("${", line))
                in_template = False
                prev_allows_regex = True
                i += 2
                continue
            i += 1
            continue

        # Normal JS code mode
        if ch == "\n":
            line += 1
            i += 1
            continue
        if ch in " \t\r\f\v":
            i += 1
            continue

        # Comments and regex literals
        if ch == "/":
            nxt = code[i + 1] if i + 1 < n else ""
            if nxt == "/":
                # Single-line comment
                i += 2
                while i < n and code[i] != "\n":
                    i += 1
                continue
            if nxt == "*":
                # Multi-line comment
                start_line = line
                i += 2
                closed = False
                while i < n:
                    if code[i] == "\n":
                        line += 1
                        i += 1
                    elif code[i] == "*" and i + 1 < n and code[i + 1] == "/":
                        i += 2
                        closed = True
                        break
                    else:
                        i += 1
                if not closed:
                    errors.append(f"js syntax error line {start_line}: unclosed block comment")
                    return errors
                continue
            if prev_allows_regex:
                end_idx = _find_regex_end_on_line(code, i)
                if end_idx != -1:
                    i = end_idx + 1
                    # Skip regex flags
                    while i < n and code[i].isalpha():
                        i += 1
                    prev_allows_regex = False
                    continue
            prev_allows_regex = True
            i += 1
            continue

        # Single / double-quoted strings
        if ch in ("'", '"'):
            quote = ch
            start_line = line
            i += 1
            closed = False
            while i < n:
                c = code[i]
                if c == "\\":
                    if i + 1 < n and code[i + 1] == "\n":
                        line += 1
                    i += 2
                    continue
                if c == "\n":
                    break
                if c == quote:
                    i += 1
                    closed = True
                    break
                i += 1
            if not closed:
                errors.append(f"js syntax error line {start_line}: unclosed string literal")
                return errors
            prev_allows_regex = False
            continue

        # Template literal start
        if ch == "`":
            in_template = True
            i += 1
            continue

        # Delimiters
        if ch in _JS_OPEN_TO_CLOSE:
            stack.append((ch, line))
            prev_allows_regex = True
            i += 1
            continue

        if ch in _JS_CLOSE_TO_OPEN:
            if not stack:
                errors.append(f"js syntax error line {line}: unmatched closing '{ch}'")
                return errors
            top_tok, top_line = stack.pop()
            if ch == "}" and top_tok == "${":
                in_template = True
                i += 1
                continue
            expected_open = _JS_CLOSE_TO_OPEN[ch]
            if top_tok != expected_open:
                errors.append(
                    f"js syntax error line {line}: mismatched '{ch}' (opened '{top_tok}' at line {top_line})"
                )
                return errors
            prev_allows_regex = ch == "}"
            i += 1
            continue

        # Identifiers / keywords (to track prev_allows_regex accurately)
        if ch.isalpha() or ch in ("_", "$"):
            start_id = i
            i += 1
            while i < n and (code[i].isalnum() or code[i] in ("_", "$")):
                i += 1
            word = code[start_id:i]
            prev_allows_regex = word in _JS_REGEX_KEYWORDS
            continue

        # Numbers
        if ch.isdigit():
            i += 1
            while i < n and (code[i].isalnum() or code[i] in (".", "_")):
                i += 1
            prev_allows_regex = False
            continue

        # Operators / punctuation
        prev_allows_regex = ch in _JS_REGEX_PREV_CHARS
        i += 1

    if in_template:
        errors.append(f"js syntax error line {line}: unclosed template literal")
        return errors

    if stack:
        top_tok, top_line = stack[-1]
        errors.append(f"js syntax error line {top_line}: unclosed '{top_tok}'")

    return errors


def _validate_html(content: str) -> tuple[bool, list[str], float]:
    """Validate basic HTML completeness: balanced `<script>` tags, non-empty body, closing `</html>`."""
    if not content.strip():
        return False, ["html error: empty content"], 0.0

    low = content.lower()
    errors: list[str] = []

    n_open = len(re.findall(r"<script\b", low))
    n_close = len(re.findall(r"</script\s*>", low))
    if n_open != n_close:
        errors.append(f"html error: unbalanced <script> tags ({n_open} open vs {n_close} close)")

    if ("<!doctype" in low or "<html" in low) and "</html>" not in low:
        errors.append("html error: missing closing </html> tag")

    body_match = re.search(r"<body\b[^>]*>(.*?)</body\s*>", content, flags=re.I | re.S)
    if body_match is not None:
        inner_body = re.sub(r"<!--.*?-->", "", body_match.group(1), flags=re.S).strip()
        if not inner_body:
            errors.append("html error: empty <body> element")
    elif "<html" in low or "<!doctype" in low:
        stripped_doc = re.sub(r"<!--.*?-->", "", content, flags=re.S)
        stripped_doc = re.sub(r"<head\b[^>]*>.*?</head\s*>", "", stripped_doc, flags=re.I | re.S)
        stripped_doc = re.sub(r"</?(?:html|!doctype)\b[^>]*>", "", stripped_doc, flags=re.I)
        if not stripped_doc.strip():
            errors.append("html error: empty document body")

    if errors:
        return False, errors, 0.0
    return True, [], 0.25


def validate_code_tool_args(
    tool_name: str,
    args: dict[str, Any],
) -> tuple[bool, list[str], float]:
    """Deterministic <1ms syntax/structure gate for file-writing/editing tool calls.

    Returns ``(is_valid, diagnostics, quality_bonus)``.
    - Full-file write tools (substring match on write/create/save): validates `.py`, `.json`,
      `.html`/`.htm`, and `.js`/`.mjs`/`.cjs`.
    - Edit/patch tools (substring match on edit/patch): only validates full-file `.py`/`.json`
      writes and never rejects valid partial snippets or hunk/diff edits.
    - Non-code files or non-file-writing tools return ``(True, [], 0.0)``.
    """
    if not isinstance(tool_name, str) or not isinstance(args, dict):
        return True, [], 0.0

    low_name = tool_name.strip().lower()
    is_write = any(k in low_name for k in _WRITE_TOOL_KEYWORDS)
    is_edit = (not is_write) and any(k in low_name for k in _EDIT_TOOL_KEYWORDS)
    if not is_write and not is_edit:
        return True, [], 0.0

    # Extract target path
    path_val = ""
    for pk in _PATH_KEYS:
        raw_p = args.get(pk)
        if isinstance(raw_p, str) and raw_p.strip():
            path_val = raw_p.strip()
            break
    if not path_val:
        return True, [], 0.0

    # Extract content payload
    content: str | None = None
    for ck in _CONTENT_KEYS:
        raw_c = args.get(ck)
        if isinstance(raw_c, str):
            content = raw_c
            break
    if content is None:
        return True, [], 0.0

    low_path = path_val.lower()
    _, ext = os.path.splitext(low_path)

    if is_edit:
        # Never reject partial/hunk edits or partial snippets!
        if any(k.lower() in _PARTIAL_EDIT_KEYS for k in args):
            return True, [], 0.0
        if ext not in (".py", ".json"):
            return True, [], 0.0
        if ext == ".py":
            # An indented first non-empty line is a partial Python snippet, not a full module.
            for ln in content.splitlines():
                if ln.strip():
                    if ln[0] in (" ", "\t"):
                        return True, [], 0.0
                    break
        elif ext == ".json":
            stripped = content.lstrip()
            if not stripped or stripped[0] not in ("{", "["):
                return True, [], 0.0

    if ext == ".py":
        if not content.strip():
            return True, [], 0.0
        try:
            ast.parse(content)
            return True, [], 0.35
        except SyntaxError as exc:
            return False, [f"python syntax error line {exc.lineno}: {exc.msg}"], 0.0

    if ext == ".json":
        try:
            json.loads(content)
            return True, [], 0.25
        except json.JSONDecodeError as exc:
            return False, [f"json syntax error line {exc.lineno} col {exc.colno}: {exc.msg}"], 0.0

    if ext in (".html", ".htm"):
        return _validate_html(content)

    if ext in (".js", ".mjs", ".cjs"):
        if not content.strip():
            return True, [], 0.0
        js_errs = _check_js_delimiters(content)
        if js_errs:
            return False, js_errs, 0.0
        return True, [], 0.25

    return True, [], 0.0


def estimate_messages_tokens(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
) -> int:
    """Conservatively estimate prompt token count for OpenAI chat `messages` and optional `tools`.

    Uses ``ceil(chars / 3.4) + 6 * len(messages)``, ``ceil(tools_json_chars / 3.4)``,
    and ``672`` tokens per multimodal ``image_url`` block.
    """
    msg_chars = 0
    image_blocks = 0
    msg_count = 0

    for msg in messages or []:
        msg_count += 1
        if not isinstance(msg, dict):
            msg_chars += len(str(msg))
            continue

        content = msg.get("content")
        if isinstance(content, str):
            msg_chars += len(content)
        elif isinstance(content, list):
            for block in content:
                if isinstance(block, dict):
                    if block.get("type") == "image_url" or "image_url" in block:
                        image_blocks += 1
                    elif isinstance(block.get("text"), str):
                        msg_chars += len(block["text"])
                    else:
                        msg_chars += len(json.dumps(block, ensure_ascii=False))
                elif isinstance(block, str):
                    msg_chars += len(block)
        elif content is not None:
            msg_chars += len(str(content))

        for json_field in ("tool_calls", "function_call"):
            val = msg.get(json_field)
            if val:
                msg_chars += len(json.dumps(val, ensure_ascii=False))

        for str_field in ("name", "tool_call_id", "reasoning_content"):
            val = msg.get(str_field)
            if isinstance(val, str):
                msg_chars += len(val)

    tokens = math.ceil(msg_chars / _CHARS_PER_TOKEN) + _PER_MESSAGE_OVERHEAD_TOKENS * msg_count
    tokens += image_blocks * _IMAGE_BLOCK_TOKENS

    if tools:
        tools_chars = len(json.dumps(tools, ensure_ascii=False))
        tokens += math.ceil(tools_chars / _CHARS_PER_TOKEN)

    return tokens


def _compact_text_head_tail(text: str) -> str:
    omitted = len(text) - (_COMPACT_HEAD_CHARS + _COMPACT_TAIL_CHARS)
    return (
        f"{text[:_COMPACT_HEAD_CHARS]}"
        f" ... [compacted {omitted} chars] ... "
        f"{text[-_COMPACT_TAIL_CHARS:]}"
    )


def fit_request_to_context(
    body: dict[str, Any],
    max_context: int,
    min_completion: int = 1024,
    safety_margin: int = 512,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Fit a chat-completions request body into `max_context` without mutating `body`.

    1. Estimates prompt tokens conservatively.
    2. If ``est_prompt + safety_margin + min_completion > max_context``, compacts old
       ``role == "tool"`` outputs longer than 1200 chars using head+tail summarization,
       while keeping the system prompt, the latest user message, and the 2 most recent
       tool messages 100% untouched.
    3. Clamps ``max_tokens`` (and ``max_completion_tokens`` if present) so prompt +
       completion fits cleanly within ``max_context - safety_margin``.
    """
    out: dict[str, Any] = dict(body)
    raw_messages = body.get("messages")
    messages: list[dict[str, Any]] = list(raw_messages) if isinstance(raw_messages, list) else []
    raw_tools = body.get("tools")
    tools: list[dict[str, Any]] | None = raw_tools if isinstance(raw_tools, list) else None

    est_prompt = estimate_messages_tokens(messages, tools)
    compacted_tool_msgs = 0

    if max_context > 0 and est_prompt + safety_margin + min_completion > max_context and messages:
        tool_indices = [
            idx
            for idx, m in enumerate(messages)
            if isinstance(m, dict) and m.get("role") == "tool"
        ]
        # Keep the 2 most recent tool messages 100% untouched; compact only older ones.
        old_tool_indices = tool_indices[:-_RECENT_TOOL_MSGS_KEEP] if len(tool_indices) > _RECENT_TOOL_MSGS_KEEP else []

        if old_tool_indices:
            new_messages = list(messages)
            for idx in old_tool_indices:
                msg = new_messages[idx]
                content = msg.get("content")
                if isinstance(content, str) and len(content) > _COMPACT_THRESHOLD_CHARS:
                    new_messages[idx] = {**msg, "content": _compact_text_head_tail(content)}
                    compacted_tool_msgs += 1
                elif isinstance(content, list):
                    changed = False
                    new_blocks: list[Any] = []
                    for blk in content:
                        if (
                            isinstance(blk, dict)
                            and isinstance(blk.get("text"), str)
                            and len(blk["text"]) > _COMPACT_THRESHOLD_CHARS
                        ):
                            new_blocks.append({**blk, "text": _compact_text_head_tail(blk["text"])})
                            changed = True
                        else:
                            new_blocks.append(blk)
                    if changed:
                        new_messages[idx] = {**msg, "content": new_blocks}
                        compacted_tool_msgs += 1

            if compacted_tool_msgs > 0:
                out["messages"] = new_messages
                est_prompt = estimate_messages_tokens(new_messages, tools)

    adjusted_max_tokens: int | None = None
    has_max_tokens = "max_tokens" in out and out["max_tokens"] is not None
    has_max_comp = "max_completion_tokens" in out and out["max_completion_tokens"] is not None

    if max_context > 0 and est_prompt + safety_margin < max_context:
        available = max_context - est_prompt - safety_margin

        def _clamp(requested: int) -> int:
            if requested <= available:
                return requested
            return max(min(min_completion, requested), available)

        if has_max_tokens:
            clamped = _clamp(int(out["max_tokens"]))
            out["max_tokens"] = clamped
            adjusted_max_tokens = clamped

        if has_max_comp:
            clamped_comp = _clamp(int(out["max_completion_tokens"]))
            out["max_completion_tokens"] = clamped_comp
            adjusted_max_tokens = clamped_comp if adjusted_max_tokens is None else min(adjusted_max_tokens, clamped_comp)

        if not has_max_tokens and not has_max_comp:
            default_cap = max(min_completion, available)
            out["max_tokens"] = default_cap
            adjusted_max_tokens = default_cap
    else:
        if has_max_tokens:
            adjusted_max_tokens = int(out["max_tokens"])
        elif has_max_comp:
            adjusted_max_tokens = int(out["max_completion_tokens"])

    meta: dict[str, Any] = {
        "est_prompt": est_prompt,
        "adjusted_max_tokens": adjusted_max_tokens,
        "compacted_tool_msgs": compacted_tool_msgs,
    }
    return out, meta


async def gather_tool_consensus(
    coros: list[Awaitable[Any]],
    extract_sig: Callable[[Any], tuple[bool, str | None]],
    consensus_k: int = 2,
    min_done: int = 2,
    grace_sec: float = 10.0,
) -> list[Any]:
    """Run tool-swarm coroutines in parallel with instant early cancellation on consensus.

    - Processes completions via ``asyncio.wait(..., return_when=FIRST_COMPLETED)``.
    - As soon as any valid non-empty signature reaches ``consensus_k`` matching completions,
      immediately cancels all remaining pending tasks and returns all collected results.
    - Otherwise, once ``min_done`` tasks finish, waits at most ``grace_sec`` for remaining
      tasks before cleanly cancelling and awaiting all stragglers (zero leaked warnings).
    """
    if not coros:
        return []

    tasks: list[asyncio.Task[Any]] = [asyncio.ensure_future(c) for c in coros]
    pending: set[asyncio.Task[Any]] = set(tasks)
    collected: list[Any] = []
    sig_counts: Counter[str] = Counter()
    done_cnt = 0
    effective_min_done = min(max(0, min_done), len(tasks))
    grace_deadline: float | None = None
    loop = asyncio.get_running_loop()

    try:
        while pending:
            timeout: float | None = None
            if done_cnt >= effective_min_done:
                if grace_sec <= 0:
                    break
                if grace_deadline is None:
                    grace_deadline = loop.time() + grace_sec
                remaining = grace_deadline - loop.time()
                if remaining <= 0:
                    break
                timeout = remaining

            done, pending = await asyncio.wait(
                pending,
                timeout=timeout,
                return_when=asyncio.FIRST_COMPLETED,
            )
            if not done:
                # Grace window expired before any additional task completed.
                break

            consensus_reached = False
            for task in done:
                done_cnt += 1
                if task.cancelled():
                    continue
                exc = task.exception()
                if exc is not None:
                    continue
                res = task.result()
                collected.append(res)
                is_valid, sig = extract_sig(res)
                if is_valid and isinstance(sig, str) and sig:
                    sig_counts[sig] += 1
                    if consensus_k > 0 and sig_counts[sig] >= consensus_k:
                        consensus_reached = True

            if consensus_reached:
                break

            if done_cnt >= effective_min_done and grace_deadline is None and pending:
                grace_deadline = loop.time() + max(0.0, grace_sec)
    except BaseException:
        still = [t for t in tasks if not t.done()]
        for t in still:
            t.cancel()
        if still:
            await asyncio.gather(*still, return_exceptions=True)
        raise

    if pending:
        for t in pending:
            t.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        pending.clear()

    return collected


def concise_continuation_overrides(
    route_reason: str,
    current_effort: str = "",
    has_write_tools: bool = False,
) -> dict[str, Any]:
    """Return low-overhead reasoning overrides for clean tool continuations.

    Activates when ``route_reason.startswith("clean_tool_continuation")`` and
    ``current_effort`` is not explicitly ``"high"`` or ``"xhigh"`` (unless disabled via
    ``APEX_CONCISE_TOOL_CONT=0``). Honors ``APEX_CONCISE_TOOL_EFFORT`` in
    ``{"none", "minimal", "low"}`` (default ``"none"``).
    """
    if not isinstance(route_reason, str) or not route_reason.startswith("clean_tool_continuation"):
        return {}

    eff_cur = (current_effort or "").strip().lower()
    if eff_cur in ("high", "xhigh"):
        return {}

    enabled_raw = os.environ.get("APEX_CONCISE_TOOL_CONT", "1").strip().lower()
    if enabled_raw in _DISABLE_ENV_VALUES:
        return {}

    raw_eff_env = os.environ.get("APEX_CONCISE_TOOL_EFFORT", "").strip().lower()
    if raw_eff_env in _CONCISE_BUDGET_MAP:
        target_effort = raw_eff_env
    elif has_write_tools:
        # Preserve a tiny thinking budget when write/edit tools are available so code-writing turns stay bug-free!
        target_effort = "low"
    else:
        target_effort = "none"

    return {
        "reasoning_effort": target_effort,
        "thinking_token_budget": _CONCISE_BUDGET_MAP[target_effort],
    }


def build_shared_prefix_web_messages(
    system_contract: str,
    user_prompt: str,
    blueprint: str,
    style_directive: str,
) -> list[dict[str, str]]:
    """Build chat messages for parallel web-draft lanes maximizing Zero-Copy KV prefix sharing.

    Places constant ``system_contract`` in the system turn and constant ``user_prompt`` +
    constant ``blueprint`` FIRST in the user turn, appending the per-lane ``style_directive``
    strictly at the end under ``\\n\\n[DESIGN SCHOOL DIRECTIVE]\\n{style_directive}``.
    """
    parts: list[str] = [user_prompt]
    if blueprint:
        parts.append(f"\n\n[ARCHITECTURAL BLUEPRINT]\n{blueprint}")
    if style_directive:
        parts.append(f"{DESIGN_SCHOOL_MARKER}{style_directive}")
    return [
        {"role": "system", "content": system_contract},
        {"role": "user", "content": "".join(parts)},
    ]


# ---------------------------------------------------------------------------
# T4C: Specialize by Subtraction — Workload-Driven Tool Pruning (arXiv:2612.08852)
# ---------------------------------------------------------------------------
_WORKLOAD_TOOL_HINTS: dict[str, tuple[str, ...]] = {
    "coding_surgical_edit": (
        "read", "view", "cat", "open", "edit", "write", "patch", "replace", "create",
        "bash", "shell", "exec", "run", "terminal", "python", "test", "pytest",
        "grep", "search", "find", "glob", "list", "ls", "dir", "git", "diff",
    ),
    "readonly_audit": (
        "read", "view", "cat", "open", "grep", "search", "find", "glob", "list", "ls",
        "dir", "git_diff", "git_status", "git_log", "status", "inspect",
    ),
    "web_research": (
        "web", "search", "fetch", "http", "browse", "url", "read", "write", "save",
    ),
    "visual_3d_studio": (
        "read", "edit", "write", "browser", "screenshot", "image", "mflux", "render",
        "3d", "audit_3d", "visual", "dom", "click", "inspect",
    ),
    "swarm_coord": (
        "swarm", "board", "post", "read", "wait", "status", "edit", "write", "bash", "grep",
    ),
}

_WORKLOAD_EXCLUDE_TOKENS: dict[str, tuple[str, ...]] = {
    "coding_surgical_edit": ("browser", "web", "image", "mflux", "3d", "calendar", "schedule", "email", "mail", "slack", "whatsapp", "audio", "voice", "notebook"),
    "readonly_audit": ("write", "edit", "patch", "delete", "remove", "commit", "push", "browser", "image", "3d", "calendar", "schedule", "bash", "shell", "exec"),
    "web_research": ("edit_file", "patch", "git_commit", "calendar", "schedule", "3d", "image", "swarm", "notebook"),
    "visual_3d_studio": ("git_commit", "calendar", "schedule", "swarm", "notebook", "database", "sql"),
}


def _tool_fn_name(tool_def: dict[str, Any]) -> str:
    if not isinstance(tool_def, dict):
        return ""
    fn = tool_def.get("function") if isinstance(tool_def.get("function"), dict) else tool_def
    return str(fn.get("name") or "").strip()


def _infer_workload_profile(messages: list[dict[str, Any]]) -> str:
    """Infer coarse deployment/session workload profile from user & system messages (fail-open to 'general')."""
    user_chunks: list[str] = []
    for m in messages:
        role = str(m.get("role") or "").strip().lower()
        if role in ("user", "system", "developer"):
            c = m.get("content")
            if isinstance(c, str):
                user_chunks.append(c)
            elif isinstance(c, list):
                user_chunks.append(" ".join(str(b.get("text") or "") for b in c if isinstance(b, dict)))
    text = "\n".join(user_chunks[-4:]).lower()
    if not text.strip():
        return "general"
    has_code = any(k in text for k in ("pytest", "bug", "fix", "refactor", "edit_file", "patch", ".py", ".ts", ".rs", ".swift", "compile", "unit test", "function", "class "))
    has_web = any(k in text for k in ("deep research", "search the web", "arxiv", "citations", "latest news", "web_search", "fetch url"))
    has_visual = any(k in text for k in ("three.js", "3d scene", "webgl", "generate_image", "mflux", "screenshot", "dashboard ui", "html5"))
    has_ro = any(k in text for k in ("read-only", "solo lectura", "do not edit", "no edites", "audit only", "only inspect"))
    if has_ro and not has_visual and not has_web:
        return "readonly_audit"
    if has_visual and not has_web:
        return "visual_3d_studio"
    if has_web and not has_code:
        return "web_research"
    if has_code and not has_visual and not has_web:
        return "coding_surgical_edit"
    return "general"


def prune_tools_by_workload(
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    *,
    min_tools: int = 8,
    profile: str | None = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Specialize by Subtraction (arXiv:2612.08852): drop irrelevant tools while keeping retained schemas verbatim."""
    before_tok = estimate_messages_tokens([], tools=tools) if tools else 0
    if not tools or len(tools) < int(min_tools):
        return list(tools or []), {
            "applied": False,
            "profile": profile or "below_min_tools",
            "before_count": len(tools or []),
            "after_count": len(tools or []),
            "before_tokens": before_tok,
            "after_tokens": before_tok,
            "saved_tokens": 0,
            "reduction_pct": 0.0,
            "pruned_names": [],
        }

    eff_profile = (profile or _infer_workload_profile(messages)).strip().lower()
    if eff_profile not in _WORKLOAD_TOOL_HINTS:
        return list(tools), {
            "applied": False,
            "profile": eff_profile,
            "before_count": len(tools),
            "after_count": len(tools),
            "before_tokens": before_tok,
            "after_tokens": before_tok,
            "saved_tokens": 0,
            "reduction_pct": 0.0,
            "pruned_names": [],
        }

    pinned_names: set[str] = set()
    prompt_blob_parts: list[str] = []
    for m in messages:
        role = str(m.get("role") or "").strip().lower()
        if role == "tool" and m.get("name"):
            pinned_names.add(str(m["name"]).strip())
        for tc in (m.get("tool_calls") or []):
            fn = tc.get("function") if isinstance(tc, dict) else None
            if isinstance(fn, dict) and fn.get("name"):
                pinned_names.add(str(fn["name"]).strip())
        if role in ("user", "system", "developer"):
            c = m.get("content")
            if isinstance(c, str):
                prompt_blob_parts.append(c.lower())
    prompt_blob = "\n".join(prompt_blob_parts)

    allow_hints = _WORKLOAD_TOOL_HINTS[eff_profile]
    exclude_hints = _WORKLOAD_EXCLUDE_TOKENS.get(eff_profile, ())

    retained: list[dict[str, Any]] = []
    pruned_names: list[str] = []
    for t in tools:
        name = _tool_fn_name(t)
        low = name.lower()
        if not name or name in pinned_names or (low and low in prompt_blob):
            retained.append(t)
            continue
        is_excluded = any(ex in low for ex in exclude_hints)
        is_allowed = any(ah in low for ah in allow_hints)
        if is_allowed and not is_excluded:
            retained.append(t)
        else:
            pruned_names.append(name)

    if not retained or not pruned_names:
        return list(tools), {
            "applied": False,
            "profile": eff_profile,
            "before_count": len(tools),
            "after_count": len(tools),
            "before_tokens": before_tok,
            "after_tokens": before_tok,
            "saved_tokens": 0,
            "reduction_pct": 0.0,
            "pruned_names": [],
        }

    after_tok = estimate_messages_tokens([], tools=retained)
    saved_tok = max(0, before_tok - after_tok)
    red_pct = round((saved_tok / before_tok) * 100.0, 2) if before_tok > 0 else 0.0
    return retained, {
        "applied": True,
        "profile": eff_profile,
        "before_count": len(tools),
        "after_count": len(retained),
        "before_tokens": before_tok,
        "after_tokens": after_tok,
        "saved_tokens": saved_tok,
        "reduction_pct": red_pct,
        "pruned_names": pruned_names,
    }


# ---------------------------------------------------------------------------
# T1: State-vs-Source Tool Verification Guard (arXiv:2612.11030)
# ---------------------------------------------------------------------------
def extract_loaded_files_from_messages(messages: list[dict[str, Any]]) -> dict[str, str]:
    """Reconstruct path -> latest verbatim file content from prior read_file/view_file tool results."""
    call_paths: dict[str, str] = {}
    loaded: dict[str, str] = {}
    for m in messages:
        role = str(m.get("role") or "").strip().lower()
        if role == "assistant":
            for tc in (m.get("tool_calls") or []):
                if not isinstance(tc, dict):
                    continue
                tc_id = str(tc.get("id") or "")
                fn = tc.get("function") or {}
                fname = str(fn.get("name") or "").lower()
                if any(k in fname for k in ("read_file", "view_file", "cat_file", "open_file")):
                    raw_a = fn.get("arguments") or "{}"
                    try:
                        parsed = json.loads(raw_a) if isinstance(raw_a, str) else raw_a
                    except Exception:
                        parsed = {}
                    if isinstance(parsed, dict):
                        p = str(parsed.get("path") or parsed.get("file_path") or parsed.get("filename") or "").strip()
                        if p and tc_id:
                            call_paths[tc_id] = p
        elif role in ("tool", "tool_result", "toolresult"):
            tc_id = str(m.get("tool_call_id") or "")
            p = call_paths.get(tc_id)
            if p:
                c = m.get("content")
                if isinstance(c, str) and c.strip():
                    loaded[p] = c
    return loaded


def _unique_fuzzy_substring_salvage(source: str, old_text: str) -> str | None:
    """Recover a UNIQUE exact full-line slice of `source` matching `old_text` modulo leading/trailing whitespace."""
    if not source or not old_text:
        return None
    src_lines = source.splitlines(keepends=True)
    old_norm = [ln.strip() for ln in old_text.strip().splitlines()]
    if not old_norm or len(old_norm) > len(src_lines):
        return None
    matches: list[str] = []
    n = len(old_norm)
    for i in range(len(src_lines) - n + 1):
        if [src_lines[i + j].strip() for j in range(n)] == old_norm:
            matches.append("".join(src_lines[i : i + n]).rstrip("\r\n"))
            if len(matches) > 1:
                return None
    return matches[0] if len(matches) == 1 else None


def verify_edit_tool_against_messages(
    tool_calls: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    *,
    tools_spec: list[dict[str, Any]] | None = None,
    allow_fuzzy_salvage: bool = True,
) -> tuple[bool, list[str], float, dict[str, str], bool]:
    """State-vs-Source deterministic gate for candidate edit_file/read_file tool calls.

    Returns ``(is_valid, diagnostics, bonus_delta, patched_files, is_redundant_read)``.
    """
    loaded = extract_loaded_files_from_messages(messages)
    if not loaded or not tool_calls:
        return True, [], 0.0, {}, False

    available_names = {_tool_fn_name(t).lower() for t in (tools_spec or []) if _tool_fn_name(t)}
    has_edit_tool = any(any(k in nm for k in ("edit", "write", "patch", "replace")) for nm in available_names)

    diagnostics: list[str] = []
    bonus_delta = 0.0
    patched_files: dict[str, str] = {}
    is_redundant_read = False

    for idx, tc in enumerate(tool_calls):
        fn = tc.get("function") if isinstance(tc, dict) else None
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        low = name.lower()
        raw_args = fn.get("arguments") or "{}"
        try:
            args = json.loads(raw_args) if isinstance(raw_args, str) else (dict(raw_args) if isinstance(raw_args, dict) else {})
        except Exception:
            continue
        if not isinstance(args, dict):
            continue
        path = str(args.get("path") or args.get("file_path") or args.get("filename") or "").strip()

        if any(k in low for k in ("read_file", "view_file", "open_file")) and path in loaded:
            if has_edit_tool and not args.get("start_line") and not args.get("end_line"):
                is_redundant_read = True
                diagnostics.append(f"tc[{idx}] ({name}): redundant read of already-loaded '{path}'")
                bonus_delta -= 0.60
            continue

        if any(k in low for k in ("edit", "replace", "patch")) and path in loaded:
            old_key = next((k for k in ("old_text", "old_string", "search", "target") if isinstance(args.get(k), str)), None)
            new_key = next((k for k in ("new_text", "new_string", "replace", "replacement") if isinstance(args.get(k), str)), None)
            if old_key and new_key:
                old_t = args[old_key]
                new_t = args[new_key]
                src_text = patched_files.get(path, loaded[path])
                if not old_t:
                    diagnostics.append(f"tc[{idx}] ({name}): empty {old_key} for '{path}'")
                    return False, diagnostics, 0.0, {}, is_redundant_read
                if old_t not in src_text:
                    salvaged = _unique_fuzzy_substring_salvage(src_text, old_t) if allow_fuzzy_salvage else None
                    if salvaged is not None and salvaged in src_text:
                        args[old_key] = salvaged
                        old_t = salvaged
                        if isinstance(fn.get("arguments"), str):
                            fn["arguments"] = json.dumps(args, ensure_ascii=False)
                        else:
                            fn["arguments"] = args
                    else:
                        diagnostics.append(f"tc[{idx}] ({name}): {old_key} not found in loaded source of '{path}'")
                        return False, diagnostics, 0.0, {}, is_redundant_read
                if old_t == new_t:
                    diagnostics.append(f"tc[{idx}] ({name}): no-op edit ({old_key} == {new_key})")
                    return False, diagnostics, 0.0, {}, is_redundant_read
                patched = src_text.replace(old_t, new_t, 1)
                if path.lower().endswith(".py"):
                    try:
                        ast.parse(patched)
                    except SyntaxError as exc:
                        # Salvage common model slip: unindented old_text matched inside indented line while new_text is indented
                        full_line_hit = _unique_fuzzy_substring_salvage(src_text, old_t) if allow_fuzzy_salvage else None
                        if full_line_hit and full_line_hit != old_t and full_line_hit in src_text:
                            patched_alt = src_text.replace(full_line_hit, new_t, 1)
                            try:
                                ast.parse(patched_alt)
                                patched = patched_alt
                                args[old_key] = full_line_hit
                                if isinstance(fn.get("arguments"), str):
                                    fn["arguments"] = json.dumps(args, ensure_ascii=False)
                                else:
                                    fn["arguments"] = args
                            except SyntaxError:
                                diagnostics.append(
                                    f"tc[{idx}] ({name}): patched '{path}' has python syntax error line {exc.lineno}: {exc.msg}"
                                )
                                return False, diagnostics, 0.0, {}, is_redundant_read
                        else:
                            diagnostics.append(
                                f"tc[{idx}] ({name}): patched '{path}' has python syntax error line {exc.lineno}: {exc.msg}"
                            )
                            return False, diagnostics, 0.0, {}, is_redundant_read
                patched_files[path] = patched
                bonus_delta += 0.55

    return True, diagnostics, bonus_delta, patched_files, is_redundant_read
