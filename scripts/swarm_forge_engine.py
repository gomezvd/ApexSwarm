#!/usr/bin/env python3
"""SwarmForge 8-Lane Agentic Swarm Engine.

Orchestrates 3 multi-agent build modes (`games`, `code`, `html`) over local
OpenAI-compatible inference servers (Splash 1.7.2, Strata 0.2.21, Kapitsa,
generic) with byte-identical shared system prefixes for 97%+ KV prefix cache
reuse, live streaming NDJSON telemetry (`SWARM_EVENT <json>`), automated
syntax/test verification, and parallel surgical repair.
"""

from __future__ import annotations

import argparse
import collections
import concurrent.futures
import datetime as dt
import glob
import html as html_lib
import json
import os
import py_compile
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any


# ---------------------------------------------------------------------------
# Constants & Binary Discovery
# ---------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parent.parent
DELTA_THROTTLE_S = 0.15
TICK_INTERVAL_S = 0.25
TELEMETRY_WINDOW_S = 1.5
SNIPPET_CHARS = 240
MAX_REPAIR_ROUNDS = 2
GAMES_MAX_REPAIR_ROUNDS = 3

_EMIT_LOCK = threading.Lock()


def emit_event(event_type: str, **payload: Any) -> None:
    """Emit a single NDJSON SWARM_EVENT line to stdout immediately."""
    record: dict[str, Any] = {
        "event": event_type,
        "type": event_type,
        **payload,
    }
    line = "SWARM_EVENT " + json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    with _EMIT_LOCK:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()


def find_node_binary() -> str | None:
    """Locate a working Node.js binary, including Playwright's bundled node."""
    found = shutil.which("node")
    if found:
        return found
    candidates = [
        "/opt/homebrew/bin/node",
        "/usr/local/bin/node",
    ]
    venv_patterns = [
        str(REPO_ROOT / ".venv/lib/python*/site-packages/playwright/driver/node"),
        str(Path(sys.executable).resolve().parent.parent / "lib/python*/site-packages/playwright/driver/node"),
    ]
    for pat in venv_patterns:
        candidates.extend(sorted(glob.glob(pat)))
    for path in candidates:
        if path and os.path.isfile(path) and os.access(path, os.X_OK):
            return path
    return None


def find_ruff_binary() -> str | None:
    """Locate ruff in PATH or project .venv."""
    found = shutil.which("ruff")
    if found:
        return found
    for candidate in (
        REPO_ROOT / ".venv/bin/ruff",
        Path(sys.executable).resolve().parent / "ruff",
    ):
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return str(candidate)
    return None


def find_python_binary() -> str:
    """Locate the preferred Python interpreter (project .venv if present)."""
    venv_py = REPO_ROOT / ".venv/bin/python"
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        return str(venv_py)
    return sys.executable


def normalize_endpoint(endpoint: str) -> str:
    """Ensure endpoint points to /v1/chat/completions."""
    ep = endpoint.strip().rstrip("/")
    if ep.endswith("/chat/completions"):
        return ep
    if ep.endswith("/v1"):
        return ep + "/chat/completions"
    return ep + "/v1/chat/completions"


def effective_max_lanes(engine: str, model: str, requested_lanes: int) -> int:
    """Compute effective worker concurrency (Strata + Inkling caps at 1 for DSpark)."""
    lanes = max(1, int(requested_lanes))
    if engine == "strata" and "inkling" in model.lower():
        return 1
    return lanes


# ---------------------------------------------------------------------------
# Engine Request Contract
# ---------------------------------------------------------------------------

def build_chat_payload(
    *,
    engine: str,
    model: str,
    messages: list[dict[str, str]],
    wave: int,
    plan_thinking_budget: int = 4096,
    temperature: float = 0.0,
    max_tokens: int = 4096,
) -> tuple[dict[str, Any], int]:
    """Build engine-specific streaming chat/completions payload.

    Returns (payload_dict, thinking_budget_for_event).
    """
    is_wave1 = wave == 1
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "stream": True,
        "stream_options": {"include_usage": True},
        "max_tokens": max_tokens,
    }

    if engine == "splash":
        if is_wave1:
            budget = max(0, int(plan_thinking_budget))
            payload["thinking_token_budget"] = budget
            payload["reasoning_effort"] = "high"
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["temperature"] = 0.0
        else:
            budget = 0
            payload["thinking_token_budget"] = 0
            payload["reasoning_effort"] = "low"
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["temperature"] = float(temperature)
    elif engine == "strata":
        if is_wave1:
            budget = max(0, int(plan_thinking_budget))
            payload["reasoning_budget_tokens"] = budget
            payload["reasoning_effort"] = "high"
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["temperature"] = 0.15
        else:
            budget = 0
            payload["reasoning_budget_tokens"] = 0
            payload["reasoning_effort"] = "none"
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["temperature"] = float(temperature)
    elif engine == "kapitsa":
        if is_wave1:
            budget = max(0, int(plan_thinking_budget))
            payload["enable_thinking"] = True
            payload["chat_template_kwargs"] = {"enable_thinking": True}
            payload["temperature"] = 0.15
        else:
            budget = 0
            payload["enable_thinking"] = False
            payload["chat_template_kwargs"] = {"enable_thinking": False}
            payload["temperature"] = float(temperature)
    else:
        budget = max(0, int(plan_thinking_budget)) if is_wave1 else 0
        payload["temperature"] = 0.15 if is_wave1 else float(temperature)

    return payload, budget


# ---------------------------------------------------------------------------
# Live Telemetry Tracker & Ticker
# ---------------------------------------------------------------------------

class TelemetryTracker:
    """Tracks sliding-window aggregate tok/s, active lanes, and DFlash2 stats."""

    def __init__(self, max_lanes: int, window_s: float = TELEMETRY_WINDOW_S) -> None:
        self._lock = threading.Lock()
        self.start_time = time.monotonic()
        self.max_lanes = max_lanes
        self.window_s = window_s
        self._active_lanes = 0
        self._token_events: collections.deque[tuple[float, int]] = collections.deque()
        self._live_tokens = 0
        self._final_token_adjust = 0
        self._peak_tok_s = 0.0
        self._dflash_accepted = 0
        self._dflash_drafted = 0
        self._dflash_pct_samples: list[float] = []
        self._sparkline: list[dict[str, Any]] = []
        self._stop_event = threading.Event()
        self._ticker_thread: threading.Thread | None = None

    def lane_enter(self) -> None:
        with self._lock:
            self._active_lanes += 1

    def lane_exit(self) -> None:
        with self._lock:
            self._active_lanes = max(0, self._active_lanes - 1)

    def record_tokens(self, delta_tokens: int) -> None:
        if delta_tokens <= 0:
            return
        now = time.monotonic()
        with self._lock:
            self._live_tokens += delta_tokens
            self._token_events.append((now, delta_tokens))
            self._prune_locked(now)
            inst = self._compute_instant_tok_s_locked(now)
            if inst > self._peak_tok_s:
                self._peak_tok_s = inst

    def reconcile_final_tokens(self, streamed_tokens: int, final_tokens: int) -> None:
        diff = final_tokens - streamed_tokens
        if diff > 0:
            with self._lock:
                self._final_token_adjust += diff

    def record_dflash(
        self,
        *,
        accepted: int | None = None,
        drafted: int | None = None,
        pct: float | None = None,
    ) -> None:
        with self._lock:
            if accepted is not None and drafted is not None and drafted > 0:
                self._dflash_accepted += max(0, int(accepted))
                self._dflash_drafted += int(drafted)
            elif pct is not None:
                self._dflash_pct_samples.append(float(pct))

    def _prune_locked(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._token_events and self._token_events[0][0] < cutoff:
            self._token_events.popleft()

    def _compute_instant_tok_s_locked(self, now: float) -> float:
        self._prune_locked(now)
        if not self._token_events:
            return 0.0
        total_in_window = sum(tok for _, tok in self._token_events)
        oldest_ts = self._token_events[0][0]
        span = max(0.25, min(self.window_s, now - oldest_ts + 0.05))
        return round(total_in_window / span, 2)

    def _dflash_pct_locked(self) -> float | None:
        if self._dflash_drafted > 0:
            return round(100.0 * self._dflash_accepted / self._dflash_drafted, 1)
        if self._dflash_pct_samples:
            return round(sum(self._dflash_pct_samples) / len(self._dflash_pct_samples), 1)
        return None

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            elapsed_s = round(max(0.0, now - self.start_time), 2)
            inst_tok_s = self._compute_instant_tok_s_locked(now)
            if inst_tok_s > self._peak_tok_s:
                self._peak_tok_s = inst_tok_s
            total_tokens = self._live_tokens + self._final_token_adjust
            return {
                "elapsed_s": elapsed_s,
                "active_lanes": self._active_lanes,
                "max_lanes": self.max_lanes,
                "aggregate_tok_s": inst_tok_s,
                "peak_tok_s": round(self._peak_tok_s, 2),
                "total_tokens": total_tokens,
                "dflash_accept_pct": self._dflash_pct_locked(),
            }

    def emit_tick(self) -> dict[str, Any]:
        snap = self.snapshot()
        with self._lock:
            self._sparkline.append(
                {
                    "elapsed_s": snap["elapsed_s"],
                    "aggregate_tok_s": snap["aggregate_tok_s"],
                    "active_lanes": snap["active_lanes"],
                }
            )
        emit_event("telemetry_tick", **snap)
        return snap

    def start_ticker(self, interval_s: float = TICK_INTERVAL_S) -> None:
        if self._ticker_thread is not None and self._ticker_thread.is_alive():
            return
        self._stop_event.clear()

        def _loop() -> None:
            while not self._stop_event.wait(interval_s):
                self.emit_tick()

        self._ticker_thread = threading.Thread(target=_loop, name="swarm-telemetry-ticker", daemon=True)
        self._ticker_thread.start()

    def stop_ticker(self) -> None:
        self._stop_event.set()
        if self._ticker_thread is not None:
            self._ticker_thread.join(timeout=1.0)
            self._ticker_thread = None

    def final_summary(self) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            raw_elapsed = max(0.001, now - self.start_time)
            elapsed_s = round(raw_elapsed, 2)
            total_tokens = self._live_tokens + self._final_token_adjust
            avg_tok_s = round(total_tokens / raw_elapsed, 2) if total_tokens > 0 else 0.0
            peak_tok_s = round(max(self._peak_tok_s, avg_tok_s), 2)
            return {
                "elapsed_s": elapsed_s,
                "total_tokens": total_tokens,
                "aggregate_tok_s": avg_tok_s,
                "peak_tok_s": peak_tok_s,
                "dflash_accept_pct": self._dflash_pct_locked(),
                "sparkline": list(self._sparkline),
            }


# ---------------------------------------------------------------------------
# Streaming HTTP Client
# ---------------------------------------------------------------------------

@dataclass
class StreamResult:
    content: str
    reasoning: str
    tokens: int
    tok_s: float
    ttft_ms: float
    elapsed_s: float
    dflash_accept_pct: float | None = None
    draft_n_accepted: int | None = None
    draft_n: int | None = None
    finish_reason: str | None = None
    error: str | None = None


def _estimate_chunk_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _extract_timings(chunk: dict[str, Any]) -> tuple[float | None, int | None, int | None, float | None]:
    """Extract (predicted_per_second, draft_n_accepted, draft_n, dflash_pct) from an SSE chunk."""
    timings = chunk.get("timings")
    if not isinstance(timings, dict):
        timings = chunk.get("x_splash") if isinstance(chunk.get("x_splash"), dict) else None
    if not isinstance(timings, dict):
        return None, None, None, None

    pred_tps = timings.get("predicted_per_second")
    if pred_tps is not None:
        try:
            pred_tps = float(pred_tps)
        except (TypeError, ValueError):
            pred_tps = None

    accepted = timings.get("draft_n_accepted")
    drafted = timings.get("draft_n")
    pct: float | None = None
    if accepted is not None and drafted is not None:
        try:
            accepted = int(accepted)
            drafted = int(drafted)
            if drafted > 0:
                pct = round(100.0 * accepted / drafted, 1)
        except (TypeError, ValueError):
            accepted, drafted = None, None
    elif timings.get("dflash_accept_pct") is not None:
        try:
            pct = round(float(timings["dflash_accept_pct"]), 1)
        except (TypeError, ValueError):
            pct = None
    elif timings.get("draft_accept_rate") is not None:
        try:
            rate = float(timings["draft_accept_rate"])
            pct = round(rate * 100.0 if rate <= 1.0 else rate, 1)
        except (TypeError, ValueError):
            pct = None

    return pred_tps, accepted, drafted, pct


def stream_chat_completion(
    *,
    endpoint: str,
    payload: dict[str, Any],
    agent_id: str,
    telemetry: TelemetryTracker,
    timeout_s: float = 300.0,
) -> StreamResult:
    """Stream an OpenAI-compatible SSE chat completion via urllib.request."""
    url = normalize_endpoint(endpoint)
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        },
        method="POST",
    )

    t0 = time.monotonic()
    first_token_ts: float | None = None
    last_delta_emit = t0
    content_parts: list[str] = []
    reasoning_parts: list[str] = []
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
                else:
                    # Fallback if a mock/server returns raw JSON lines without data: prefix
                    if line.startswith("{"):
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

                # Usage info
                usage = chunk.get("usage")
                if isinstance(usage, dict) and usage.get("completion_tokens") is not None:
                    try:
                        usage_completion_tokens = int(usage["completion_tokens"])
                    except (TypeError, ValueError):
                        pass

                # Splash / llama.cpp timings
                p_tps, d_acc, d_tot, d_pct = _extract_timings(chunk)
                if p_tps is not None:
                    server_tps = p_tps
                if d_acc is not None and d_tot is not None:
                    draft_accepted = d_acc
                    draft_total = d_tot
                if d_pct is not None:
                    dflash_pct = d_pct

                # Delta text
                choices = chunk.get("choices")
                delta_text = ""
                delta_reasoning = ""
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
                    elif isinstance(choice0.get("message"), dict):
                        msg = choice0["message"]
                        if isinstance(msg.get("content"), str):
                            delta_text = msg["content"]

                if delta_text or delta_reasoning:
                    now = time.monotonic()
                    if first_token_ts is None:
                        first_token_ts = now
                    if delta_text:
                        content_parts.append(delta_text)
                    if delta_reasoning:
                        reasoning_parts.append(delta_reasoning)

                    tok_inc = _estimate_chunk_tokens(delta_text) + _estimate_chunk_tokens(delta_reasoning)
                    streamed_tokens += tok_inc
                    telemetry.record_tokens(tok_inc)

                    if now - last_delta_emit >= DELTA_THROTTLE_S:
                        last_delta_emit = now
                        combined_content = "".join(content_parts)
                        preview_src = combined_content if combined_content else "".join(reasoning_parts)
                        gen_s = max(0.05, now - first_token_ts)
                        emit_event(
                            "agent_delta",
                            agent_id=agent_id,
                            tokens=streamed_tokens,
                            tok_s=round(streamed_tokens / gen_s, 1),
                            chars=len(combined_content),
                            snippet=preview_src[-SNIPPET_CHARS:],
                        )
    except Exception as exc:
        elapsed_s = round(max(0.001, time.monotonic() - t0), 2)
        return StreamResult(
            content="".join(content_parts),
            reasoning="".join(reasoning_parts),
            tokens=streamed_tokens,
            tok_s=0.0,
            ttft_ms=round((first_token_ts - t0) * 1000.0, 1) if first_token_ts else 0.0,
            elapsed_s=elapsed_s,
            dflash_accept_pct=dflash_pct,
            draft_n_accepted=draft_accepted,
            draft_n=draft_total,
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

    content_str = "".join(content_parts)
    reasoning_str = "".join(reasoning_parts)
    if final_tokens > 0:
        emit_event(
            "agent_delta",
            agent_id=agent_id,
            tokens=final_tokens,
            tok_s=tok_s,
            chars=len(content_str),
            snippet=(content_str or reasoning_str)[-SNIPPET_CHARS:],
        )

    return StreamResult(
        content=content_str,
        reasoning=reasoning_str,
        tokens=final_tokens,
        tok_s=tok_s,
        ttft_ms=ttft_ms,
        elapsed_s=elapsed_s,
        dflash_accept_pct=dflash_pct,
        draft_n_accepted=draft_accepted,
        draft_n=draft_total,
        finish_reason=finish_reason,
        error=None,
    )


# ---------------------------------------------------------------------------
# Text / JSON / Code Extraction & Surgical Repair Helpers
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"```[a-zA-Z0-9_+-]*\s*\n(.*?)```", re.DOTALL)


def strip_code_fences(text: str) -> str:
    """Strip outer markdown code fences cleanly while preserving raw code."""
    s = text.strip()
    if not s:
        return ""
    if s.startswith("```"):
        lines = s.splitlines()
        if len(lines) >= 2 and lines[-1].strip() == "```":
            return "\n".join(lines[1:-1]).strip() + "\n"
    matches = _FENCE_RE.findall(s)
    if matches:
        # Pick the longest fenced block if prose surrounded it
        longest = max(matches, key=len)
        return longest.strip() + "\n"
    return s + "\n"


def extract_json_object(text: str) -> dict[str, Any] | None:
    """Robustly extract a JSON object from raw LLM output."""
    s = text.strip()
    if not s:
        return None
    # Direct parse
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
    except json.JSONDecodeError:
        pass
    # Inside code fences
    for match in _FENCE_RE.findall(s):
        try:
            obj = json.loads(match.strip())
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            continue
    # Balanced brace scan
    start = s.find("{")
    while start != -1:
        depth = 0
        in_str = False
        esc = False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
            else:
                if ch == '"':
                    in_str = True
                elif ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if depth == 0:
                        candidate = s[start : i + 1]
                        try:
                            obj = json.loads(candidate)
                            if isinstance(obj, dict):
                                return obj
                        except json.JSONDecodeError:
                            break
        start = s.find("{", start + 1)
    return None


_SEARCH_REPLACE_RE = re.compile(
    r"<<<<<<<\s*SEARCH\s*\n(.*?)\n=======\s*\n(.*?)\n>>>>>>>\s*REPLACE",
    re.DOTALL,
)


def apply_surgical_repair(original: str, repair_output: str) -> tuple[str, str]:
    """Apply SEARCH/REPLACE blocks with strict non-corruption fallback.

    Returns (new_content, strategy_used) where strategy_used is one of:
    'search_replace', 'full_replace', or 'unchanged'.
    """
    blocks = _SEARCH_REPLACE_RE.findall(repair_output)
    if blocks:
        updated = original
        applied = 0
        for search_txt, replace_txt in blocks:
            if search_txt and search_txt in updated:
                updated = updated.replace(search_txt, replace_txt, 1)
                applied += 1
        if applied > 0 and updated.strip() and len(updated) >= max(20, int(len(original) * 0.2)):
            return updated, "search_replace"

    # Fallback: full-file replacement (guarded against empty/marker-corrupted outputs)
    candidate = strip_code_fences(repair_output)
    if (
        candidate.strip()
        and "<<<<<<< SEARCH" not in candidate
        and ">>>>>>> REPLACE" not in candidate
        and len(candidate.strip()) >= max(20, int(len(original.strip()) * 0.25))
    ):
        return candidate, "full_replace"

    return original, "unchanged"


def sanitize_rel_path(rel_path: str) -> str:
    """Prevent path traversal and normalize relative project paths."""
    cleaned = rel_path.strip().replace("\\", "/").lstrip("/")
    parts = [p for p in cleaned.split("/") if p and p not in (".", "..")]
    return "/".join(parts) if parts else "module.txt"


# ---------------------------------------------------------------------------
# Verification Helpers
# ---------------------------------------------------------------------------

def check_js_syntax(js_path: Path, node_bin: str | None) -> tuple[bool, str]:
    """Run `node --check` on a JS file."""
    if not node_bin:
        return True, "node not found; skipped JS syntax check"
    proc = subprocess.run(
        [node_bin, "--check", str(js_path)],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if proc.returncode == 0:
        return True, "OK"
    err = (proc.stderr or proc.stdout).strip()
    return False, err[:1500]


def check_html_structure(html_path: Path) -> tuple[bool, str]:
    """Verify balanced HTML/script/style tags and non-empty document."""
    try:
        text = html_path.read_text(encoding="utf-8")
    except OSError as exc:
        return False, str(exc)
    issues: list[str] = []
    low = text.lower()
    if "<html" not in low or "</html>" not in low:
        issues.append("missing <html> or </html>")
    if "<body" not in low or "</body>" not in low:
        issues.append("missing <body> or </body>")
    if low.count("<script") != low.count("</script>"):
        issues.append(f"unbalanced <script> tags ({low.count('<script')} vs {low.count('</script>')})")
    if low.count("<style") != low.count("</style>"):
        issues.append(f"unbalanced <style> tags ({low.count('<style')} vs {low.count('</style>')})")
    if 'type="module"' in low or "type='module'" in low:
        issues.append("ES module script tag found (incompatible with file:// WKWebView)")
    if issues:
        return False, "; ".join(issues)
    return True, f"Valid standalone HTML ({len(text)} bytes)"


def check_py_syntax(py_path: Path) -> tuple[bool, str]:
    """Run py_compile syntax check on a Python file."""
    try:
        py_compile.compile(str(py_path), doraise=True)
        return True, "OK"
    except py_compile.PyCompileError as exc:
        return False, str(exc)[:1500]


def ensure_python_init_files(project_dir: Path, rel_paths: list[str]) -> list[str]:
    """Ensure every Python package subdirectory has an __init__.py."""
    created: list[str] = []
    for rel in rel_paths:
        if not rel.endswith(".py"):
            continue
        p = Path(rel)
        for parent in p.parents:
            if str(parent) in ("", "."):
                continue
            init_file = project_dir / parent / "__init__.py"
            if not init_file.exists():
                init_file.parent.mkdir(parents=True, exist_ok=True)
                init_file.write_text("", encoding="utf-8")
                created.append(str(parent / "__init__.py"))
    return created


# ---------------------------------------------------------------------------
# Mode Specifications & Prompt Builders
# ---------------------------------------------------------------------------

GAME_AGENTS: list[tuple[str, str, str]] = [
    ("shell-hud", "HUD & Styling Specialist", "styles.css"),
    ("engine-physics", "Core Engine & Physics Specialist", "js/engine.js"),
    ("entities-ai", "Entities & AI Specialist", "js/entities.js"),
    ("renderer-vfx", "Canvas2D Renderer & VFX Specialist", "js/renderer.js"),
    ("audio-synth", "Web Audio Synth Specialist", "js/audio.js"),
    ("boot-controls", "Boot & Controls Specialist", "js/boot.js"),
]

HTML_AGENTS: list[tuple[str, str, str]] = [
    ("design-tokens-css", "Design Tokens & CSS Specialist", "css/theme.css"),
    ("hero-nav", "Hero & Navigation Specialist", "parts/hero.html"),
    ("sections-showcase", "Sections & Bento Showcase Specialist", "parts/sections.html"),
    ("interactive-app", "Interactive App Logic Specialist", "js/app.js"),
    ("data-visuals", "Canvas/SVG Visuals Specialist", "js/visuals.js"),
]


def _default_game_contract(objective: str) -> dict[str, Any]:
    return {
        "title": objective[:60] or "SwarmForge Arcade",
        "summary": objective,
        "canvas_width": 960,
        "canvas_height": 600,
        "palette": {
            "bg": "#0b1020",
            "primary": "#38bdf8",
            "accent": "#f472b6",
            "danger": "#fb7185",
            "text": "#f8fafc",
        },
        "state_schema": {
            "phase": "title|playing|paused|gameover",
            "score": 0,
            "lives": 3,
            "level": 1,
            "entities": [],
        },
        "controls": {"move": "ArrowKeys / WASD", "action": "Space", "pause": "P", "restart": "R"},
        "modules": [
            {"id": "shell-hud", "file": "styles.css", "api": "HUD overlay CSS & markup"},
            {"id": "engine-physics", "file": "js/engine.js", "api": "window.GAME.engine = { createState, step, start, pause, restart }"},
            {"id": "entities-ai", "file": "js/entities.js", "api": "window.GAME.entities = { spawnPlayer, spawnWave, updateEntities }"},
            {"id": "renderer-vfx", "file": "js/renderer.js", "api": "window.GAME.renderer = { render, addParticles, triggerShake }"},
            {"id": "audio-synth", "file": "js/audio.js", "api": "window.GAME.audio = { init, playSfx, toggleMute }"},
            {"id": "boot-controls", "file": "js/boot.js", "api": "window.GAME.boot(), window.__GAME_QA__()"},
        ],
    }


def _default_html_contract(objective: str) -> dict[str, Any]:
    return {
        "title": objective[:60] or "SwarmForge Studio",
        "summary": objective,
        "aesthetic": "Editorial dark glassmorphism with crisp typography and luminous accents",
        "palette": {
            "--bg": "#090d16",
            "--surface": "#111827",
            "--primary": "#38bdf8",
            "--accent": "#a78bfa",
            "--text": "#f8fafc",
            "--muted": "#94a3b8",
        },
        "fonts": {"display": "system-ui, -apple-system, sans-serif", "mono": "ui-monospace, SFMono-Regular, monospace"},
        "dom_ids": {
            "hero_cta": "hero-cta-btn",
            "theme_toggle": "theme-toggle-btn",
            "filter_tabs": "showcase-tabs",
            "chart_canvas": "metrics-chart",
            "live_counter": "kpi-counter",
        },
        "sections": ["Sticky Glass Navbar", "Hero with KPI Cards", "Bento Feature Grid", "Interactive Comparison & Footer"],
        "interactions": ["Tab filtering", "Theme toggle", "Animated KPI counters", "Interactive Canvas chart"],
    }


def _default_code_contract(objective: str) -> dict[str, Any]:
    return {
        "project_name": "swarm_project",
        "summary": objective,
        "language": "python",
        "entry_file": "app/main.py",
        "components": [
            {"id": "c1", "role": "Data Models", "file": "app/models.py", "purpose": "Core dataclasses and validation", "exports_contract": "Item, Result"},
            {"id": "c2", "role": "Core Engine", "file": "app/engine.py", "purpose": "Primary business logic", "exports_contract": "Engine, run_task"},
            {"id": "c3", "role": "Formatting & IO", "file": "app/formatter.py", "purpose": "Structured output formatting", "exports_contract": "format_result"},
            {"id": "c4", "role": "CLI Entrypoint", "file": "app/main.py", "purpose": "Main CLI entry", "exports_contract": "main(argv=None) -> int"},
            {"id": "c5", "role": "Test Suite", "file": "tests/test_app.py", "purpose": "Comprehensive pytest suite", "exports_contract": "test_* functions"},
        ],
    }


def build_wave1_messages(mode: str, objective: str) -> list[dict[str, str]]:
    if mode == "games":
        sys_msg = (
            "You are the Lead Game Architect for SwarmForge. Design a cohesive, high-craft HTML5 Canvas2D game "
            "built by 6 parallel specialist agents sharing global namespace `window.GAME` (NO ES modules, classic scripts only). "
            "Return ONLY valid JSON matching the GameContract schema with keys: "
            "title, summary, canvas_width, canvas_height, palette, state_schema, controls, modules "
            "(array of 6 objects with id, file, api for shell-hud, engine-physics, entities-ai, renderer-vfx, audio-synth, boot-controls)."
        )
        user_msg = f"Create a complete GameContract JSON for this game objective:\n{objective}"
    elif mode == "html":
        sys_msg = (
            "You are the Creative Director for SwarmForge. Design a breathtaking, editorial-grade interactive HTML5 webpage "
            "built by 5 parallel specialist agents (design-tokens-css, hero-nav, sections-showcase, interactive-app, data-visuals). "
            "Return ONLY valid JSON matching the DesignContract schema with keys: "
            "title, summary, aesthetic, palette (CSS custom properties), fonts, dom_ids (exact DOM element IDs shared by HTML and JS), "
            "sections (list), interactions (list)."
        )
        user_msg = f"Create a complete DesignContract JSON for this webpage objective:\n{objective}"
    else:
        sys_msg = (
            "You are the Principal Software Architect for SwarmForge. Design a clean, modular, well-tested software project "
            "built by parallel specialist coder agents. "
            "Return ONLY valid JSON matching the CodeContract schema with keys: "
            "project_name, summary, language ('python' or 'js'), entry_file, components "
            "(array of 4 to 6 module objects PLUS 1 comprehensive test file object such as 'tests/test_app.py' or 'tests/app.test.mjs'; "
            "each component has: id, role, file, purpose, exports_contract with exact function/class signatures)."
        )
        user_msg = f"Create a complete CodeContract JSON for this coding objective:\n{objective}"
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": user_msg},
    ]


THREE_JS_LOCAL_PATH = Path(__file__).resolve().parent.parent / "assets" / "webgl" / "three-r160" / "three.min.js"

_3D_KEYWORDS = (
    "three.js", "threejs", "webgl", "first-person", "third-person",
    "tercera persona", "primera persona", "wipeout", "kart 3d", "racer 3d",
    "mech 3d", "voxel", "isometric 3d", "shooter 3d", "platformer 3d",
)


def is_3d_game_request(objective: str = "", contract: dict[str, Any] | None = None) -> bool:
    """Detect whether a Games request targets Three.js 3D WebGL rendering."""
    if isinstance(contract, dict):
        rend = str(contract.get("renderer") or contract.get("engine_3d") or "").lower()
        if "three" in rend or "webgl" in rend or "3d" in rend:
            return True
    low = (objective or "").lower()
    if "canvas2d" in low and "three" not in low and "webgl" not in low:
        return False
    if re.search(r"\b3d\b", low):
        return True
    return any(kw in low for kw in _3D_KEYWORDS)


def build_shared_wave2_system_prompt(mode: str, objective: str, contract: dict[str, Any]) -> str:
    """Build a byte-identical system prompt shared by ALL Wave 2/3 workers for 97%+ KV prefix cache."""
    canonical_contract = json.dumps(contract, indent=2, sort_keys=True, ensure_ascii=False)
    if mode == "games":
        if is_3d_game_request(objective, contract):
            return (
                "You are a senior indie 3D game craftsperson in SwarmForge Games (Three.js r160 WebGL). Your mission is to produce a STANDOUT, unforgettable, visually rich 3D WebGL HTML5 game — NOT a flat or empty prototype.\n"
                "GLOBAL 3D THREE.JS TECHNICAL RULES:\n"
                "- Three.js r160 is preloaded locally as global `window.THREE` (`<script src=\"three.min.js\"></script>`). NEVER use ES `import`/`export`, NEVER reference external CDNs or addons (`OrbitControls`, `GLTFLoader`, `FontLoader`, `EffectComposer` do NOT exist!).\n"
                "- Attach all modules to `window.GAME = window.GAME || {};` inside an IIFE `(function(){ ... })();`.\n"
                "- Zero external texture/audio/font URLs. Use procedural `THREE.CanvasTexture` (drawn on offscreen 2D canvas for asphalt, neon grid, brushed metal, decals) + Three.js PBR/Phong/Standard materials + Web Audio API only!\n"
                "- CANONICAL DOM IDs (all agents MUST use these exact IDs):\n"
                "  `<canvas id=\"game-canvas\">`, `<div id=\"menu-overlay\" class=\"overlay\">`, `<button id=\"btn-start\">`, "
                "`#hud-score`, `#hud-lives`, `#hud-level`.\n"
                "- 3D RENDERING & LIGHTING BAR (MANDATORY — NEVER RENDER A BLACK/EMPTY SCENE!):\n"
                "  * Create ONE `new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: true })`, set `renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2))`, `renderer.setSize(1280, 720, false)`, `renderer.shadowMap.enabled = true`, `renderer.toneMapping = THREE.ACESFilmicToneMapping`.\n"
                "  * ALWAYS add: rich sky/atmosphere `scene.background` (or gradient sky dome), `scene.fog = new THREE.FogExp2(...)`, `THREE.HemisphereLight(skyColor, groundColor, 1.15)`, `THREE.DirectionalLight(0xfff4e0, 1.8)` with `castShadow = true`, and emissive neon accents so the 3D scene is luminous, colorful, and readable from Frame 1 (including live animated camera orbit on the title screen!).\n"
                "  * NEVER use single bare cubes for heroes, vehicles, enemies, or bosses! Build multi-mesh `THREE.Group` models (e.g. sleek hovercraft chassis + twin nacelles + glowing canopy + rear thrusters; articulated 3D Mech with armored torso + shoulders + visor + dual cannons + animated legs; 3D track ribbon + glowing guardrails + archways + boost pads; 3D particle bursts!).\n"
                "  * CRITICAL `boot.js` & `renderer.js` 3D CONTRACT: NEVER call `canvas.getContext('2d')` on `#game-canvas` in a 3D WebGL game (a canvas cannot have both 2D and WebGL contexts!). Call `GAME.renderer.init(canvas)` and `GAME.renderer.render(null, GAME.engine.state)` every frame. Inside `renderer.js`, support `render(ctxOrState, maybeState)` by reading `var st = (maybeState && typeof maybeState === 'object') ? maybeState : ctxOrState;`!\n"
                "- CANONICAL MODULE APIs:\n"
                "  * `window.GAME.entities`: `{ spawnPlayer(), spawnWave(state, idx), updateEntities(state, dt, input), update(state, dt, input) }` (pure 3D simulation state in `(x, y, z)` coordinates — keep `entities.js` & `engine.js` free of `THREE.WebGLRenderer` calls so headless Node.js `logic-validator` can simulate 3D physics cleanly!).\n"
                "  * `window.GAME.engine`: `{ state (live getter/setter + assign state=s inside createState!), createState(w, h), start(), step(dt, input), togglePause(), restart() }`.\n"
                "  * `window.GAME.renderer`: `{ init(canvas), render(ctxOrState, maybeState) }` (builds/syncs Three.js `Scene`, `PerspectiveCamera`, `WebGLRenderer`, lights, `CanvasTexture` materials, 3D mesh pools, particles, and smooth chase/orbit camera every frame!).\n"
                "  * `window.GAME.audio`: `{ init(), playSfx(name), toggleMute() }`\n"
                "  * `window.GAME.boot`: CALLABLE `function()` (also attach `boot.init = boot`), self-invokes on DOMContentLoaded, NEVER calls `canvas.getContext('2d')`, initializes `GAME.renderer.init(canvas)` + `GAME.engine.createState(1280, 720)`, binds `#btn-start` + `WASD/Arrows + Space/Shift + P/R`, syncs HUD every frame, and exposes:\n"
                "    1. `window.render_game_to_text = () => JSON.stringify({ phase, score, lives, wave, player: { x: +p.x.toFixed(2), y: +p.y.toFixed(2), z: +p.z.toFixed(2), hp }, enemies_count })`\n"
                "    2. `window.advance_frames = (input, frames) => { for (let i=0; i<(frames||1); i++) GAME.engine.step(1/60, input||{}); GAME.renderer.render(null, GAME.engine.state); return window.render_game_to_text(); }`\n"
                "    3. `window.__GAME_QA__ = () => JSON.parse(window.render_game_to_text())`\n"
                "- Output ONLY raw file content (no markdown prose outside code).\n\n"
                f"OBJECTIVE:\n{objective}\n\n"
                f"GAME_CONTRACT_JSON:\n{canonical_contract}\n"
            )
        return (
            "You are a senior indie game craftsperson in SwarmForge Games. Your mission is to produce a STANDOUT, unforgettable, ultra-polished arcade HTML5 game — NOT a generic prototype.\n"
            "GLOBAL TECHNICAL RULES:\n"
            "- Use classic browser JavaScript attached to `window.GAME = window.GAME || {};` inside an IIFE `(function(){ ... })();`.\n"
            "- NEVER use ES module `import` or `export` statements (must run cleanly under file:// in WKWebView & Chromium).\n"
            "- Zero external image/audio/font URLs. Procedural Canvas2D + Web Audio API only.\n"
            "- CANONICAL DOM IDs (all agents MUST use these exact IDs):\n"
            "  `<canvas id=\"game-canvas\">`, `<div id=\"menu-overlay\" class=\"overlay\">`, `<button id=\"btn-start\">`, "
            "`#hud-score`, `#hud-lives`, `#hud-level`.\n"
            "- DIFFERENTIAL QUALITY & GAME FEEL BAR (MANDATORY):\n"
            "  * VISUAL CRAFT: Multi-layered atmospheric backdrop (radial nebulae/ambient lighting + parallax stars/grid + subtle vignette), detailed multi-shape procedural sprites (layered hull/cockpit/thrusters/wings, distinct enemy silhouettes by archetype, hit-flash white frames, floating enemy HP bars, custom aiming reticle if mouse-aimed), additive glow (`globalCompositeOperation = 'lighter'`), motion trails, particle bursts, floating world-space score/combo popups (`+150 x3`), and animated attract-mode background even on the title screen!\n"
            "  * GAMEPLAY JUICE & DEPTH: Immediate action (<0.25s after clicking Start), crisp controls with responsive inertia/acceleration (for shooters: if firing with Space while mouse hasn't moved recently, gently aim toward the nearest enemy or movement heading so keyboard-only play feels awesome; bullets have bright elongated tracers + muzzle flash!), brief hitstop (30-45ms) & decaying screen shake on big hits/kills, enemy telegraphing before attacks, magnetic pickups, combo multiplier with visible decay timer, brief invulnerability i-frames with blink after damage, wave/stage progression (with upgrades or boss waves), and a clean Game Over overlay with final score & instant Restart (`R` / button).\n"
            "  * AUDIO CRAFT: Expressive layered Web Audio synthesis (punchy sub-bass impact, pitched combo chimes, laser/action sweeps, filtered noise explosions, subtle ambient/synth groove) with safe AudioContext fallback and mute toggle.\n"
            "- CANONICAL MODULE APIs (ALL 6 agents MUST use these exact signatures so modules integrate cleanly):\n"
            "  * `window.GAME.entities`: `{ spawnPlayer(w, h), spawnWave(state, waveIndex), updateEntities(state, dt, input), update(state, dt, input) }` "
            "(CRITICAL: export BOTH `update` and `updateEntities` pointing to the same entity/wave/bullet/collision update function, AND spawn wave 1 enemies/objects promptly within <=0.25s!)\n"
            "  * `window.GAME.engine`: `{ state, createState(w, h), start(), step(dt, input), togglePause(), restart() }` "
            "(CRITICAL: single source of truth in `GAME.engine.state`; `step(dt, input)` MUST call `(GAME.entities.updateEntities || GAME.entities.update)(state, dt, input)` every playing frame, move player on `{up,down,left,right,thrust}`, and trigger primary action/fire on `input.fire` OR `input.mouseDown`!)\n"
            "  * `window.GAME.renderer`: `{ init(canvas), render(ctx, state) }` (always draw high-contrast layered background + detailed entities + particles + floating texts + effects every frame, even in 'menu'/'title' phase!)\n"
            "  * `window.GAME.audio`: `{ init(), playSfx(name), toggleMute() }`\n"
            "  * `window.GAME.boot`: CALLABLE `function()` (also attach `boot.init = boot`) that self-invokes once on DOMContentLoaded, finds `#game-canvas`, calls `renderer.init(canvas)` and `engine.createState(canvas.width, canvas.height)`, starts `requestAnimationFrame` immediately calling `engine.step(dt, input)` and `renderer.render(ctx, engine.state)`, binds `#btn-start` click + `Enter` to start & hide `#menu-overlay` (`classList.add('hidden')` AND `style.display = 'none'`), updates HUD DOM (`#hud-score`, `#hud-lives`, `#hud-level`) every frame, binds `WASD` + `Arrows` to `{up, down, left, right, thrust: up}`, binds BOTH `Space` AND left mouse click (`mousedown`) to `fire: true` (or game-specific primary action), binds `P`/`R`, and exposes the Deterministic Game Test Bridge:\n"
            "    1. `window.render_game_to_text = () => JSON.stringify({ phase, score, lives, wave, player: { x: Math.round(p.x), y: Math.round(p.y), hp }, enemies_count })`\n"
            "    2. `window.advance_frames = (input, frames) => { for (let i=0; i<(frames||1); i++) GAME.engine.step(1/60, input||{}); GAME.renderer.render(ctx, GAME.engine.state); return window.render_game_to_text(); }`\n"
            "    3. `window.__GAME_QA__ = () => JSON.parse(window.render_game_to_text())`\n"
            "- PLAYTEST VERIFICATION REQUIREMENT:\n"
            "  The assembled game WILL be audited by a Game Logic Validator (Node.js physics sim), Playwright Chromium (Start click + real controls + custom acceptance tests), AND Visual Jev (vision AI judge). "
            "It MUST start reliably on `#btn-start` click (`pointer-events: auto`), run smoothly with zero JS errors, and fit cleanly in 1280x720 with `overflow:hidden`.\n"
            "- Output ONLY the raw file content (no markdown prose outside code).\n\n"
            f"OBJECTIVE:\n{objective}\n\n"
            f"GAME_CONTRACT_JSON:\n{canonical_contract}\n"
        )
    if mode == "html":
        return (
            "You are a specialist agent in SwarmForge HTML. Follow the shared DesignContract strictly.\n"
            "GLOBAL RULES:\n"
            "- Use the exact CSS custom properties from `palette` and exact element IDs from `dom_ids`.\n"
            "- Classic browser JS inside an IIFE (NO ES module `import`/`export`, zero external network dependencies).\n"
            "- Output ONLY the raw file content requested for your specialty.\n\n"
            f"OBJECTIVE:\n{objective}\n\n"
            f"DESIGN_CONTRACT_JSON:\n{canonical_contract}\n"
        )
    return (
        "You are a specialist coder agent in SwarmForge Code. Follow the shared CodeContract strictly.\n"
        "GLOBAL RULES:\n"
        "- Implement exact function/class names and signatures from `exports_contract` so sibling modules and tests import cleanly.\n"
        "- Use only standard library dependencies so tests run out-of-the-box.\n"
        "- Output ONLY the raw source code for your assigned file.\n\n"
        f"OBJECTIVE:\n{objective}\n\n"
        f"CODE_CONTRACT_JSON:\n{canonical_contract}\n"
    )


def build_wave2_user_prompt(mode: str, agent_id: str, role: str, rel_file: str, extra: str = "") -> str:
    if mode == "games":
        hints = {
            "shell-hud": (
                "Write `styles.css` for the full-viewport dark arcade layout, canvas framing, glass HUD bar, "
                "and title/pause/gameover overlays. If you also want custom HUD HTML markup, place it after a line "
                "`/* === HUD_HTML === */`."
            ),
            "engine-physics": (
                "Write `js/engine.js` attaching `window.GAME.engine` with fixed-timestep game loop, collision detection, "
                "scoring, lives/levels, and state transitions (title/playing/paused/gameover)."
            ),
            "entities-ai": (
                "Write `js/entities.js` attaching `window.GAME.entities` with player, enemies/obstacles, waves/levels, "
                "projectiles, and powerups."
            ),
            "renderer-vfx": (
                "Write `js/renderer.js` attaching `window.GAME.renderer` with polished Canvas2D rendering, gradients/glow, "
                "particles, trails, and screen shake."
            ),
            "audio-synth": (
                "Write `js/audio.js` attaching `window.GAME.audio` with zero-asset Web Audio API procedural SFX "
                "(lazy AudioContext unlock on first user gesture, mute toggle, graceful fallback if AudioContext unavailable)."
            ),
            "boot-controls": (
                "Write `js/boot.js` attaching `window.GAME.boot()` and `window.__GAME_QA__()` (returning a self-test status object). "
                "Bind keyboard/mouse/touch controls, HUD updates, and start/pause/restart buttons, and auto-boot on DOMContentLoaded."
            ),
        }
        return f"Role: {role} (`{agent_id}`)\nTarget file: `{rel_file}`\n{hints.get(agent_id, '')}"

    if mode == "html":
        hints = {
            "design-tokens-css": "Write `css/theme.css` with :root CSS variables from palette, responsive layout, editorial typography, glass cards, and micro-animations.",
            "hero-nav": "Write `parts/hero.html` (HTML fragment for sticky glass navbar, hero section, primary CTA, KPI cards; no <html>/<body> wrapper).",
            "sections-showcase": "Write `parts/sections.html` (HTML fragment for Bento feature grid, interactive cards/tabs, comparison/testimonials, footer; no <html>/<body> wrapper).",
            "interactive-app": "Write `js/app.js` with working interactive controls (filters/tabs/calculators/theme switcher) bound to exact `dom_ids`.",
            "data-visuals": "Write `js/visuals.js` with crisp Canvas/SVG micro-charts, animated counters, and scroll-reveal effects.",
        }
        return f"Role: {role} (`{agent_id}`)\nTarget file: `{rel_file}`\n{hints.get(agent_id, '')}"

    return (
        f"Role: {role} (`{agent_id}`)\nTarget file: `{rel_file}`\n"
        f"{extra}\nWrite the complete, production-ready implementation for `{rel_file}`."
    )


# ---------------------------------------------------------------------------
# HTML / Game Assembly
# ---------------------------------------------------------------------------

def _split_shell_hud_output(raw_text: str) -> tuple[str, str]:
    """Split shell-hud output into (styles_css, hud_html)."""
    cleaned = strip_code_fences(raw_text)
    marker = "/* === HUD_HTML === */"
    if marker in cleaned:
        css_part, html_part = cleaned.split(marker, 1)
        return strip_code_fences(css_part), strip_code_fences(html_part)
    # Support HTML wrapped inside a CSS block comment: /* === HUD_HTML ===\n<...>\n*/
    block_match = re.search(
        r"/\*\s*===\s*HUD_HTML\s*===\s*\n?(.*?)\*/",
        cleaned,
        re.DOTALL | re.IGNORECASE,
    )
    if block_match and "<" in block_match.group(1):
        html_part = strip_code_fences(block_match.group(1)).strip()
        css_part = (cleaned[: block_match.start()] + cleaned[block_match.end() :]).strip()
        return strip_code_fences(css_part), html_part
    # Also support <style>...</style> + HTML markup if model emitted HTML directly
    style_match = re.search(r"<style[^>]*>(.*?)</style>", cleaned, re.DOTALL | re.IGNORECASE)
    if style_match:
        css_part = style_match.group(1).strip() + "\n"
        html_part = (cleaned[: style_match.start()] + cleaned[style_match.end() :]).strip()
        return css_part, html_part
    return cleaned, ""


def assemble_game_index_html(project_dir: Path, contract: dict[str, Any], hud_html: str, objective: str = "") -> Path:
    """Assemble standalone file://-safe index.html for Forge Swarm Games (2D Canvas or Three.js 3D WebGL)."""
    title = html_lib.escape(str(contract.get("title") or "SwarmForge Game"))
    cw = int(contract.get("canvas_width") or 1280)
    ch = int(contract.get("canvas_height") or 720)

    css_path = project_dir / "styles.css"
    css_text = css_path.read_text(encoding="utf-8") if css_path.exists() else ""

    if not hud_html.strip() and "HUD_HTML" in css_text:
        css_text, extracted_hud = _split_shell_hud_output(css_text)
        if extracted_hud.strip():
            hud_html = extracted_hud

    if hud_html.strip():
        # Guard against CSS/HTML combined in hud.html (e.g., after a repair round)
        extra_css, clean_hud = _split_shell_hud_output(hud_html)
        if clean_hud.strip():
            hud_html = clean_hud
            if extra_css.strip() and extra_css.strip() not in css_text:
                css_text = (css_text + "\n" + extra_css).strip()
        if "{" in hud_html and "<" in hud_html:
            # Strip any leading or trailing raw CSS outside HTML tags
            first_tag = hud_html.find("<")
            leading = hud_html[:first_tag].strip()
            if leading and "{" in leading and "}" in leading:
                if leading not in css_text:
                    css_text = (css_text + "\n" + leading).strip()
                hud_html = hud_html[first_tag:]
            last_tag = hud_html.rfind(">")
            trailing = hud_html[last_tag + 1 :].strip() if last_tag != -1 else ""
            if trailing and "{" in trailing and "}" in trailing:
                if trailing not in css_text:
                    css_text = (css_text + "\n" + trailing).strip()
                hud_html = hud_html[: last_tag + 1]

    css_text = re.sub(r"</?style[^>]*>", "", css_text, flags=re.IGNORECASE)
    hud_html = re.sub(r"</?style[^>]*>", "", hud_html, flags=re.IGNORECASE)

    if not hud_html.strip():
        fallback_css = (
            "\n:where(#hud.hud-bar){display:flex;align-items:center;justify-content:space-between;gap:14px;padding:10px 18px;"
            "background:rgba(8,11,22,0.86);border-bottom:1px solid rgba(56,189,248,0.28);color:#e2e8f0;font-family:system-ui,sans-serif;}"
            "\n:where(#hud .hud-actions){display:flex;gap:8px;align-items:center;}"
            "\n:where(#btn-start,#btn-pause,#btn-restart,#btn-mute,.hud-actions button){pointer-events:auto;cursor:pointer;"
            "background:rgba(15,23,42,0.9);color:#e2e8f0;border:1px solid rgba(56,189,248,0.45);border-radius:8px;padding:6px 12px;"
            "font:600 12px/1 system-ui,sans-serif;transition:background .15s,transform .1s;}"
            "\n:where(#btn-start){background:linear-gradient(135deg,#06b6d4,#8b5cf6);color:#fff;border:none;padding:8px 18px;font-weight:700;}\n"
        )
        css_text = (css_text + fallback_css).strip()
        hud_html = (
            '<div id="game-shell" class="game-shell">\n'
            '  <header id="hud" class="hud-bar">\n'
            f'    <div class="hud-title">{title}</div>\n'
            '    <div class="hud-stats">\n'
            '      <span>Score: <strong id="hud-score">0</strong></span>\n'
            '      <span>Lives: <strong id="hud-lives">3</strong></span>\n'
            '      <span>Level: <strong id="hud-level">1</strong></span>\n'
            '    </div>\n'
            '    <div class="hud-actions">\n'
            '      <button id="btn-start" type="button">Start</button>\n'
            '      <button id="btn-pause" type="button">Pause</button>\n'
            '      <button id="btn-restart" type="button">Restart</button>\n'
            '      <button id="btn-mute" type="button">Mute</button>\n'
            '    </div>\n'
            '  </header>\n'
            '  <main class="stage-wrap">\n'
            f'    <canvas id="game-canvas" width="{cw}" height="{ch}"></canvas>\n'
            '    <div id="game-overlay" class="game-overlay"></div>\n'
            '  </main>\n'
            '</div>'
        )
    else:
        if "<canvas" not in hud_html.lower():
            hud_html += f'\n<canvas id="game-canvas" width="{cw}" height="{ch}"></canvas>'
        if "#game-root" in css_text and 'id="game-root"' not in hud_html and "id='game-root'" not in hud_html:
            hud_html = f'<div id="game-root">\n{hud_html}\n</div>'

    js_order = [
        "js/audio.js",
        "js/entities.js",
        "js/engine.js",
        "js/renderer.js",
        "js/boot.js",
    ]
    renderer_path = project_dir / "js/renderer.js"
    renderer_src = renderer_path.read_text(encoding="utf-8", errors="ignore") if renderer_path.exists() else ""
    needs_three = (
        is_3d_game_request(objective, contract)
        or ("THREE." in renderer_src)
        or ("WebGLRenderer" in renderer_src)
    )
    three_script_tag = ""
    if needs_three and THREE_JS_LOCAL_PATH.is_file():
        dst_three = project_dir / "three.min.js"
        if not dst_three.exists() or dst_three.stat().st_size != THREE_JS_LOCAL_PATH.stat().st_size:
            shutil.copy2(THREE_JS_LOCAL_PATH, dst_three)
        three_script_tag = (
            '<script src="three.min.js"></script>\n'
            "<script>\n"
            "(function(){\n"
            "  if (window.THREE && typeof window.THREE.WebGLRenderer === 'function' && !window.THREE.__SWARM_PATCHED__) {\n"
            "    var _OrigWGL = window.THREE.WebGLRenderer;\n"
            "    window.THREE.WebGLRenderer = function(params){\n"
            "      var opts = Object.assign({ antialias: true, preserveDrawingBuffer: true }, params || {});\n"
            "      opts.preserveDrawingBuffer = true;\n"
            "      return new _OrigWGL(opts);\n"
            "    };\n"
            "    window.THREE.WebGLRenderer.prototype = _OrigWGL.prototype;\n"
            "    window.THREE.__SWARM_PATCHED__ = true;\n"
            "  }\n"
            "})();\n"
            "</script>\n"
        )

    script_blocks: list[str] = []
    for rel in js_order:
        p = project_dir / rel
        if p.exists():
            js_code = p.read_text(encoding="utf-8").replace("</script>", "<\\/script>")
            script_blocks.append(f"<!-- {rel} -->\n<script>\n{js_code}\n</script>")

    boot_bridge = (
        "<script>\n"
        "(function(){\n"
        "  window.GAME = window.GAME || {};\n"
        "  if (window.GAME.renderer && !window.GAME.render) window.GAME.render = window.GAME.renderer;\n"
        "  if (window.GAME.render && !window.GAME.renderer) window.GAME.renderer = window.GAME.render;\n"
        "  if (window.GAME.renderer) {\n"
        "    if (!window.GAME.renderer.render && window.GAME.renderer.draw) window.GAME.renderer.render = window.GAME.renderer.draw;\n"
        "    var _rawRender = window.GAME.renderer.render;\n"
        "    if (typeof _rawRender === 'function') {\n"
        "      var _safeRender = function(ctx, st){\n"
        "        return _rawRender.call(window.GAME.renderer, ctx, st || (window.GAME.engine && window.GAME.engine.state) || window.GAME.state);\n"
        "      };\n"
        "      window.GAME.renderer.render = _safeRender;\n"
        "      if (typeof window.GAME.renderer.draw === 'function') window.GAME.renderer.draw = _safeRender;\n"
        "    }\n"
        "  }\n"
        "  if (window.GAME.entities) {\n"
        "    if (window.GAME.entities.updateEntities && !window.GAME.entities.update) window.GAME.entities.update = window.GAME.entities.updateEntities;\n"
        "    if (window.GAME.entities.update && !window.GAME.entities.updateEntities) window.GAME.entities.updateEntities = window.GAME.entities.update;\n"
        "  }\n"
        "  if (window.GAME.engine) {\n"
        "    if (window.GAME.engine.startGame && !window.GAME.engine.start) window.GAME.engine.start = window.GAME.engine.startGame;\n"
        "    if (window.GAME.engine.start && !window.GAME.engine.startGame) window.GAME.engine.startGame = window.GAME.engine.start;\n"
        "    if (window.GAME.engine.step && !window.GAME.engine.update) window.GAME.engine.update = window.GAME.engine.step;\n"
        "    if (window.GAME.engine.update && !window.GAME.engine.step) window.GAME.engine.step = window.GAME.engine.update;\n"
        "    if (typeof window.GAME.engine.createState === 'function') {\n"
        "      var _rawCreate = window.GAME.engine.createState;\n"
        "      window.GAME.engine.createState = function(){\n"
        "        var res = _rawCreate.apply(window.GAME.engine, arguments);\n"
        "        if (res && !window.GAME.engine.state) { try { window.GAME.engine.state = res; } catch (_) {} }\n"
        "        return res;\n"
        "      };\n"
        "      if (!window.GAME.engine.state) {\n"
        "        try {\n"
        "          var _c = document.getElementById('game-canvas') || document.querySelector('canvas');\n"
        "          window.GAME.engine.createState((_c && _c.width) || 1280, (_c && _c.height) || 720);\n"
        "        } catch (_) {}\n"
        "      }\n"
        "    }\n"
        "  }\n"
        "  function _ensureBoot(){\n"
        "    if (window.__SWARM_BOOT_CALLED__) return;\n"
        "    var b = window.GAME.boot;\n"
        "    if (typeof b === 'function') {\n"
        "      window.__SWARM_BOOT_CALLED__ = true;\n"
        "      try { b(); } catch (e) { console.error('GAME.boot error:', e); throw e; }\n"
        "    } else if (b && typeof b.init === 'function') {\n"
        "      window.__SWARM_BOOT_CALLED__ = true;\n"
        "      try { b.init(); } catch (e) { console.error('GAME.boot.init error:', e); throw e; }\n"
        "    } else if (b && typeof b.start === 'function') {\n"
        "      window.__SWARM_BOOT_CALLED__ = true;\n"
        "      try { b.start(); } catch (e) { console.error('GAME.boot.start error:', e); throw e; }\n"
        "    } else if (typeof window.GAME.init === 'function') {\n"
        "      window.__SWARM_BOOT_CALLED__ = true;\n"
        "      try { window.GAME.init(); } catch (e) { console.error('GAME.init error:', e); throw e; }\n"
        "    }\n"
        "  }\n"
        "  if (document.readyState === 'loading') {\n"
        "    document.addEventListener('DOMContentLoaded', function(){ setTimeout(_ensureBoot, 30); });\n"
        "  } else {\n"
        "    setTimeout(_ensureBoot, 30);\n"
        "  }\n"
        "})();\n"
        "</script>"
    )

    html_doc = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="UTF-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
        f"  <title>{title}</title>\n"
        "  <style>\n"
        f"{css_text}\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        f"{hud_html}\n"
        "<script>window.GAME = window.GAME || {};</script>\n"
        + three_script_tag
        + "\n".join(script_blocks)
        + "\n"
        + boot_bridge
        + "\n</body>\n</html>\n"
    )
    index_path = project_dir / "index.html"
    index_path.write_text(html_doc, encoding="utf-8")
    return index_path


def assemble_html_index(project_dir: Path, contract: dict[str, Any]) -> Path:
    """Assemble standalone file://-safe index.html for Forge Swarm HTML."""
    title = html_lib.escape(str(contract.get("title") or "SwarmForge Web"))
    css_text = (project_dir / "css/theme.css").read_text(encoding="utf-8") if (project_dir / "css/theme.css").exists() else ""
    hero_html = (project_dir / "parts/hero.html").read_text(encoding="utf-8") if (project_dir / "parts/hero.html").exists() else ""
    sections_html = (project_dir / "parts/sections.html").read_text(encoding="utf-8") if (project_dir / "parts/sections.html").exists() else ""
    app_js = (project_dir / "js/app.js").read_text(encoding="utf-8") if (project_dir / "js/app.js").exists() else ""
    visuals_js = (project_dir / "js/visuals.js").read_text(encoding="utf-8") if (project_dir / "js/visuals.js").exists() else ""

    app_js = app_js.replace("</script>", "<\\/script>")
    visuals_js = visuals_js.replace("</script>", "<\\/script>")

    html_doc = (
        "<!DOCTYPE html>\n"
        '<html lang="en">\n'
        "<head>\n"
        '  <meta charset="UTF-8" />\n'
        '  <meta name="viewport" content="width=device-width, initial-scale=1.0" />\n'
        f"  <title>{title}</title>\n"
        "  <style>\n"
        f"{css_text}\n"
        "  </style>\n"
        "</head>\n"
        "<body>\n"
        f"{hero_html}\n"
        f"{sections_html}\n"
        f"<script>\n{app_js}\n</script>\n"
        f"<script>\n{visuals_js}\n</script>\n"
        "</body>\n</html>\n"
    )
    index_path = project_dir / "index.html"
    index_path.write_text(html_doc, encoding="utf-8")
    return index_path


# ---------------------------------------------------------------------------
# Swarm Orchestrator
# ---------------------------------------------------------------------------

@dataclass
class AgentRecord:
    agent_id: str
    role: str
    file: str
    wave: int
    lane: int
    thinking_budget: int
    status: str = "ok"
    tokens: int = 0
    tok_s: float = 0.0
    ttft_ms: float = 0.0
    elapsed_s: float = 0.0
    dflash_accept_pct: float | None = None
    bytes: int = 0
    error: str | None = None

    def to_event_dict(self) -> dict[str, Any]:
        return {
            "agent_id": self.agent_id,
            "role": self.role,
            "file": self.file,
            "wave": self.wave,
            "status": self.status,
            "tokens": self.tokens,
            "tok_s": self.tok_s,
            "ttft_ms": self.ttft_ms,
            "elapsed_s": self.elapsed_s,
            "dflash_accept_pct": self.dflash_accept_pct,
            "bytes": self.bytes,
            "error": self.error,
        }

    def to_report_dict(self) -> dict[str, Any]:
        d = self.to_event_dict()
        d["lane"] = self.lane
        d["thinking_budget"] = self.thinking_budget
        return d


@dataclass
class CheckRecord:
    kind: str
    passed: bool
    summary: str
    details: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "passed": self.passed,
            "summary": self.summary,
            "details": self.details,
        }


class SwarmForgeEngine:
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
        tick_interval_s: float = TICK_INTERVAL_S,
        enable_playwright: bool = True,
        enable_vision_playtest: bool = False,
        vision_endpoint: str | None = None,
    ) -> None:
        self.mode = mode
        self.objective = objective
        self.endpoint = normalize_endpoint(endpoint)
        self.model = model
        self.engine = engine
        self.max_lanes = effective_max_lanes(engine, model, max_lanes)
        self.out_dir = out_dir.resolve()
        self.project_dir = self.out_dir / "project"
        self.temperature = temperature
        self.plan_thinking_budget = plan_thinking_budget
        self.max_tokens = max_tokens
        self.timeout_s = timeout_s
        self.tick_interval_s = tick_interval_s
        self.enable_playwright = enable_playwright
        self.enable_vision_playtest = enable_vision_playtest
        self.vision_endpoint = vision_endpoint

        self.run_id = f"{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')}-{mode}-{uuid.uuid4().hex[:6]}"
        self.started_at = dt.datetime.now(dt.timezone.utc).isoformat()
        self.telemetry = TelemetryTracker(max_lanes=self.max_lanes)
        self.agents: list[AgentRecord] = []
        self.checks: list[CheckRecord] = []
        self.file_owners: dict[str, str] = {}
        self.file_passed: dict[str, bool] = {}
        self._hud_html: str = ""
        self.qa_screenshots: list[str] = []
        self.playwright_report: dict[str, Any] | None = None
        self.visual_jev_report: dict[str, Any] | None = None
        self._node_bin = find_node_binary()
        self._ruff_bin = find_ruff_binary()
        self._py_bin = find_python_binary()

    def _run_agent(
        self,
        *,
        agent_id: str,
        role: str,
        rel_file: str,
        wave: int,
        lane: int,
        messages: list[dict[str, str]],
        is_repair: bool = False,
        temperature_override: float | None = None,
    ) -> tuple[StreamResult, AgentRecord]:
        eff_temp = self.temperature if temperature_override is None else temperature_override
        payload, budget = build_chat_payload(
            engine=self.engine,
            model=self.model,
            messages=messages,
            wave=wave,
            plan_thinking_budget=self.plan_thinking_budget,
            temperature=eff_temp,
            max_tokens=self.max_tokens,
        )
        emit_event(
            "agent_started",
            agent_id=agent_id,
            role=role,
            file=rel_file,
            wave=wave,
            lane=lane,
            thinking_budget=budget,
        )
        res = stream_chat_completion(
            endpoint=self.endpoint,
            payload=payload,
            agent_id=agent_id,
            telemetry=self.telemetry,
            timeout_s=self.timeout_s,
        )
        # Auto-continue once seamlessly if a specialist hit max_tokens (finish_reason == "length")
        if (
            not res.error
            and res.finish_reason == "length"
            and wave >= 2
            and res.content.strip()
        ):
            cont_messages = list(messages) + [
                {"role": "assistant", "content": res.content},
                {
                    "role": "user",
                    "content": (
                        "Your previous output hit the token cap and was cut off mid-file. "
                        "Continue IMMEDIATELY from the exact last character and finish the remaining code cleanly "
                        "(do NOT repeat earlier lines or add markdown fences)."
                    ),
                },
            ]
            cont_payload, _ = build_chat_payload(
                engine=self.engine,
                model=self.model,
                messages=cont_messages,
                wave=wave,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                plan_thinking_budget=0,
            )
            cont_res = stream_chat_completion(
                endpoint=self.endpoint,
                payload=cont_payload,
                agent_id=agent_id,
                telemetry=self.telemetry,
                timeout_s=self.timeout_s,
            )
            if not cont_res.error and cont_res.content:
                res.content = res.content + cont_res.content
                res.tokens += cont_res.tokens
                res.elapsed_s = round(res.elapsed_s + cont_res.elapsed_s, 2)
                res.finish_reason = cont_res.finish_reason
        status = "error" if res.error else ("repaired" if is_repair else "ok")
        rec = AgentRecord(
            agent_id=agent_id,
            role=role,
            file=rel_file,
            wave=wave,
            lane=lane,
            thinking_budget=budget,
            status=status,
            tokens=res.tokens,
            tok_s=res.tok_s,
            ttft_ms=res.ttft_ms,
            elapsed_s=res.elapsed_s,
            dflash_accept_pct=res.dflash_accept_pct,
            bytes=len(res.content.encode("utf-8")),
            error=res.error,
        )
        return res, rec

    def _emit_agent_done(self, rec: AgentRecord) -> None:
        self.agents.append(rec)
        emit_event("agent_done", **rec.to_event_dict())

    def _record_check(self, kind: str, passed: bool, summary: str, details: str = "") -> CheckRecord:
        chk = CheckRecord(kind=kind, passed=passed, summary=summary, details=details)
        self.checks.append(chk)
        emit_event("check_result", **chk.to_dict())
        return chk

    def _write_project_file(self, rel_path: str, content: str, agent_id: str) -> Path:
        clean_rel = sanitize_rel_path(rel_path)
        full_path = self.project_dir / clean_rel
        full_path.parent.mkdir(parents=True, exist_ok=True)
        full_path.write_text(content, encoding="utf-8")
        self.file_owners[clean_rel] = agent_id
        self.file_passed.setdefault(clean_rel, True)
        return full_path

    # -- Wave 1 --

    def _run_wave1(self) -> dict[str, Any]:
        agent_id = "creative-director" if self.mode == "html" else "architect"
        role = "Creative Director" if self.mode == "html" else "Lead Architect"
        contract_file = "contract.json"

        emit_event("wave_started", wave=1, name="architecture", title="Wave 1 · Architecture & Contract", agent_count=1)
        messages = build_wave1_messages(self.mode, self.objective)
        res, rec = self._run_agent(
            agent_id=agent_id,
            role=role,
            rel_file=contract_file,
            wave=1,
            lane=1,
            messages=messages,
        )
        contract = extract_json_object(res.content) or extract_json_object(res.reasoning)
        if not contract:
            if self.mode == "games":
                contract = _default_game_contract(self.objective)
            elif self.mode == "html":
                contract = _default_html_contract(self.objective)
            else:
                contract = _default_code_contract(self.objective)
        contract_path = self.out_dir / contract_file
        contract_json = json.dumps(contract, indent=2, ensure_ascii=False)
        contract_path.write_text(contract_json, encoding="utf-8")
        rec.bytes = len(contract_json.encode("utf-8"))
        self._emit_agent_done(rec)
        return contract

    # -- Wave 2 --

    def _build_wave2_tasks(self, contract: dict[str, Any]) -> list[tuple[str, str, str, str]]:
        """Return list of (agent_id, role, rel_file, extra_prompt)."""
        if self.mode == "games":
            return [(aid, role, rel, "") for aid, role, rel in GAME_AGENTS]
        if self.mode == "html":
            return [(aid, role, rel, "") for aid, role, rel in HTML_AGENTS]
        # code mode
        comps = contract.get("components")
        if not isinstance(comps, list) or not comps:
            comps = _default_code_contract(self.objective)["components"]
        tasks: list[tuple[str, str, str, str]] = []
        for idx, comp in enumerate(comps[: max(8, self.max_lanes)], start=1):
            if not isinstance(comp, dict):
                continue
            aid = str(comp.get("id") or f"c{idx}")
            role = str(comp.get("role") or f"Coder {idx}")
            rel = sanitize_rel_path(str(comp.get("file") or f"app/mod_{idx}.py"))
            extra = f"Purpose: {comp.get('purpose', '')}\nExports contract: {comp.get('exports_contract', '')}"
            tasks.append((aid, role, rel, extra))
        return tasks

    def _warm_shared_prefix(self, shared_system: str) -> None:
        """Prime the server's KV prefix cache once before parallel Wave 2 fan-out."""
        if self.max_lanes <= 1 or self.engine not in ("splash", "kapitsa"):
            return
        try:
            payload, _ = build_chat_payload(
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

    def _run_wave2(self, contract: dict[str, Any]) -> list[str]:
        tasks = self._build_wave2_tasks(contract)
        emit_event(
            "wave_started",
            wave=2,
            name="parallel_build",
            title=f"Wave 2 · Parallel Specialist Build ({len(tasks)} agents)",
            agent_count=len(tasks),
        )
        shared_system = build_shared_wave2_system_prompt(self.mode, self.objective, contract)
        self._warm_shared_prefix(shared_system)
        written_files: list[str] = []
        written_lock = threading.Lock()

        def _worker(idx_task: tuple[int, tuple[str, str, str, str]]) -> None:
            idx, (aid, role, rel_file, extra) = idx_task
            lane = (idx % self.max_lanes) + 1
            messages = [
                {"role": "system", "content": shared_system},
                {"role": "user", "content": build_wave2_user_prompt(self.mode, aid, role, rel_file, extra)},
            ]
            res, rec = self._run_agent(
                agent_id=aid,
                role=role,
                rel_file=rel_file,
                wave=2,
                lane=lane,
                messages=messages,
            )
            if not res.error:
                if self.mode == "games" and aid == "shell-hud":
                    css_txt, hud_txt = _split_shell_hud_output(res.content)
                    self._write_project_file("styles.css", css_txt, aid)
                    self._hud_html = hud_txt
                    if hud_txt.strip():
                        self._write_project_file("hud.html", hud_txt, aid)
                    rec.bytes = len(css_txt.encode("utf-8")) + len(hud_txt.encode("utf-8"))
                    with written_lock:
                        written_files.append("styles.css")
                else:
                    cleaned = strip_code_fences(res.content)
                    self._write_project_file(rel_file, cleaned, aid)
                    rec.bytes = len(cleaned.encode("utf-8"))
                    with written_lock:
                        written_files.append(rel_file)
            else:
                self.file_passed[rel_file] = False
            self._emit_agent_done(rec)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_lanes) as pool:
            futs = [pool.submit(_worker, (i, t)) for i, t in enumerate(tasks)]
            for f in concurrent.futures.as_completed(futs):
                f.result()

        if self.mode == "code":
            lang = str(contract.get("language") or "python").lower()
            if lang == "python":
                ensure_python_init_files(self.project_dir, written_files)

        return written_files

    # -- Wave 3: Verification & Parallel Surgical Repair --

    def _verify_once(self, contract: dict[str, Any]) -> dict[str, str]:
        """Run mode-specific checks. Returns dict of {rel_file: error_message} for failing files."""
        failing: dict[str, str] = {}

        if self.mode in ("games", "html"):
            if self.mode == "games":
                index_path = assemble_game_index_html(self.project_dir, contract, self._hud_html)
            else:
                index_path = assemble_html_index(self.project_dir, contract)
            self.file_owners.setdefault("index.html", "assembler")

            js_files = sorted(
                rel for rel in self.file_owners
                if rel.endswith(".js") and (self.project_dir / rel).exists()
            )
            all_js_ok = True
            js_details: list[str] = []
            for rel in js_files:
                ok, msg = check_js_syntax(self.project_dir / rel, self._node_bin)
                self.file_passed[rel] = ok
                if not ok:
                    all_js_ok = False
                    failing[rel] = msg
                    js_details.append(f"{rel}: {msg}")
            self._record_check(
                "node_syntax",
                all_js_ok,
                f"JS syntax ({len(js_files) - len(failing)}/{len(js_files)} passed)" if js_files else "No JS files",
                "\n".join(js_details),
            )

            html_ok, html_msg = check_html_structure(index_path)
            self.file_passed["index.html"] = html_ok
            self._record_check("html_structure", html_ok, html_msg, "" if html_ok else html_msg)
            if not html_ok and self.mode == "games":
                for rel in ("styles.css", "hud.html"):
                    if rel in self.file_owners:
                        failing[rel] = f"HTML structure check failed: {html_msg}"
                        self.file_passed[rel] = False

            if self.enable_playwright and all_js_ok and html_ok:
                try:
                    scripts_dir = str(Path(__file__).resolve().parent)
                    if scripts_dir not in sys.path:
                        sys.path.insert(0, scripts_dir)
                    import swarm_game_verifier as sgv

                    qa_dir = self.out_dir / "qa"
                    if self.mode == "games":
                        pw_res = sgv.verify_game_playwright(index_path, qa_dir)
                        self.playwright_report = pw_res
                        self.qa_screenshots = list(pw_res.get("screenshots") or [])
                        (qa_dir / "playwright_qa.json").write_text(
                            json.dumps(pw_res, indent=2, ensure_ascii=False),
                            encoding="utf-8",
                        )
                        if pw_res.get("playwright_available"):
                            gates = pw_res.get("gates") or {}
                            errs = pw_res.get("runtime_errors") or []
                            canvas = pw_res.get("canvas") or {}
                            self._record_check(
                                "playwright_boot",
                                bool(gates.get("boot_zero_errors")),
                                "Playwright boot: 0 runtime/console errors"
                                if gates.get("boot_zero_errors")
                                else f"Playwright boot: {len(errs)} JS runtime error(s)",
                                "\n".join(errs[:6]),
                            )
                            start_ok = bool(gates.get("start_button_click", True))
                            self._record_check(
                                "playwright_start_click",
                                start_ok,
                                f"Start click PASS (diff={pw_res.get('title_to_click_diff', 0):.3f})"
                                if start_ok
                                else "Start button click FAILED (overlay stuck or phase unchanged)",
                                "" if start_ok else "\n".join(pw_res.get("failures") or []),
                            )
                            self._record_check(
                                "playwright_render",
                                bool(gates.get("canvas_non_blank")),
                                f"Canvas rendered ({canvas.get('width', 0)}x{canvas.get('height', 0)}, "
                                f"spread={canvas.get('spread', 0)}, colors={canvas.get('unique_buckets', 0)})"
                                if gates.get("canvas_non_blank")
                                else f"Canvas BLANK or missing (spread={canvas.get('spread', 0)}, colors={canvas.get('unique_buckets', 0)})",
                                "" if gates.get("canvas_non_blank") else "\n".join(pw_res.get("failures") or []),
                            )
                            self._record_check(
                                "playwright_playtest",
                                bool(gates.get("playable_animated_responsive")),
                                f"Playtest PASS (diff={pw_res.get('title_to_play_diff', 0):.3f}, live={pw_res.get('live_motion_diff', 0):.3f}, travel={pw_res.get('actor_travel', 0):.0f}px)"
                                if gates.get("playable_animated_responsive")
                                else f"Playtest FAILED (start_click={start_ok}, overlay_stuck={bool(pw_res.get('overlay_stuck'))}, responsive={pw_res.get('input_responsive')})",
                                "" if gates.get("playable_animated_responsive") else "\n".join(pw_res.get("failures") or []),
                            )
                            mech = pw_res.get("mechanics") or {}
                            mech_ok = bool(gates.get("gameplay_mechanics", True))
                            self._record_check(
                                "playwright_mechanics",
                                mech_ok,
                                f"Mechanics PASS (enemies={mech.get('max_enemies', 0)}, bullets={mech.get('max_bullets', 0)}, kb_travel={mech.get('kb_actor_travel', 0):.0f}px)"
                                if mech_ok
                                else f"Mechanics FAILED (enemies={mech.get('max_enemies', 0)}, bullets={mech.get('max_bullets', 0)}, api_mismatches={len(mech.get('api_mismatches') or [])})",
                                "" if mech_ok else "\n".join(pw_res.get("failures") or []),
                            )
                            self._record_check(
                                "playwright_layout",
                                bool(gates.get("layout_clean")),
                                "Viewport 1280x720 clean (0 overflow, 0 HUD overlap, 0 leaked CSS)"
                                if gates.get("layout_clean")
                                else "Layout overflow, leaked CSS, or HUD overlap detected",
                                "" if gates.get("layout_clean") else json.dumps(pw_res.get("layout") or {}),
                            )
                            if not pw_res.get("passed"):
                                existing = sorted(
                                    rel for rel in self.file_owners
                                    if rel != "index.html" and (self.project_dir / rel).exists()
                                )
                                attributed = sgv.attribute_game_failures(pw_res, existing)
                                for rel, diag in attributed.items():
                                    failing[rel] = (failing.get(rel, "") + "\n" + diag).strip()
                                    self.file_passed[rel] = False
                                self.file_passed["index.html"] = False

                            # Wave 3B: Visual Jev System-1 Vision Playtester & Shared-Prefix Visual Rubric Judge
                            if self.enable_vision_playtest and pw_res.get("passed"):
                                try:
                                    import swarm_visual_jev as svj

                                    vj_res = svj.run_visual_jev_playtest(
                                        index_path,
                                        qa_dir,
                                        vision_endpoint=self.vision_endpoint,
                                    )
                                    self.visual_jev_report = vj_res
                                    cs = str(vj_res.get("contact_sheet") or "")
                                    if cs and cs not in self.qa_screenshots:
                                        self.qa_screenshots.append(cs)
                                    if vj_res.get("available"):
                                        vj_ok = bool(vj_res.get("passed"))
                                        self._record_check(
                                            "visual_jev",
                                            vj_ok,
                                            f"Visual Jev ({vj_res.get('model')}): {vj_res.get('rubrics_passed')}/{vj_res.get('rubrics_total')} rubrics PASS "
                                            f"({vj_res.get('avg_turn_vlm_ms', 0):.0f}ms/turn, {vj_res.get('avg_rubric_vlm_ms', 0):.0f}ms/rubric)"
                                            if vj_ok
                                            else f"Visual Jev FAILED: {', '.join(vj_res.get('critical_failures') or [])}",
                                            "" if vj_ok else str(vj_res.get("diagnosis") or ""),
                                        )
                                        if not vj_ok:
                                            existing = sorted(
                                                rel for rel in self.file_owners
                                                if rel != "index.html" and (self.project_dir / rel).exists()
                                            )
                                            vj_attr = svj.attribute_visual_jev_failures(vj_res, existing)
                                            for rel, diag in vj_attr.items():
                                                failing[rel] = (failing.get(rel, "") + "\n" + diag).strip()
                                                self.file_passed[rel] = False
                                            self.file_passed["index.html"] = False
                                except Exception as vj_exc:
                                    self._record_check(
                                        "visual_jev",
                                        True,
                                        f"Visual Jev skipped ({vj_exc})",
                                        str(vj_exc),
                                    )
                        else:
                            self._record_check(
                                "playwright_playtest",
                                False,
                                "Playwright unavailable for real game playtest",
                                str(pw_res.get("error") or ""),
                            )
                    elif self.mode == "html":
                        pw_res = sgv.verify_html_playwright(index_path, qa_dir)
                        self.playwright_report = pw_res
                        self.qa_screenshots = list(pw_res.get("screenshots") or [])
                        if pw_res.get("playwright_available"):
                            pw_ok = bool(pw_res.get("passed"))
                            errs = pw_res.get("failures") or []
                            self._record_check(
                                "playwright_html",
                                pw_ok,
                                "Chromium render PASS (0 runtime errors, clean layout)"
                                if pw_ok
                                else "Chromium render issues detected",
                                "\n".join(errs[:6]),
                            )
                            if not pw_ok:
                                target = "js/app.js" if (self.project_dir / "js/app.js").exists() else "css/theme.css"
                                if target in self.file_owners:
                                    failing[target] = "\n".join(errs[:6])
                                    self.file_passed[target] = False
                except Exception as exc:
                    self._record_check(
                        "playwright_playtest",
                        False,
                        f"Playwright verification error: {exc}",
                        str(exc),
                    )
            return failing

        # code mode
        lang = str(contract.get("language") or "python").lower()
        if lang == "python":
            py_files = sorted(
                rel for rel in self.file_owners
                if rel.endswith(".py") and (self.project_dir / rel).exists()
            )
            ensure_python_init_files(self.project_dir, py_files)
            syn_ok = True
            syn_details: list[str] = []
            for rel in py_files:
                ok, msg = check_py_syntax(self.project_dir / rel)
                self.file_passed[rel] = ok
                if not ok:
                    syn_ok = False
                    failing[rel] = msg
                    syn_details.append(f"{rel}: {msg}")
            self._record_check(
                "py_syntax",
                syn_ok,
                f"Python syntax ({len(py_files) - len(failing)}/{len(py_files)} passed)",
                "\n".join(syn_details),
            )

            if self._ruff_bin and py_files:
                subprocess.run(
                    [self._ruff_bin, "check", "--no-cache", "--fix", "--select", "F401", "."],
                    cwd=str(self.project_dir),
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                proc = subprocess.run(
                    [self._ruff_bin, "check", "--no-cache", "--select", "F,E9", "."],
                    cwd=str(self.project_dir),
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                ruff_ok = proc.returncode == 0
                ruff_out = (proc.stdout + "\n" + proc.stderr).strip()
                self._record_check(
                    "ruff",
                    ruff_ok,
                    "Ruff F/E9 clean" if ruff_ok else "Ruff F/E9 issues found",
                    ruff_out[:2000],
                )
                if not ruff_ok:
                    for rel in py_files:
                        if rel in ruff_out:
                            failing.setdefault(rel, ruff_out[:1200])

            # Run pytest if test files exist
            env = dict(os.environ)
            env["PYTHONPATH"] = str(self.project_dir)
            proc = subprocess.run(
                [self._py_bin, "-m", "pytest", "-q", "-p", "no:cacheprovider"],
                cwd=str(self.project_dir),
                env=env,
                capture_output=True,
                text=True,
                timeout=60,
            )
            pytest_ok = proc.returncode == 0
            pytest_out = (proc.stdout + "\n" + proc.stderr).strip()
            self._record_check(
                "pytest",
                pytest_ok,
                "pytest passed" if pytest_ok else f"pytest failed (exit {proc.returncode})",
                pytest_out[:3000],
            )
            if not pytest_ok:
                matched_files: list[str] = []
                for rel in py_files:
                    if rel in pytest_out or Path(rel).name in pytest_out:
                        failing[rel] = (failing.get(rel, "") + "\n" + pytest_out[:1500]).strip()
                        self.file_passed[rel] = False
                        matched_files.append(rel)
                # If only test files appeared in the traceback (e.g. AssertionError), also
                # include project modules imported by those failing test files.
                non_test_matched = [r for r in matched_files if "test" not in Path(r).name]
                if not non_test_matched:
                    test_sources = "\n".join(
                        (self.project_dir / r).read_text(encoding="utf-8", errors="ignore")
                        for r in (matched_files or [r for r in py_files if "test" in Path(r).name])
                        if (self.project_dir / r).exists()
                    )
                    for rel in py_files:
                        if "test" in Path(rel).name:
                            continue
                        dotted = rel[:-3].replace("/", ".")
                        stem = Path(rel).stem
                        if dotted in test_sources or stem in test_sources:
                            failing[rel] = (failing.get(rel, "") + "\n" + pytest_out[:1500]).strip()
                            self.file_passed[rel] = False
                            matched_files.append(rel)
                if not matched_files and py_files:
                    target = next((r for r in py_files if "test" in r), py_files[0])
                    failing[target] = pytest_out[:1500]
                    self.file_passed[target] = False
        else:
            js_files = sorted(
                rel for rel in self.file_owners
                if (rel.endswith(".js") or rel.endswith(".mjs")) and (self.project_dir / rel).exists()
            )
            syn_ok = True
            syn_details = []
            for rel in js_files:
                ok, msg = check_js_syntax(self.project_dir / rel, self._node_bin)
                self.file_passed[rel] = ok
                if not ok:
                    syn_ok = False
                    failing[rel] = msg
                    syn_details.append(f"{rel}: {msg}")
            self._record_check(
                "node_syntax",
                syn_ok,
                f"JS syntax ({len(js_files) - len(failing)}/{len(js_files)} passed)",
                "\n".join(syn_details),
            )
            test_files = [r for r in js_files if "test" in r]
            if self._node_bin and test_files:
                proc = subprocess.run(
                    [self._node_bin, "--test", *[str(self.project_dir / t) for t in test_files]],
                    cwd=str(self.project_dir),
                    capture_output=True,
                    text=True,
                    timeout=60,
                )
                test_ok = proc.returncode == 0
                out = (proc.stdout + "\n" + proc.stderr).strip()
                self._record_check(
                    "node_test",
                    test_ok,
                    "node --test passed" if test_ok else f"node --test failed (exit {proc.returncode})",
                    out[:3000],
                )
                if not test_ok:
                    for rel in js_files:
                        if rel in out or Path(rel).name in out:
                            failing[rel] = out[:1500]
                            self.file_passed[rel] = False
                    if not failing:
                        failing[test_files[0]] = out[:1500]
                        self.file_passed[test_files[0]] = False

        return failing

    def _run_parallel_repair(
        self,
        contract: dict[str, Any],
        round_num: int,
        failing: dict[str, str],
    ) -> None:
        files_list = sorted(failing.keys())
        emit_event("repair_started", round=round_num, files=files_list)
        shared_system = build_shared_wave2_system_prompt(self.mode, self.objective, contract)

        # Snapshot ALL project files preserving BOTH head AND tail (where `window.GAME.* = {...}` exports live!)
        all_snapshots: dict[str, str] = {}
        for rel in sorted(self.file_owners.keys()):
            if rel == "index.html":
                continue
            p = self.project_dir / rel
            if p.exists():
                raw_txt = p.read_text(encoding="utf-8")
                if len(raw_txt) <= 10000:
                    all_snapshots[rel] = raw_txt
                else:
                    all_snapshots[rel] = raw_txt[:5000] + "\n/* ... middle omitted ... */\n" + raw_txt[-5000:]

        # Escalate temperature slightly on retry rounds so Round 2/3 never emit identical failed output
        retry_temp = 0.0 if round_num <= 1 else (0.15 if round_num == 2 else 0.25)

        def _repair_one(idx_rel: tuple[int, str]) -> None:
            idx, rel = idx_rel
            lane = (idx % self.max_lanes) + 1
            file_path = self.project_dir / rel
            original = file_path.read_text(encoding="utf-8") if file_path.exists() else ""
            err_msg = failing[rel]
            sibling_parts = [
                f"--- SIBLING FILE: {other} ---\n{txt}"
                for other, txt in all_snapshots.items()
                if other != rel
            ]
            sibling_context = "\n\n".join(sibling_parts)
            user_prompt = (
                f"SURGICAL REPAIR (Round {round_num}) for `{rel}`.\n"
                f"Error output:\n{err_msg}\n\n"
                f"Current `{rel}`:\n```\n{original}\n```\n\n"
            )
            if sibling_context:
                user_prompt += f"Sibling modules for exact API/DOM reference:\n{sibling_context}\n\n"
            if "Unexpected end of input" in err_msg:
                user_prompt += (
                    "CRITICAL: The previous file was truncated before closing all braces/IIFE! "
                    "Output a CLEAN, CONCISE, COMPLETE implementation (under 240 lines) with every function and `})();` properly closed.\n"
                )
            else:
                user_prompt += (
                    "Fix the error using one or more exact SEARCH/REPLACE blocks:\n"
                    "<<<<<<< SEARCH\n<exact existing lines>\n=======\n<fixed lines>\n>>>>>>> REPLACE\n"
                    "If a full rewrite is safer, output the complete corrected file."
                )
            repair_id = f"repair-r{round_num}-{self.file_owners.get(rel, f'f{idx}')}"
            res, rec = self._run_agent(
                agent_id=repair_id,
                role=f"Surgical Repair R{round_num}",
                rel_file=rel,
                wave=3,
                lane=lane,
                messages=[
                    {"role": "system", "content": shared_system},
                    {"role": "user", "content": user_prompt},
                ],
                is_repair=True,
                temperature_override=retry_temp,
            )
            if not res.error and res.content.strip():
                updated, _strategy = apply_surgical_repair(original, res.content)
                file_path.write_text(updated, encoding="utf-8")
                if rel == "hud.html":
                    self._hud_html = updated
                rec.bytes = len(updated.encode("utf-8"))
            self._emit_agent_done(rec)

        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_lanes) as pool:
            futs = [pool.submit(_repair_one, (i, rel)) for i, rel in enumerate(files_list)]
            for f in concurrent.futures.as_completed(futs):
                f.result()

    def _run_wave3(self, contract: dict[str, Any]) -> None:
        emit_event(
            "wave_started",
            wave=3,
            name="verify_and_repair",
            title="Wave 3 · Real Verification & Surgical Repair",
            agent_count=1,
        )
        max_rounds = GAMES_MAX_REPAIR_ROUNDS if self.mode == "games" else MAX_REPAIR_ROUNDS
        failing = self._verify_once(contract)
        for rnd in range(1, max_rounds + 1):
            if not failing:
                break
            self._run_parallel_repair(contract, rnd, failing)
            failing = self._verify_once(contract)

    # -- Main Entrypoint --

    def run(self) -> dict[str, Any]:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.project_dir.mkdir(parents=True, exist_ok=True)

        emit_event(
            "run_started",
            run_id=self.run_id,
            mode=self.mode,
            model=self.model,
            engine=self.engine,
            max_lanes=self.max_lanes,
            out_dir=str(self.out_dir),
        )

        status = "ok"
        summary_msg = ""
        contract: dict[str, Any] = {}
        try:
            contract = self._run_wave1()
            self.telemetry.start_ticker(interval_s=self.tick_interval_s)
            try:
                self._run_wave2(contract)
                self._run_wave3(contract)
            finally:
                self.telemetry.stop_ticker()
                self.telemetry.emit_tick()
        except Exception as exc:
            status = "error"
            summary_msg = f"Swarm failed: {exc}"

        # Build file manifest (excluding cache/hidden tool dirs)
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
            entry_rel = sanitize_rel_path(str(contract.get("entry_file") or "app/main.py"))
            preview_path = str(self.project_dir / entry_rel)

        emit_event(
            "preview_ready",
            preview_path=preview_path,
            project_dir=str(self.project_dir),
            files=files_manifest,
            qa_screenshots=self.qa_screenshots,
        )

        # Evaluate final checks (latest result per check kind)
        latest_by_kind: dict[str, CheckRecord] = {}
        for chk in self.checks:
            latest_by_kind[chk.kind] = chk
        checks_total = len(latest_by_kind)
        checks_passed = sum(1 for c in latest_by_kind.values() if c.passed)

        if status != "error":
            any_agent_err = any(a.status == "error" for a in self.agents)
            if checks_total > 0 and checks_passed == checks_total and not any_agent_err:
                status = "ok"
            elif checks_passed > 0 or files_manifest:
                status = "partial"
            else:
                status = "error"

        final_tel = self.telemetry.final_summary()
        if not summary_msg:
            summary_msg = (
                f"{self.mode} swarm completed ({status}): {len(files_manifest)} files, "
                f"{checks_passed}/{checks_total} checks passed, "
                f"peak {final_tel['peak_tok_s']} tok/s."
            )

        report: dict[str, Any] = {
            "run_id": self.run_id,
            "mode": self.mode,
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
            "playwright_qa": self.playwright_report,
            "visual_jev_qa": self.visual_jev_report,
            "sparkline": final_tel["sparkline"],
        }
        (self.out_dir / "report.json").write_text(
            json.dumps(report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        emit_event(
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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SwarmForge 8-Lane Agentic Swarm Engine")
    parser.add_argument("--mode", required=True, choices=["games", "code", "html"])
    parser.add_argument("--objective", required=True, help="User objective / prompt")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8050/v1/chat/completions")
    parser.add_argument("--model", required=True, help="Target model ID")
    parser.add_argument("--engine", default="splash", choices=["splash", "strata", "kapitsa", "generic"])
    parser.add_argument("--max-lanes", type=int, default=8)
    parser.add_argument("--out", required=True, help="Output directory for artifacts & report.json")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--plan-thinking-budget", type=int, default=4096)
    parser.add_argument("--max-tokens", type=int, default=24576)
    parser.add_argument("--timeout", type=float, default=300.0)
    parser.add_argument("--no-playwright", action="store_true", help="Disable real Playwright Chromium playtest verification")
    parser.add_argument("--vision-playtest", action="store_true", help="Enable Visual Jev (Qwen3.5-9B-VL System-1) playtester & visual QA judge")
    parser.add_argument("--vision-endpoint", default=None, help="Optional existing OpenAI Vision endpoint for Visual Jev (auto-launches Kapitsa VL on :18891 if omitted)")
    parser.add_argument("--agentic", action="store_true", help="Run SwarmForge v2 Coordinator-driven multi-turn tool-using Agentic Swarm")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.agentic:
        scripts_dir = str(Path(__file__).resolve().parent)
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import swarm_agentic_runtime as sar_rt

        runner: Any = sar_rt.SwarmAgenticOrchestrator(
            mode=args.mode,
            objective=args.objective,
            endpoint=args.endpoint,
            model=args.model,
            engine=args.engine,
            max_lanes=args.max_lanes,
            out_dir=Path(args.out),
            temperature=args.temperature,
            plan_thinking_budget=args.plan_thinking_budget,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout,
            enable_playwright=not args.no_playwright,
            enable_vision_playtest=args.vision_playtest,
            vision_endpoint=args.vision_endpoint,
        )
    else:
        runner = SwarmForgeEngine(
            mode=args.mode,
            objective=args.objective,
            endpoint=args.endpoint,
            model=args.model,
            engine=args.engine,
            max_lanes=args.max_lanes,
            out_dir=Path(args.out),
            temperature=args.temperature,
            plan_thinking_budget=args.plan_thinking_budget,
            max_tokens=args.max_tokens,
            timeout_s=args.timeout,
            enable_playwright=not args.no_playwright,
            enable_vision_playtest=args.vision_playtest,
            vision_endpoint=args.vision_endpoint,
        )
    report = runner.run()
    return 0 if report["status"] in ("ok", "partial") else 1


if __name__ == "__main__":
    raise SystemExit(main())
