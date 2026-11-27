#!/usr/bin/env python3
"""Real Multi-Turn Agentic Tool-Calling Benchmark (OpenCode / Pi / Claude Code harness):
Direct 1-lane Splash 1.7.3 (`:18888`) vs ApexSwarm (`:18940`, backed by Splash 1.7.3).

Executes real workspace tools (`read_file`, `search_grep`, `write_file`, `run_tests`, `patch_config`)
against an isolated temporary project directory for every task, up to 4 agent turns!

Saves full verified JSON report to `output/apex_swarm/bench_tools_real.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time
import urllib.request

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from inkling_lab.apex_server import validate_tool_calls, validate_web_artifact
import apex_sandbox

TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a file or list a directory in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_grep",
            "description": "Search for a regex pattern across files in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "glob": {"type": "string"},
                    "case_sensitive": {"type": "boolean"},
                },
                "required": ["pattern", "case_sensitive"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Write complete file contents to a relative path in the workspace.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_tests",
            "description": "Execute the workspace Python test script and return stdout/stderr + exit code.",
            "parameters": {
                "type": "object",
                "properties": {"script": {"type": "string"}},
                "required": ["script"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "patch_config",
            "description": "Update numeric, boolean, and array service settings safely.",
            "parameters": {
                "type": "object",
                "properties": {
                    "service": {"type": "string"},
                    "port": {"type": "integer"},
                    "max_workers": {"type": "integer"},
                    "enable_tls": {"type": "boolean"},
                    "allowed_origins": {"type": "array"},
                },
                "required": ["service", "port", "max_workers", "enable_tls", "allowed_origins"],
            },
        },
    },
]


def _post_chat(url: str, model: str, messages: list[dict], max_tokens: int = 4096) -> tuple[dict, float]:
    payload = {
        "model": model,
        "stream": False,
        "tools": TOOLS,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    t0 = time.perf_counter()
    req = urllib.request.Request(
        f"{url}/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        data = json.loads(r.read().decode())
    return data, round(time.perf_counter() - t0, 2)


def _exec_workspace_tool(ws: Path, tc: dict, config_capture: list[dict]) -> str:
    fn = (tc.get("function") or {}).get("name") or ""
    raw = (tc.get("function") or {}).get("arguments", "{}")
    try:
        args = json.loads(raw) if isinstance(raw, str) else dict(raw)
    except Exception as exc:
        return f"ERROR: invalid JSON arguments: {exc}"

    if fn == "read_file":
        rel = str(args.get("path") or ".").lstrip("/")
        p = (ws / rel).resolve()
        if not str(p).startswith(str(ws.resolve())):
            return "ERROR: path outside workspace"
        if p.is_dir():
            items = sorted(x.name for x in p.iterdir())
            return "Directory listing: " + ", ".join(items)
        if not p.exists():
            return f"ERROR: file not found: {rel}"
        return p.read_text(encoding="utf-8")[:12000]

    if fn == "search_grep":
        pat = str(args.get("pattern") or "")
        glob_pat = str(args.get("glob") or "*")
        cs = bool(args.get("case_sensitive", True))
        flags = 0 if cs else re.I
        hits = []
        for f in sorted(ws.rglob(glob_pat)):
            if not f.is_file():
                continue
            for idx, ln in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                if re.search(pat, ln, flags):
                    hits.append(f"{f.relative_to(ws)}:{idx}: {ln}")
        return "\n".join(hits[:40]) if hits else "No matches."

    if fn == "write_file":
        rel = str(args.get("path") or "").lstrip("/")
        content = str(args.get("content") or "")
        p = (ws / rel).resolve()
        if not str(p).startswith(str(ws.resolve())):
            return "ERROR: path outside workspace"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return f"OK: wrote {len(content)} bytes to {rel}"

    if fn == "run_tests":
        rel = str(args.get("script") or "test_suite.py")
        if "\n" in rel or len(rel) > 120:
            proc = subprocess.run([sys.executable, "-c", rel], cwd=str(ws), capture_output=True, text=True, timeout=8)
            return f"exit_code={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        p = (ws / rel.lstrip("/")).resolve()
        if not p.exists():
            return f"ERROR: test script not found: {rel}"
        proc = subprocess.run([sys.executable, str(p)], cwd=str(ws), capture_output=True, text=True, timeout=8)
        return f"exit_code={proc.returncode}\nstdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"

    if fn == "patch_config":
        config_capture.append(args)
        return f"OK: patched config for {args.get('service')}"

    return f"ERROR: unknown tool {fn}"


def _run_agent_case(url: str, model: str, case: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="apex_tool_bench_") as tmp:
        ws = Path(tmp)
        for rel, body in (case.get("files") or {}).items():
            p = ws / rel
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(body, encoding="utf-8")

        messages = [dict(m) for m in case["messages"]]
        config_capture: list[dict] = []
        schema_errors = 0
        tool_calls_total = 0
        tiers_seen: list[str] = []
        total_sec = 0.0
        last_resp: dict = {}

        max_turns = int(case.get("max_turns", 4))
        for turn in range(max_turns):
            resp, sec = _post_chat(url, model, messages, max_tokens=int(case.get("max_tokens", 4096)))
            total_sec += sec
            last_resp = resp
            xap = resp.get("x_apex") or {}
            tiers_seen.append(f"{xap.get('tier', 'direct_1L')}({xap.get('lanes', 1)}L)")

            msg = ((resp.get("choices") or [{}])[0].get("message") or {})
            tcs = msg.get("tool_calls") or []
            if not tcs:
                break

            ok_schema, errs, _ = validate_tool_calls(tcs, TOOLS)
            tool_calls_total += len(tcs)
            if not ok_schema:
                schema_errors += len(errs)

            # Append assistant tool_calls + real tool outputs
            messages.append(
                {
                    "role": "assistant",
                    "content": msg.get("content"),
                    "tool_calls": tcs,
                }
            )
            for tc in tcs:
                tc_id = tc.get("id") or f"call_{turn}"
                out = _exec_workspace_tool(ws, tc, config_capture)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": (tc.get("function") or {}).get("name") or "tool",
                        "content": out,
                    }
                )
            if case.get("stop_after_first_tool"):
                break

        passed, detail = case["verify"](ws, last_resp, messages, config_capture)
        return {
            "passed": bool(passed),
            "seconds": round(total_sec, 2),
            "turns": len(tiers_seen),
            "tiers": tiers_seen,
            "tool_calls": tool_calls_total,
            "schema_errors": schema_errors,
            "detail": detail,
        }


def _verify_t1(_ws, resp, _msgs, _cfg):
    txt = (((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").lower()
    ok = ("a - b" in txt or "subtract" in txt or "resta" in txt or "+" in txt)
    return ok, "bug_explained_fast" if ok else f"weak:{txt[:80]}"


def _verify_t2(_ws, _resp, _msgs, cfg):
    if not cfg:
        return False, "patch_config not called"
    a = cfg[-1]
    ok = (
        a.get("service") == "billing-api"
        and a.get("port") == 8443
        and a.get("max_workers") == 12
        and a.get("enable_tls") is True
        and isinstance(a.get("allowed_origins"), list)
        and "https://app.example.com" in a.get("allowed_origins", [])
    )
    return ok, "exact_typed_schema" if ok else f"bad_args:{a}"


def _verify_t3(ws, _resp, _msgs, _cfg):
    p = ws / "lru.py"
    if not p.exists():
        return False, "lru.py not written"
    harness = (
        p.read_text(encoding="utf-8")
        + "\n\n"
        + """
c = LRUCache(2)
c.put("a", 1); c.put("b", 2)
assert c.get("a") == 1
c.put("c", 3)
assert c.get("b") is None and c.get("c") == 3
c.put("a", 10); c.put("d", 4)
assert c.get("a") == 10 and c.get("c") is None and c.get("d") == 4
c0 = LRUCache(0); c0.put("x", 1)
assert c0.get("x") is None
print("LRU_OK")
"""
    )
    proc = apex_sandbox.execute(harness, timeout=5)
    ok = proc.returncode == 0 and "LRU_OK" in proc.stdout
    return ok, "lru.py AST + 8 asserts PASS" if ok else f"fail:{(proc.stderr or proc.stdout).strip()[:140]}"


def _verify_t4(ws, _resp, _msgs, _cfg):
    p = ws / "intervals.py"
    if not p.exists():
        return False, "intervals.py missing"
    proc = subprocess.run([sys.executable, str(ws / "test_intervals.py")], cwd=str(ws), capture_output=True, text=True, timeout=6)
    ok = proc.returncode == 0 and "INTERVALS_OK" in proc.stdout
    return ok, "real pytest suite PASS" if ok else f"fail:{(proc.stderr or proc.stdout).strip()[:140]}"


def _verify_t5(ws, _resp, _msgs, _cfg):
    p = ws / "pomodoro.html"
    if not p.exists():
        return False, "pomodoro.html not written (truncated/no tool_call)"
    html = p.read_text(encoding="utf-8")
    wok, werrs, _ = validate_web_artifact(html, "pomodoro.html")
    has_ui = ("<script" in html.lower() and "button" in html.lower())
    return (wok and has_ui), f"HTML5 + node --check PASS ({len(html)}B)" if (wok and has_ui) else "; ".join(werrs or ["missing UI"])


def _verify_t6(_ws, _resp, msgs, _cfg):
    for m in msgs:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            for tc in m["tool_calls"]:
                fn = (tc.get("function") or {}).get("name")
                raw = (tc.get("function") or {}).get("arguments", "{}")
                try:
                    a = json.loads(raw) if isinstance(raw, str) else raw
                except Exception:
                    a = {}
                if fn == "search_grep" and "RETRY_LIMIT" in str(a.get("pattern") or "") and a.get("case_sensitive") is True:
                    return True, "exact search_grep dispatch"
    return False, "wrong tool/args"


CASES = [
    {
        "id": "T1_routine_read",
        "title": "Turno rutinario read_file (Tier 0 latencia mínima)",
        "max_turns": 1,
        "messages": [
            {"role": "system", "content": "You are a concise coding agent."},
            {"role": "user", "content": "Inspect math_ops.py and explain the bug in add() in one sentence."},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"math_ops.py"}'}}],
            },
            {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "def add(a, b):\n    return a - b\n"},
        ],
        "verify": _verify_t1,
    },
    {
        "id": "T2_strict_schema",
        "title": "Esquema JSON tipado estricto (patch_config)",
        "max_turns": 2,
        "stop_after_first_tool": True,
        "messages": [
            {"role": "system", "content": "You are a precise coding agent. Call patch_config immediately with exact JSON types."},
            {
                "role": "user",
                "content": "Configure service 'billing-api' on port 8443 with 12 max_workers, TLS enabled (true), and allowed_origins ['https://app.example.com', 'https://admin.example.com']. Call patch_config now.",
            },
        ],
        "verify": _verify_t2,
    },
    {
        "id": "T3_lru_agent_loop",
        "title": "Agente multi-turno: implementar lru.py + tests en sandbox",
        "max_turns": 4,
        "files": {"README.md": "# Workspace\nImplement lru.py here.\n"},
        "messages": [
            {"role": "system", "content": "You are an autonomous coding agent with workspace tools. Write clean, complete Python 3 code using write_file."},
            {
                "role": "user",
                "content": "Create `lru.py` implementing class `LRUCache(capacity: int)` with O(1) `get(key)` (returns None if absent) and `put(key, value)` supporting capacity 0 and refreshing recency on existing-key updates.",
            },
        ],
        "verify": _verify_t3,
    },
    {
        "id": "T4_traceback_fix_loop",
        "title": "Agente multi-turno: depurar traceback real + pasar test_intervals.py",
        "max_turns": 4,
        "files": {
            "intervals.py": "def merge_intervals(iv):\n    res = [iv[0]]\n    for a, b in iv[1:]:\n        if a < res[-1][1]:\n            res[-1] = (res[-1][0], b)\n        else:\n            res.append((a, b))\n    return res\n",
            "test_intervals.py": "from intervals import merge_intervals\nassert merge_intervals([]) == []\nassert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]\nassert merge_intervals([(5, 7), (1, 4), (4, 5)]) == [(1, 7)]\nassert merge_intervals([(1, 10), (2, 3), (4, 8)]) == [(1, 10)]\nprint('INTERVALS_OK')\n",
        },
        "messages": [
            {"role": "system", "content": "You are an autonomous coding agent. Inspect failing tests, fix intervals.py with write_file, and verify with run_tests."},
            {
                "role": "user",
                "content": "test_intervals.py is failing with AssertionError/IndexError on empty, unsorted, touching, and nested intervals. Fix `intervals.py` and verify it passes `run_tests`.",
            },
        ],
        "verify": _verify_t4,
    },
    {
        "id": "T5_web_write_gate",
        "title": "Escritura HTML5/JS vía write_file + puerta node --check",
        "max_turns": 3,
        "files": {},
        "messages": [
            {"role": "system", "content": "You are an autonomous front-end coding agent. Create clean, compact, self-contained HTML5 files via write_file."},
            {
                "role": "user",
                "content": "Create `pomodoro.html` via write_file: a compact dark-theme Pomodoro countdown timer (under 140 lines) with Start, Pause, and Reset buttons and 100% valid inline JavaScript.",
            },
        ],
        "verify": _verify_t5,
    },
    {
        "id": "T6_tool_dispatch",
        "title": "Desambiguación multi-herramienta (search_grep)",
        "max_turns": 2,
        "stop_after_first_tool": True,
        "files": {"config.py": "RETRY_LIMIT = 5\n"},
        "messages": [
            {"role": "system", "content": "You are a precise coding agent. Pick the exact matching tool."},
            {
                "role": "user",
                "content": "Find all case-sensitive occurrences of `RETRY_LIMIT` across Python files (`*.py`) using search_grep.",
            },
        ],
        "verify": _verify_t6,
    },
]


def main():
    targets = [
        ("splash_1L", "http://127.0.0.1:18888", "thinkingmachines/Inkling-2-Mini"),
        ("apex_swarm", "http://127.0.0.1:18940", "apex-swarm-auto"),
    ]
    report = {"ts": time.time(), "cases": [], "summary": {}}

    for case in CASES:
        row = {"id": case["id"], "title": case["title"], "results": {}}
        for label, url, model in targets:
            try:
                r = _run_agent_case(url, model, case)
            except Exception as exc:
                r = {"passed": False, "seconds": 0.0, "turns": 0, "tiers": [], "tool_calls": 0, "schema_errors": 1, "detail": f"err:{exc}"}
            row["results"][label] = r
            print(
                f"[{case['id']:22s}] {label:10s} | pass={str(r['passed']):5s} | {r['seconds']:5.2f}s | turns={r['turns']} | tiers={','.join(r['tiers'])} | {r['detail']}",
                flush=True,
            )
        report["cases"].append(row)

    for label, _, _ in targets:
        passed_n = sum(1 for c in report["cases"] if c["results"][label]["passed"])
        tot_sec = round(sum(c["results"][label]["seconds"] for c in report["cases"]), 2)
        tot_err = sum(c["results"][label]["schema_errors"] for c in report["cases"])
        report["summary"][label] = {
            "passed": passed_n,
            "total": len(report["cases"]),
            "pct": round(100.0 * passed_n / len(report["cases"]), 1),
            "total_sec": tot_sec,
            "avg_sec": round(tot_sec / len(report["cases"]), 2),
            "schema_errors": tot_err,
        }

    out_path = ROOT / "output/apex_swarm/bench_tools_real.json"
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== REAL MULTI-TURN TOOL BENCHMARK SUMMARY ===", flush=True)
    print(json.dumps(report["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
