#!/usr/bin/env python3
"""Cloud >2,000 tok/s Ultra-Wide Async Benchmark Harness for ApexSwarm.

Measures real end-to-end effective and raw aggregate tok/s against any generic
OpenAI-compatible multi-model remote cloud endpoint across three workloads:
  (a) 8-file Parallel Code Scaffold fan-out (`inkling_lab.parallel_scaffold`)
  (b) 16-32x async multi-task swarm batch (`OverlappedPipelineExecutor.run_fanout_batch`)
  (c) Speculative Multi-Family Racing with deterministic verification & early
      task cancellation (`SpeculativeMultiFamilyRacer`)

Usage (live endpoint):
    python scripts/bench_cloud_2000tps.py \
      --url http://127.0.0.1:8080/v1 \
      --models model-fast,model-primary,model-specialist \
      --concurrency 24 \
      --budget-usd 2.0

Usage (offline deterministic dry-run self-test):
    python scripts/bench_cloud_2000tps.py --dry-run --output /path/to/out.json
"""

from __future__ import annotations

import argparse
import ast
import asyncio
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import re
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab.cloud_turbo import (
    ChatFn,
    ModelLaneSpec,
    OverlappedPipelineExecutor,
    SpeculativeMultiFamilyRacer,
    make_openai_chat_fn,
)
from inkling_lab.parallel_scaffold import ScaffoldSpec, run_parallel_scaffold


DEFAULT_OUTPUT = REPO_ROOT / "benchmarks" / "rd_2026_12_10_cloud_2000tps.json"

SCAFFOLD_8_FILES: tuple[str, ...] = (
    "models.py",
    "storage.py",
    "pricing.py",
    "scheduler.py",
    "validator.py",
    "metrics.py",
    "service.py",
    "cli.py",
)

SCAFFOLD_8_PROMPT = (
    "Create a clean modular Python 3.12 task-billing & job-scheduler toolkit with these exact 8 files: "
    + ", ".join(SCAFFOLD_8_FILES)
    + ". Requirements: dataclasses for Job/Invoice/MetricEvent in models.py; in-memory thread-safe repository "
    "in storage.py; tiered compute cost calculator in pricing.py; priority queue scheduler in scheduler.py; "
    "input schema validator in validator.py; rolling latency/throughput aggregator in metrics.py; "
    "unified facade orchestrating all modules in service.py; and argparse CLI entrypoint in cli.py. "
    "Use standard library only and ensure every cross-file import and symbol matches cleanly."
)

SWARM_BATCH_TEMPLATES: tuple[str, ...] = (
    "Implement a Python class `TokenBucket` with `allow(now, cost=1)` and `refill_rate` using stdlib only. Keep it concise and complete.",
    "Write a Python function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` handling unsorted and touching intervals.",
    "Implement a minimal deterministic `LRUCache(capacity)` using `collections.OrderedDict` with `get`, `put`, and `stats()`.",
    "Write a Python parser `parse_cron_field(expr: str, lo: int, hi: int) -> list[int]` supporting `*`, ranges, steps, and comma lists.",
    "Implement a lock-free-style copy-on-write config snapshot store in Python with atomic swap and version counter.",
    "Write a Python helper `diff_json(a, b)` that returns a list of structured path-level changes (`added`, `removed`, `changed`).",
    "Implement a Python sliding-window p50/p95/p99 latency tracker with bounded memory (`deque(maxlen=N)`).",
    "Write a Python topological sort function `topo_sort(graph: dict[str, list[str]]) -> list[str]` that raises `ValueError` on cycles.",
)

RACE_TASKS: tuple[dict[str, Any], ...] = (
    {
        "id": "race_interval_merge",
        "prompt": (
            "Write a standalone Python function `solve(intervals)` that merges overlapping closed integer "
            "intervals `[(start, end), ...]` and returns a sorted list of disjoint merged tuples. "
            "Return ONLY a single ```python``` block."
        ),
        "expected_symbol": "solve",
        "smoke_checks": [
            ("solve([(1, 3), (2, 6), (8, 10), (15, 18)])", [(1, 6), (8, 10), (15, 18)]),
            ("solve([(1, 4), (4, 5)])", [(1, 5)]),
            ("solve([])", []),
        ],
    },
    {
        "id": "race_rle_codec",
        "prompt": (
            "Write standalone Python functions `encode_rle(s: str) -> str` and `decode_rle(s: str) -> str` "
            "for ASCII alphabetic strings (e.g. 'aaabbc' -> '3a2b1c' and back, empty -> ''). "
            "Return ONLY a single ```python``` block."
        ),
        "expected_symbol": "encode_rle",
        "smoke_checks": [
            ("encode_rle('aaabbc')", "3a2b1c"),
            ("decode_rle('3a2b1c')", "aaabbc"),
            ("decode_rle(encode_rle('w'))", "w"),
        ],
    },
    {
        "id": "race_json_contract",
        "prompt": (
            'Return ONLY valid JSON (no markdown prose) matching: '
            '{"service": "router", "max_concurrency": 32, "quorum": 1, "modes": ["scaffold", "batch", "race"]}'
        ),
        "json_required_keys": ("service", "max_concurrency", "quorum", "modes"),
    },
)


def _extract_python_code(text: str) -> str:
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", flags=re.S | re.I)
    if blocks:
        return max(blocks, key=len).strip()
    return (text or "").strip()


def _make_race_verifier(task: dict[str, Any]):
    """Build a deterministic zero-LLM verifier for each race task."""
    if "json_required_keys" in task:
        req_keys = tuple(task["json_required_keys"])

        def _verify_json(content: str) -> tuple[bool, float, str]:
            txt = (content or "").strip()
            m = re.search(r"```json\s*(\{.*?\})\s*```", txt, flags=re.S | re.I)
            raw = m.group(1) if m else txt
            start, end = raw.find("{"), raw.rfind("}")
            if start < 0 or end <= start:
                return False, 0.0, "no_json_object"
            try:
                obj = json.loads(raw[start : end + 1])
            except Exception as exc:
                return False, 0.0, f"invalid_json:{exc}"
            if not isinstance(obj, dict):
                return False, 0.0, "not_dict"
            missing = [k for k in req_keys if k not in obj]
            if missing:
                return False, 0.25, f"missing_keys:{','.join(missing)}"
            return True, 1.0, "valid_json_contract"

        return _verify_json

    expected_sym = str(task.get("expected_symbol") or "solve")
    checks = list(task.get("smoke_checks") or [])

    def _verify_py(content: str) -> tuple[bool, float, str]:
        code = _extract_python_code(content)
        if not code:
            return False, 0.0, "empty_code"
        try:
            tree = ast.parse(code)
        except SyntaxError as exc:
            return False, 0.0, f"syntax_error:{exc.msg}"
        # Basic safety check before local sandboxed exec on tiny pure functions
        for node in ast.walk(tree):
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    if root in ("os", "subprocess", "sys", "socket", "shutil", "pathlib"):
                        return False, 0.0, f"disallowed_import:{root}"
        ns: dict[str, Any] = {"__builtins__": {"len": len, "range": range, "sorted": sorted, "list": list, "tuple": tuple, "int": int, "str": str, "min": min, "max": max, "enumerate": enumerate, "zip": zip, "sum": sum, "abs": abs, "ValueError": ValueError, "TypeError": TypeError}}
        try:
            exec(compile(tree, "<race_candidate>", "exec"), ns, ns)
        except Exception as exc:
            return False, 0.1, f"exec_error:{type(exc).__name__}"
        if expected_sym not in ns or not callable(ns[expected_sym]):
            return False, 0.2, f"missing_symbol:{expected_sym}"
        passed_cnt = 0
        for expr, expected in checks:
            try:
                got = eval(expr, ns, ns)
                if got == expected:
                    passed_cnt += 1
            except Exception:
                continue
        if passed_cnt == len(checks):
            return True, 1.0, f"passed_{passed_cnt}/{len(checks)}"
        return False, round(passed_cnt / max(1, len(checks)), 3), f"passed_{passed_cnt}/{len(checks)}"

    return _verify_py


def _make_dry_run_chat_fn(model_name: str, lane_index: int) -> ChatFn:
    """Deterministic local mock ChatFn for --dry-run verification without live endpoints."""
    # Simulate realistic fast/primary/specialist latency profiles in milliseconds (scaled down 100x)
    delay_s = [0.025, 0.065, 0.110][lane_index % 3]

    async def _mock_call(payload: dict[str, Any]) -> dict[str, Any]:
        await asyncio.sleep(delay_s)
        msgs = payload.get("messages") or []
        user_txt = str((msgs[-1] or {}).get("content") or "") if msgs else ""
        sys_txt = str((msgs[0] or {}).get("content") or "") if msgs else ""

        if "symbol contract JSON" in user_txt:
            contract = {
                "architecture": "Modular 8-file stdlib task billing and scheduler toolkit.",
                "files": {
                    fn: {"role": f"Module {fn}", "exports": [f"get_{fn[:-3]}_info() -> dict"], "imports_from": []}
                    for fn in SCAFFOLD_8_FILES
                },
            }
            content = json.dumps(contract, indent=2)
            c_tok = 320
        elif "Implement ONLY `" in user_txt:
            m = re.search(r"Implement ONLY `([^`]+)`", user_txt)
            fname = m.group(1) if m else "module.py"
            mod_name = fname.rsplit(".", 1)[0]
            content = (
                f'"""Auto-generated dry-run module {fname}."""\n\n'
                f"from dataclasses import dataclass\n\n\n"
                f"@dataclass\nclass {mod_name.title()}Record:\n    name: str\n    value: int = 0\n\n\n"
                f"def get_{mod_name}_info() -> dict[str, str]:\n"
                f'    return {{"module": "{mod_name}", "status": "ok"}}\n'
            )
            c_tok = 380
        elif "solve(intervals)" in user_txt:
            content = (
                "```python\n"
                "def solve(intervals):\n"
                "    if not intervals:\n"
                "        return []\n"
                "    ordered = sorted((int(a), int(b)) for a, b in intervals)\n"
                "    out = [ordered[0]]\n"
                "    for s, e in ordered[1:]:\n"
                "        ps, pe = out[-1]\n"
                "        if s <= pe:\n"
                "            out[-1] = (ps, max(pe, e))\n"
                "        else:\n"
                "            out.append((s, e))\n"
                "    return out\n"
                "```"
            )
            c_tok = 160
        elif "encode_rle" in user_txt:
            content = (
                "```python\n"
                "def encode_rle(s: str) -> str:\n"
                "    if not s:\n"
                "        return ''\n"
                "    out = []\n"
                "    cur, cnt = s[0], 1\n"
                "    for ch in s[1:]:\n"
                "        if ch == cur:\n"
                "            cnt += 1\n"
                "        else:\n"
                "            out.append(f'{cnt}{cur}')\n"
                "            cur, cnt = ch, 1\n"
                "    out.append(f'{cnt}{cur}')\n"
                "    return ''.join(out)\n\n"
                "def decode_rle(s: str) -> str:\n"
                "    out = []\n"
                "    num = ''\n"
                "    for ch in s:\n"
                "        if ch.isdigit():\n"
                "            num += ch\n"
                "        else:\n"
                "            out.append(ch * int(num or '1'))\n"
                "            num = ''\n"
                "    return ''.join(out)\n"
                "```"
            )
            c_tok = 220
        elif '"max_concurrency": 32' in user_txt:
            content = json.dumps(
                {"service": "router", "max_concurrency": 32, "quorum": 1, "modes": ["scaffold", "batch", "race"]}
            )
            c_tok = 64
        else:
            content = (
                "```python\n"
                f"# Dry-run response from {model_name}\n"
                "def run_task(x: int) -> int:\n"
                "    return x * 2\n"
                "```"
            )
            c_tok = 260

        p_tok = max(32, (len(sys_txt) + len(user_txt)) // 4)
        return {
            "id": f"dryrun-{model_name}",
            "model": model_name,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": p_tok, "completion_tokens": c_tok, "total_tokens": p_tok + c_tok},
        }

    return _mock_call


async def run_benchmark_suite(args: argparse.Namespace) -> dict[str, Any]:
    """Execute selected cloud throughput scenarios and return structured benchmark report."""
    models = [m.strip() for m in str(args.models).split(",") if m.strip()]
    if not models:
        models = ["cloud-fast", "cloud-primary", "cloud-specialist"]

    scenarios_raw = [s.strip().lower() for s in str(args.scenarios).split(",") if s.strip()]
    if not scenarios_raw or "all" in scenarios_raw:
        scenarios = ["scaffold", "batch", "race"]
    else:
        scenarios = scenarios_raw

    cost_p = float(args.cost_prompt_per_1m)
    cost_c = float(args.cost_completion_per_1m)
    budget_usd = float(args.budget_usd)
    concurrency = max(1, int(args.concurrency))
    batch_size = max(1, int(args.batch_size))

    session = None
    if not args.dry_run:
        if not args.url:
            raise ValueError("--url (or env APEX_CLOUD_URL) is required unless --dry-run is set")
        import aiohttp

        connector = aiohttp.TCPConnector(limit=max(64, concurrency * 2))
        session = aiohttp.ClientSession(connector=connector)

    try:
        lanes: list[ModelLaneSpec] = []
        families = ("fast", "primary", "specialist")
        for idx, mdl in enumerate(models):
            chat_fn = (
                _make_dry_run_chat_fn(mdl, idx)
                if args.dry_run
                else make_openai_chat_fn(
                    args.url,
                    api_key=args.api_key,
                    timeout_s=float(args.timeout_s),
                    session=session,
                )
            )
            lanes.append(
                ModelLaneSpec(
                    lane_id=f"lane_{idx}_{families[idx % len(families)]}",
                    model=mdl,
                    family=families[idx % len(families)],
                    chat_fn=chat_fn,
                    base_url=("dry-run://local" if args.dry_run else args.url),
                    temperature=0.15,
                    max_tokens=int(args.max_tokens),
                    timeout_s=float(args.timeout_s),
                    extra_payload={"chat_template_kwargs": {"enable_thinking": False}},
                    cost_per_1m_prompt_usd=cost_p,
                    cost_per_1m_completion_usd=cost_c,
                )
            )

        executor = OverlappedPipelineExecutor()
        results: dict[str, Any] = {}
        total_cost_usd = 0.0
        peak_effective_tps = 0.0
        peak_raw_tps = 0.0

        # Scenario (a): 8-file Parallel Code Scaffold fan-out
        if "scaffold" in scenarios and total_cost_usd < budget_usd:
            primary_lane = lanes[0]
            spec = ScaffoldSpec(files=SCAFFOLD_8_FILES, primary_lang="python")
            sc_res = await run_parallel_scaffold(
                SCAFFOLD_8_PROMPT,
                spec,
                chat_fn=primary_lane.chat_fn,
                model=primary_lane.model,
            )
            wall = max(1e-6, float(sc_res.wall_sec))
            c_tok = int(sc_res.usage.get("completion_tokens") or 0)
            p_tok = int(sc_res.usage.get("prompt_tokens") or 0)
            sc_cost = (p_tok / 1e6) * cost_p + (c_tok / 1e6) * cost_c
            total_cost_usd += sc_cost
            eff_tps = c_tok / wall
            peak_effective_tps = max(peak_effective_tps, eff_tps)
            peak_raw_tps = max(peak_raw_tps, eff_tps)
            results["scaffold_8file"] = {
                "model": primary_lane.model,
                "file_count": len(sc_res.files),
                "wall_sec": round(wall, 4),
                "effective_tps": round(eff_tps, 2),
                "raw_aggregate_tps": round(eff_tps, 2),
                "audit_issues_initial": len(sc_res.audit_issues_initial),
                "audit_issues_final": len(sc_res.audit_issues_final),
                "repaired_files": sc_res.repaired_files,
                "estimated_cost_usd": round(sc_cost, 6),
                "usage": sc_res.usage,
            }

        # Scenario (b): 16-32x async multi-task swarm batch
        if "batch" in scenarios and total_cost_usd < budget_usd:
            batch_lane = lanes[0]
            items = [
                (
                    f"task_{i:02d}",
                    [
                        {"role": "system", "content": "Return concise, complete, bug-free Python 3 code."},
                        {"role": "user", "content": SWARM_BATCH_TEMPLATES[i % len(SWARM_BATCH_TEMPLATES)]},
                    ],
                )
                for i in range(batch_size)
            ]
            remaining_budget = max(0.0, budget_usd - total_cost_usd)
            batch_res = await executor.run_fanout_batch(
                items,
                batch_lane,
                max_concurrency=concurrency,
                budget_usd=remaining_budget,
            )
            total_cost_usd += batch_res.estimated_cost_usd
            peak_effective_tps = max(peak_effective_tps, batch_res.effective_tps)
            peak_raw_tps = max(peak_raw_tps, batch_res.raw_aggregate_tps)
            results["swarm_batch"] = batch_res.to_summary_dict()

        # Scenario (c): Speculative Multi-Family Racing with early cancellation
        if "race" in scenarios and total_cost_usd < budget_usd:
            racer = SpeculativeMultiFamilyRacer(lanes, quorum=1, cancel_on_quorum=True)
            race_runs: list[dict[str, Any]] = []
            tot_wall = 0.0
            tot_saved = 0.0
            tot_cancelled = 0
            tot_win_tok = 0
            tot_raw_tok = 0
            for rtask in RACE_TASKS:
                if total_cost_usd >= budget_usd:
                    break
                rres = await racer.race_prompt(
                    rtask["prompt"],
                    verifier=_make_race_verifier(rtask),
                )
                total_cost_usd += rres.estimated_cost_usd
                tot_wall += rres.wall_sec
                tot_saved += rres.wall_saved_s
                tot_cancelled += len(rres.cancelled_lanes)
                tot_win_tok += rres.winner.completion_tokens if rres.winner else 0
                tot_raw_tok += rres.usage.get("completion_tokens", 0)
                race_runs.append({"task_id": rtask["id"], **rres.to_summary_dict()})

            agg_eff_tps = (tot_win_tok / tot_wall) if tot_wall > 0 else 0.0
            agg_raw_tps = (tot_raw_tok / tot_wall) if tot_wall > 0 else 0.0
            peak_effective_tps = max(peak_effective_tps, agg_eff_tps)
            peak_raw_tps = max(peak_raw_tps, agg_raw_tps)
            results["speculative_race"] = {
                "lanes_count": len(lanes),
                "tasks_run": len(race_runs),
                "total_wall_sec": round(tot_wall, 4),
                "total_wall_saved_s": round(tot_saved, 4),
                "total_cancelled_lanes": tot_cancelled,
                "effective_tps": round(agg_eff_tps, 2),
                "raw_aggregate_tps": round(agg_raw_tps, 2),
                "runs": race_runs,
            }

        report: dict[str, Any] = {
            "benchmark": "cloud_2000tps_async_turbo",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dry_run": bool(args.dry_run),
            "endpoint_url": "dry-run://local" if args.dry_run else args.url,
            "models": models,
            "concurrency": concurrency,
            "batch_size": batch_size,
            "budget_usd": budget_usd,
            "platform": {
                "system": platform.system(),
                "machine": platform.machine(),
                "python": platform.python_version(),
            },
            "summary": {
                "peak_effective_tps": round(peak_effective_tps, 2),
                "peak_raw_aggregate_tps": round(peak_raw_tps, 2),
                "target_2000tps_met": peak_raw_tps >= 2000.0 or peak_effective_tps >= 2000.0,
                "total_estimated_cost_usd": round(total_cost_usd, 6),
                "scenarios_completed": list(results.keys()),
            },
            "scenarios": results,
        }
        return report
    finally:
        if session is not None:
            await session.close()


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    data = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Benchmark ApexSwarm cloud ultra-wide async fan-out & speculative multi-family racing."
    )
    p.add_argument("--url", default=os.environ.get("APEX_CLOUD_URL", ""), help="OpenAI-compatible remote base URL")
    p.add_argument(
        "--api-key",
        default=os.environ.get("APEX_CLOUD_API_KEY", os.environ.get("OPENAI_API_KEY", "")),
        help="Optional Bearer API key",
    )
    p.add_argument(
        "--models",
        default="cloud-fast,cloud-primary,cloud-specialist",
        help="Comma-separated model IDs (first used for scaffold/batch; all used for speculative race)",
    )
    p.add_argument("--concurrency", type=int, default=16, help="Max concurrent async requests for swarm batch (16-32)")
    p.add_argument("--batch-size", type=int, default=24, help="Total tasks in async multi-task swarm batch")
    p.add_argument("--max-tokens", type=int, default=1200, help="Max completion tokens per call")
    p.add_argument("--timeout-s", type=float, default=90.0, help="Per-request timeout in seconds")
    p.add_argument("--budget-usd", type=float, default=2.0, help="Soft estimated spend limit in USD")
    p.add_argument("--cost-prompt-per-1m", type=float, default=0.5, help="Estimated USD per 1M prompt tokens")
    p.add_argument("--cost-completion-per-1m", type=float, default=1.5, help="Estimated USD per 1M completion tokens")
    p.add_argument("--scenarios", default="all", help="Comma-separated: all | scaffold,batch,race")
    p.add_argument("--output", default=str(DEFAULT_OUTPUT), help="Output JSON path")
    p.add_argument("--dry-run", action="store_true", help="Run synthetic offline dry-run without hitting any live endpoint")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    t0 = time.perf_counter()
    report = asyncio.run(run_benchmark_suite(args))
    report["total_harness_wall_sec"] = round(time.perf_counter() - t0, 4)
    out_path = Path(args.output)
    _write_json_atomic(out_path, report)
    summary = report["summary"]
    print(
        f"[bench_cloud_2000tps] wrote {out_path} | peak_effective_tps={summary['peak_effective_tps']} "
        f"peak_raw_tps={summary['peak_raw_aggregate_tps']} cost=${summary['total_estimated_cost_usd']:.5f} "
        f"scenarios={','.join(summary['scenarios_completed'])}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
