#!/usr/bin/env python3
"""Competitive A/B Tournament Runner for ApexSwarm Web/Game/3D Synthesis Paths.

Evaluates ``web_svg_pipeline.run_web_app_pipeline`` (``baseline``) against
``web_parallel_paths`` (``path1``, ``path2``, ``path3`` + ``VisualRefGenerator``) across
benchmark cases (``pagoda``, ``tetris``, ``arcade``, ``cloth``), verifies every generated
HTML artifact with ``interactive_playtest``, saves ``index.html`` + ``frame_t1.jpg`` +
``summary.json``, and prints a clean tournament comparison table.

Example:
    python3 ApexSwarm/scripts/bench_web_paths_ab.py \
        --cases pagoda,tetris,arcade \
        --paths baseline,path1,path2,path3 \
        --out output/apex_swarm/web_paths_ab
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
_APEX_ROOT = _SCRIPTS_DIR.parent
if str(_APEX_ROOT) not in sys.path:
    sys.path.insert(0, str(_APEX_ROOT))
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from inkling_lab import visual_judge, web_parallel_paths, web_svg_pipeline  # noqa: E402
from inkling_lab.apex_server import ApexSwarmProxy  # noqa: E402
from inkling_lab.routing import resolve_compute_profile, validate_web_artifact  # noqa: E402
from inkling_lab.visual_ref_gen import VisualRefGenerator  # noqa: E402
from inkling_lab.web_playtester import (  # noqa: E402
    interactive_playtest,
    playtest_to_compact_dict,
    run_harness_step,
)

BENCHMARK_CASES: dict[str, dict[str, str]] = {
    "pagoda": {
        "title": "3D Kyoto Five-Story Pagoda Diorama (Three.js)",
        "domain": "3d_scene",
        "prompt": (
            "Build a rich, interactive Three.js 3D diorama of a traditional five-story Japanese pagoda "
            "set on a stone island surrounded by reflective water, glowing warm paper lanterns, a red torii gate, "
            "and gently falling cherry blossom petals. Include smooth mouse-drag orbit + zoom camera controls, "
            "a time-of-day toggle (Sunset / Golden Hour / Moonlight) in a compact corner HUD without overlapping "
            "the central pagoda silhouette, and ACES Filmic studio lighting."
        ),
    },
    "tetris": {
        "title": "Neon Cyber Tetris (2D Canvas Arcade)",
        "domain": "game_2d",
        "prompt": (
            "Create a complete, polished single-file HTML5 Canvas Neon Cyber Tetris game. "
            "Include a crisp Start Game overlay that hides cleanly when clicked, all 7 standard tetrominoes "
            "with ghost-piece projection, next-piece preview, hold piece, wall-kick rotation, Arrow/WASD/Space "
            "hard-drop controls, particle bursts on line clears, non-overlapping tabular score/level/lines HUD "
            "outside the 10x20 playfield, and procedural WebAudio SFX."
        ),
    },
    "arcade": {
        "title": "Starlight Vector Arcade Shooter (2D Canvas)",
        "domain": "game_2d",
        "prompt": (
            "Build a high-craft single-file HTML5 Canvas arcade wave shooter ('Starlight Vanguard'). "
            "Include a Start Game button that transitions immediately into active 60fps gameplay, smooth keyboard "
            "(Arrow/WASD + Space) and mouse/pointer ship movement, multi-formation enemy waves, shield/rapid-fire "
            "power-ups, glowing particle explosions, starfield parallax, procedural WebAudio synth effects, and "
            "a clean top header HUD for Score, Wave, and Lives."
        ),
    },
    "cloth": {
        "title": "Interactive Verlet Silk Cloth Studio",
        "domain": "interactive_app",
        "prompt": (
            "Create an interactive HTML5 Canvas Verlet physics cloth simulation booting directly into live motion. "
            "Support mouse/pointer drag & tear interaction across the cloth mesh, wind-gust waves, and a docked "
            "non-overlapping sidebar with live sliders for Gravity, Wind Strength, Stiffness, and Reset."
        ),
    },
}

VALID_PATHS: tuple[str, ...] = ("baseline", "path1", "path2", "path3")

DEFAULT_WEB_CONTRACT = (
    "You are a principal front-end, WebGL/Three.js, and interactive game engineer. "
    "Return ONE complete, self-contained HTML5 document with inline <style> and <script>."
)


def _extract_html_document(raw_text: str) -> str:
    """Extract clean HTML document from raw or markdown-fenced model output."""
    cleaned = visual_judge._strip_code_fences(raw_text or "")
    m_fenced = re.search(r"```(?:html)?\s*\n(<!doctype\s+html[\s\S]*?</html>)\s*```", raw_text or "", flags=re.I)
    if m_fenced:
        return m_fenced.group(1).strip()
    m_doc = re.search(r"(<!doctype\s+html\b[\s\S]*?</html\s*>)", cleaned, flags=re.I)
    if m_doc:
        return m_doc.group(1).strip()
    m_html = re.search(r"(<html\b[\s\S]*?</html\s*>)", cleaned, flags=re.I)
    if m_html:
        return m_html.group(1).strip()
    return cleaned.strip()


def _make_dry_run_backend_chat() -> Any:
    """Deterministic local mock backend for fast offline CLI verification (``--dry-run``)."""

    async def _mock_chat(payload: dict[str, Any], *, use_fast: bool = False) -> dict[str, Any]:
        _ = use_fast
        msgs = payload.get("messages") or []
        sys_txt = str((msgs[0] or {}).get("content") or "") if msgs else ""
        if "judging two rendered" in sys_txt:
            return {
                "choices": [{"message": {"content": "A"}}],
                "usage": {"prompt_tokens": 80, "completion_tokens": 2, "total_tokens": 82},
            }
        html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <style>
    html, body { margin: 0; background: #0b1020; overflow: hidden; }
    canvas { display: block; width: 100vw; height: 100vh; }
    .hidden { display: none !important; }
    #startModal {
      position: fixed; inset: 0; display: flex; align-items: center;
      justify-content: center; background: rgba(11, 16, 32, 0.85);
    }
    #startBtn { padding: 12px 28px; background: #38bdf8; border: none; font-weight: 700; }
  </style>
</head>
<body>
  <div id="startModal"><button id="startBtn">Start</button></div>
  <canvas id="c" width="1024" height="640"></canvas>
  <script>
    const c = document.getElementById('c');
    const ctx = c.getContext('2d');
    let started = false;
    let f = 0;
    ctx.fillStyle = '#0b1020';
    ctx.fillRect(0, 0, 1024, 640);
    document.getElementById('startBtn').addEventListener('click', () => {
      document.getElementById('startModal').classList.add('hidden');
      started = true;
    });
    function tick() {
      f += 1;
      ctx.fillStyle = '#0b1020';
      ctx.fillRect(0, 0, 1024, 640);
      ctx.fillStyle = started ? '#22d3ee' : '#6366f1';
      ctx.fillRect(80 + (f * 16) % 720, 160, 180, 140);
      ctx.fillStyle = '#f43f5e';
      ctx.fillRect(220, 360, 260, 90);
      requestAnimationFrame(tick);
    }
    requestAnimationFrame(tick);
  </script>
</body>
</html>"""
        return {
            "choices": [{"message": {"content": html}}],
            "usage": {"prompt_tokens": 240, "completion_tokens": 320, "total_tokens": 560},
        }

    return _mock_chat


async def _run_single_cell(
    *,
    case_id: str,
    case_spec: dict[str, str],
    path_name: str,
    proxy: Any,
    ref_gen: VisualRefGenerator | None,
    level: str,
    playtest_timeout: float,
    out_dir: Path,
    verbose: bool,
) -> dict[str, Any]:
    """Generate one ``(case_id, path_name)`` candidate, playtest it, and persist artifacts."""
    prompt = case_spec["prompt"]
    cell_dir = out_dir / case_id / path_name
    cell_dir.mkdir(parents=True, exist_ok=True)

    async def _on_progress(msg: str) -> None:
        if verbose and msg.strip():
            print(f"    {msg.rstrip()}", flush=True)

    t0 = time.perf_counter()
    html_code = ""
    usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    extra_meta: dict[str, Any] = {}
    gen_error = ""

    try:
        if path_name == "baseline":
            body = {
                "model": proxy.backend_model,
                "messages": [{"role": "user", "content": prompt}],
                "apex_compute": level,
            }
            cprof = resolve_compute_profile(body, eco_mode=False)
            msg_out, finish_reason, base_usage = await web_svg_pipeline.run_web_app_pipeline(
                proxy,
                body,
                body["messages"],
                prompt,
                DEFAULT_WEB_CONTRACT,
                cprof,
                _on_progress,
            )
            html_code = _extract_html_document(str(msg_out.get("content") or ""))
            bu = base_usage or {}
            usage = {
                "prompt_tokens": int(bu.get("prompt_tokens", 0)),
                "completion_tokens": int(bu.get("completion_tokens", 0)),
                "total_tokens": int(bu.get("total_tokens", 0)),
                "swarm_total_tokens": int(bu.get("swarm_total_tokens") or bu.get("total_tokens") or 0),
            }
            extra_meta["finish_reason"] = finish_reason

        elif path_name == "path1":
            res = await web_parallel_paths.run_path1_visual_grounded(
                proxy._backend_chat,
                proxy.backend_model,
                prompt,
                contract=DEFAULT_WEB_CONTRACT,
                ref_generator=ref_gen,
                level=level,
                on_progress=_on_progress,
            )
            html_code = _extract_html_document(str(res.get("html") or ""))
            u = res.get("usage") or {}
            usage = {
                "prompt_tokens": int(u.get("prompt_tokens", 0)),
                "completion_tokens": int(u.get("completion_tokens", 0)),
                "total_tokens": int(u.get("total_tokens", 0)),
                "swarm_total_tokens": int(u.get("swarm_total_tokens") or u.get("total_tokens") or 0),
            }
            extra_meta["domain"] = res.get("domain")
            extra_meta["stats"] = res.get("stats") or {}

        elif path_name == "path2":
            res = await web_parallel_paths.run_path2_contract_subagents(
                proxy._backend_chat,
                proxy.backend_model,
                prompt,
                contract=DEFAULT_WEB_CONTRACT,
                ref_generator=ref_gen,
                level=level,
                on_progress=_on_progress,
            )
            html_code = _extract_html_document(str(res.get("html") or ""))
            u = res.get("usage") or {}
            usage = {
                "prompt_tokens": int(u.get("prompt_tokens", 0)),
                "completion_tokens": int(u.get("completion_tokens", 0)),
                "total_tokens": int(u.get("total_tokens", 0)),
                "swarm_total_tokens": int(u.get("swarm_total_tokens") or u.get("total_tokens") or 0),
            }
            extra_meta["domain"] = res.get("domain")
            extra_meta["stats"] = res.get("stats") or {}

        elif path_name == "path3":

            async def _playtest_and_fix_hook(
                cand_html: str,
                user_prompt: str,
                b_chat: Any,
                b_model: str,
            ) -> dict[str, Any]:
                step = await run_harness_step(
                    b_chat,
                    b_model,
                    cand_html,
                    prompt=user_prompt,
                    mode="auto_fix",
                )
                pt_dict = step.get("playtest") or {}
                return {
                    "html": step.get("code") or cand_html,
                    "usage": step.get("usage") or {},
                    "console_errors": list(pt_dict.get("console_errors") or []),
                    "page_errors": list(pt_dict.get("page_errors") or []),
                }

            res = await web_parallel_paths.run_path3_hybrid_sweetspot(
                proxy._backend_chat,
                proxy.backend_model,
                prompt,
                contract=DEFAULT_WEB_CONTRACT,
                ref_generator=ref_gen,
                level=level,
                on_progress=_on_progress,
                playtest_and_fix_fn=_playtest_and_fix_hook,
            )
            html_code = _extract_html_document(str(res.get("html") or ""))
            u = res.get("usage") or {}
            usage = {
                "prompt_tokens": int(u.get("prompt_tokens", 0)),
                "completion_tokens": int(u.get("completion_tokens", 0)),
                "total_tokens": int(u.get("total_tokens", 0)),
                "swarm_total_tokens": int(u.get("swarm_total_tokens") or u.get("total_tokens") or 0),
            }
            extra_meta["domain"] = res.get("domain")
            extra_meta["stats"] = res.get("stats") or {}
        else:
            raise ValueError(f"Unsupported synthesis path: {path_name}")
    except Exception as exc:
        gen_error = f"{type(exc).__name__}: {exc}"

    gen_wall_sec = round(time.perf_counter() - t0, 3)

    html_path = cell_dir / "index.html"
    html_path.write_text(html_code or f"<!-- generation failed: {gen_error} -->\n", encoding="utf-8")

    static_ok, static_errs, _ = validate_web_artifact(html_code, "index.html")
    pt_report = await interactive_playtest(html_code, kind="web_app", timeout_sec=playtest_timeout)

    frame_t1_path = cell_dir / "frame_t1.jpg"
    frame_b64 = pt_report.frame_t1_b64 or pt_report.frame_t0_b64
    if frame_b64:
        frame_t1_path.write_bytes(base64.b64decode(frame_b64))
    if pt_report.frame_t0_b64:
        (cell_dir / "frame_t0.jpg").write_bytes(base64.b64decode(pt_report.frame_t0_b64))

    total_errors = len(pt_report.console_errors) + len(pt_report.page_errors)
    fully_valid = bool(static_ok and pt_report.ok and not gen_error)

    return {
        "case": case_id,
        "title": case_spec["title"],
        "path": path_name,
        "valid": fully_valid,
        "static_valid": bool(static_ok),
        "static_errors": static_errs,
        "playtest_ok": bool(pt_report.ok),
        "console_error_count": total_errors,
        "frame_delta": float(pt_report.frame_delta),
        "color_std": float(pt_report.color_std),
        "hud_overlap_ratio": float(pt_report.hud_overlap_ratio),
        "wall_sec": gen_wall_sec,
        "tokens": int(usage.get("swarm_total_tokens") or usage.get("total_tokens") or 0),
        "usage": usage,
        "html_chars": len(html_code),
        "html_path": str(html_path),
        "frame_t1_path": str(frame_t1_path) if frame_b64 else "",
        "playtest": playtest_to_compact_dict(pt_report),
        "generation_error": gen_error,
        "meta": extra_meta,
    }


def format_comparison_table(results: list[dict[str, Any]], paths: list[str]) -> str:
    """Format per-case and aggregate per-path Markdown/ASCII tournament summary tables."""
    lines: list[str] = []
    lines.append("")
    lines.append("=== Per-Case Results ===")
    hdr_case = (
        f"{'Case':<10} | {'Path':<10} | {'Valid':<5} | {'Errors':>6} | "
        f"{'Frame Δ':>8} | {'HUD Occ':>7} | {'Wall (s)':>8} | {'Tokens':>9}"
    )
    lines.append(hdr_case)
    lines.append("-" * len(hdr_case))
    for r in results:
        lines.append(
            f"{r['case']:<10} | {r['path']:<10} | "
            f"{('PASS' if r['valid'] else 'FAIL'):<5} | "
            f"{r['console_error_count']:>6d} | "
            f"{r['frame_delta']:>8.2f} | "
            f"{r['hud_overlap_ratio']:>7.3f} | "
            f"{r['wall_sec']:>8.2f} | "
            f"{r['tokens']:>9d}"
        )

    lines.append("")
    lines.append("=== Aggregate Path Tournament Summary ===")
    hdr_agg = (
        f"{'Path':<10} | {'Valid%':>7} | {'Console Errors':>14} | "
        f"{'Frame Delta':>11} | {'Wall Seconds':>12} | {'Tokens':>10}"
    )
    lines.append(hdr_agg)
    lines.append("-" * len(hdr_agg))

    for p in paths:
        rows = [r for r in results if r["path"] == p]
        if not rows:
            continue
        n = len(rows)
        valid_pct = 100.0 * sum(1 for r in rows if r["valid"]) / n
        total_errs = sum(int(r["console_error_count"]) for r in rows)
        avg_delta = sum(float(r["frame_delta"]) for r in rows) / n
        avg_wall = sum(float(r["wall_sec"]) for r in rows) / n
        avg_toks = int(round(sum(int(r["tokens"]) for r in rows) / n))
        lines.append(
            f"{p:<10} | {valid_pct:>6.1f}% | {total_errs:>14d} | "
            f"{avg_delta:>11.2f} | {avg_wall:>11.2f}s | {avg_toks:>10d}"
        )
    lines.append("")
    return "\n".join(lines)


def _aggregate_by_path(results: list[dict[str, Any]], paths: list[str]) -> dict[str, dict[str, Any]]:
    agg: dict[str, dict[str, Any]] = {}
    for p in paths:
        rows = [r for r in results if r["path"] == p]
        if not rows:
            continue
        n = len(rows)
        agg[p] = {
            "cases": n,
            "valid_pct": round(100.0 * sum(1 for r in rows if r["valid"]) / n, 2),
            "console_errors_total": sum(int(r["console_error_count"]) for r in rows),
            "mean_frame_delta": round(sum(float(r["frame_delta"]) for r in rows) / n, 3),
            "mean_hud_overlap_ratio": round(sum(float(r["hud_overlap_ratio"]) for r in rows) / n, 3),
            "mean_wall_sec": round(sum(float(r["wall_sec"]) for r in rows) / n, 3),
            "mean_tokens": int(round(sum(int(r["tokens"]) for r in rows) / n)),
            "total_tokens": sum(int(r["tokens"]) for r in rows),
        }
    return agg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run ApexSwarm competitive A/B web synthesis benchmark with interactive Playwright verification."
    )
    parser.add_argument(
        "--cases",
        default="pagoda,tetris,arcade",
        help="Comma-separated case IDs (pagoda,tetris,arcade,cloth or 'all').",
    )
    parser.add_argument(
        "--paths",
        default="baseline,path1,path2,path3",
        help="Comma-separated synthesis paths (baseline,path1,path2,path3).",
    )
    parser.add_argument(
        "--out",
        default="output/apex_swarm/web_paths_ab",
        help="Output directory for HTML artifacts, frame_t1.jpg screenshots, and summary.json.",
    )
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("APEX_BACKEND_URL", "http://127.0.0.1:18888"),
        help="Primary LLM backend base URL.",
    )
    parser.add_argument(
        "--backend-model",
        default=os.environ.get("APEX_BACKEND_MODEL", "thinkingmachines/Inkling-2-Mini"),
        help="Primary LLM model identifier.",
    )
    parser.add_argument(
        "--fast-backend-url",
        default=os.environ.get("APEX_FAST_BACKEND_URL", "http://127.0.0.1:18938"),
        help="Optional fast sub-backend URL.",
    )
    parser.add_argument(
        "--fast-backend-model",
        default=os.environ.get("APEX_FAST_BACKEND_MODEL", "qwen35-4b"),
        help="Optional fast sub-backend model name.",
    )
    parser.add_argument(
        "--backend-engine",
        default="hybrid",
        help="Backend engine mode passed to ApexSwarmProxy (auto, splash, hybrid, llamacpp).",
    )
    parser.add_argument(
        "--level",
        default="deep",
        choices=("balanced", "deep", "ultra"),
        help="Compute level for parallel synthesis lanes.",
    )
    parser.add_argument(
        "--playtest-timeout",
        type=float,
        default=12.0,
        help="Timeout in seconds per interactive Playwright playtest.",
    )
    parser.add_argument(
        "--no-flux",
        action="store_true",
        help="Disable VisualRefGenerator (MFLUX) visual reference/sprite generation.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run pipeline + real Playwright playtester against a deterministic offline mock LLM.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress live lane progress lines.",
    )
    return parser.parse_args(argv)


async def async_main(args: argparse.Namespace) -> dict[str, Any]:
    raw_cases = [c.strip().lower() for c in str(args.cases).split(",") if c.strip()]
    if "all" in raw_cases:
        selected_cases = list(BENCHMARK_CASES.keys())
    else:
        unknown_cases = [c for c in raw_cases if c not in BENCHMARK_CASES]
        if unknown_cases:
            raise ValueError(f"Unknown --cases {unknown_cases}; valid: {sorted(BENCHMARK_CASES)}")
        selected_cases = raw_cases

    selected_paths = [p.strip().lower() for p in str(args.paths).split(",") if p.strip()]
    unknown_paths = [p for p in selected_paths if p not in VALID_PATHS]
    if unknown_paths:
        raise ValueError(f"Unknown --paths {unknown_paths}; valid: {list(VALID_PATHS)}")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    proxy = ApexSwarmProxy(
        backend_url=args.backend_url,
        backend_model=args.backend_model,
        backend_engine=args.backend_engine,
        fast_backend_url=args.fast_backend_url,
        fast_backend_model=args.fast_backend_model,
    )
    if args.dry_run:
        proxy._backend_chat = _make_dry_run_backend_chat()  # type: ignore[method-assign]

    ref_gen: VisualRefGenerator | None = None
    if not args.no_flux and not args.dry_run:
        ref_gen = VisualRefGenerator()

    results: list[dict[str, Any]] = []
    t_suite0 = time.perf_counter()

    try:
        for case_id in selected_cases:
            case_spec = BENCHMARK_CASES[case_id]
            for path_name in selected_paths:
                print(
                    f"[bench_web_paths_ab] Running case={case_id} ({case_spec['domain']}) · path={path_name}...",
                    flush=True,
                )
                row = await _run_single_cell(
                    case_id=case_id,
                    case_spec=case_spec,
                    path_name=path_name,
                    proxy=proxy,
                    ref_gen=ref_gen,
                    level=args.level,
                    playtest_timeout=args.playtest_timeout,
                    out_dir=out_dir,
                    verbose=not args.quiet,
                )
                results.append(row)
                status = "VALID" if row["valid"] else "FAIL"
                print(
                    f"  -> {status} | wall={row['wall_sec']:.2f}s | errors={row['console_error_count']} "
                    f"| frame_delta={row['frame_delta']:.2f} | tokens={row['tokens']}",
                    flush=True,
                )
    finally:
        await proxy.close()
        if ref_gen is not None:
            await ref_gen.aclose()

    table_str = format_comparison_table(results, selected_paths)
    print(table_str, flush=True)

    summary_payload: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend_url": args.backend_url,
        "backend_model": args.backend_model,
        "level": args.level,
        "dry_run": bool(args.dry_run),
        "flux_enabled": ref_gen is not None,
        "cases": selected_cases,
        "paths": selected_paths,
        "suite_wall_sec": round(time.perf_counter() - t_suite0, 3),
        "aggregate": _aggregate_by_path(results, selected_paths),
        "results": results,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"[bench_web_paths_ab] Saved summary to {summary_path}", flush=True)
    return summary_payload


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    asyncio.run(async_main(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
