#!/usr/bin/env python3
"""Head-to-Head Benchmark Runner: Path 1 (Visual-Grounded) vs Path 4 (Executable-Skeleton + Slot Tournament).

Runs `run_path1_visual_grounded` vs `run_path4_slot_tournament` head-to-head against `:18888`
(with `VisualRefGenerator`), verifies each artifact via `interactive_playtest`, optionally runs
a `v1 -> v2` `run_harness_step(mode="polish")` pass on each case's winner (`--polish-v2`),
saves `index.html`, `frame_t0.jpg`, `frame_t1.jpg`, and `ref.jpg`, and writes `summary.json`.

Example:
    python3 ApexSwarm/scripts/bench_path1_vs_path4.py \
        --cases cyber_ronin,pagoda \
        --out-dir output/apex_swarm/path1_vs_path4_live \
        --polish-v2
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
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

import inkling_lab  # noqa: E402

_APEX_INKLING_DIR = str(_APEX_ROOT / "inkling_lab")
if hasattr(inkling_lab, "__path__") and _APEX_INKLING_DIR not in inkling_lab.__path__:
    inkling_lab.__path__.insert(0, _APEX_INKLING_DIR)

from inkling_lab import visual_judge, web_parallel_paths, web_slot_swarm  # noqa: E402
from inkling_lab.apex_server import ApexSwarmProxy  # noqa: E402
from inkling_lab.routing import validate_web_artifact  # noqa: E402
from inkling_lab.visual_ref_gen import VisualRefGenerator  # noqa: E402
from inkling_lab.web_parallel_paths import _extract_asset_data_url  # noqa: E402
from inkling_lab.web_playtester import (  # noqa: E402
    interactive_playtest,
    playtest_to_compact_dict,
    run_harness_step,
)

BENCHMARK_CASES: dict[str, dict[str, str]] = {
    "cyber_ronin": {
        "title": "Neon Cyber Ronin: Rooftop Katana Wave Arena (2D Canvas)",
        "domain": "game_2d",
        "prompt": (
            "Build a high-craft single-file HTML5 2D Canvas action arcade game ('Neon Cyber Ronin') "
            "set across rain-slicked Tokyo cyberpunk rooftops at night, booting directly into live 60fps "
            "action on frame 1 (no blocking start modal). Support responsive WASD/Arrow movement, Space/click "
            "katana slash & dash-strike with glowing cyan/magenta afterimage ribbons, incoming cyber-drone and "
            "samurai enemy waves, projectile deflection/sparks, screen shake, procedural WebAudio synth SFX, "
            "and a sleek non-overlapping top glass HUD bar for Score, Wave, HP, and Combo."
        ),
    },
    "pagoda": {
        "title": "3D Kyoto Five-Story Pagoda Diorama (Three.js)",
        "domain": "3d_scene",
        "prompt": (
            "Build a rich, interactive Three.js 3D diorama of a traditional five-story Japanese pagoda "
            "set on a sculpted stone island surrounded by reflective water, glowing warm paper lanterns, "
            "a vermilion torii gate, stepping stones, and gently falling cherry blossom petals. Include "
            "smooth pointer-drag orbit + wheel zoom camera controls, interactive lighting mood / auto-orbit "
            "controls in a sleek non-overlapping top HUD bar, and ACES Filmic studio lighting."
        ),
    },
    "tetris": {
        "title": "Neon Cyber Tetris (2D Canvas Arcade)",
        "domain": "game_2d",
        "prompt": (
            "Create a complete, polished single-file HTML5 Canvas Neon Cyber Tetris game booting into active "
            "gameplay with all 7 standard tetrominoes, ghost-piece projection, next-piece preview, wall-kick "
            "rotation, Arrow/WASD/Space hard-drop controls, particle bursts on line clears, procedural WebAudio "
            "SFX, and a non-overlapping tabular HUD for Score, Level, and Lines."
        ),
    },
    "arcade": {
        "title": "Starlight Vector Arcade Shooter (2D Canvas)",
        "domain": "game_2d",
        "prompt": (
            "Build a high-craft single-file HTML5 Canvas arcade wave shooter ('Starlight Vanguard') booting "
            "into live 60fps gameplay with smooth keyboard (Arrow/WASD + Space) and pointer ship movement, "
            "multi-formation enemy waves, shield/overdrive power-ups, glowing particle explosions, starfield "
            "parallax, procedural WebAudio synth effects, and a non-overlapping top HUD for Score, Wave, and HP."
        ),
    },
    "cloth": {
        "title": "Interactive Verlet Silk Cloth Studio",
        "domain": "interactive_app",
        "prompt": (
            "Create an interactive HTML5 Canvas Verlet physics cloth simulation booting directly into live motion. "
            "Support mouse/pointer drag & ripple interaction across the cloth mesh, wind-gust waves, and sleek "
            "non-overlapping top controls for Wind, Overdrive, and Slow-Mo."
        ),
    },
}

VALID_PATHS: tuple[str, ...] = ("path1", "path4")

DEFAULT_WEB_CONTRACT = (
    "You are a principal front-end, WebGL/Three.js, and interactive game engineer. "
    "Ensure smooth 60fps animation, crisp visual hierarchy, zero console errors, and unobstructed gameplay."
)


def _extract_html_document(raw_text: str) -> str:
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


def _save_reference_jpg(ref_assets: list[Any], target_path: Path) -> tuple[str, str]:
    """Persist the first reference asset to `ref.jpg` and return `(saved_path_str, ref_data_url)`."""
    if not ref_assets:
        return "", ""
    asset0 = ref_assets[0]
    data_url = _extract_asset_data_url(asset0)
    raw_bytes = getattr(asset0, "png_bytes", None)
    if not isinstance(raw_bytes, (bytes, bytearray)) and data_url.startswith("data:image/") and ";base64," in data_url:
        try:
            raw_bytes = base64.b64decode(data_url.split(";base64,", 1)[1].strip())
        except Exception:
            raw_bytes = b""
    if not raw_bytes:
        return "", data_url

    try:
        from PIL import Image

        with Image.open(io.BytesIO(bytes(raw_bytes))) as im:
            im.convert("RGB").save(target_path, format="JPEG", quality=88)
        return str(target_path), data_url
    except Exception:
        target_path.write_bytes(bytes(raw_bytes))
        return str(target_path), data_url


def _score_cell_for_winner(row: dict[str, Any]) -> tuple[Any, ...]:
    """Rank a `(case, path)` output deterministically for case-winner selection."""
    is_valid = bool(row.get("valid"))
    zero_errs = int(row.get("console_error_count", 99)) == 0
    low_hud = float(row.get("hud_overlap_ratio", 1.0)) <= 0.08
    animated = float(row.get("frame_delta", 0.0)) >= 0.25
    visual_richness = round(float(row.get("color_std", 0.0)) + min(15.0, float(row.get("frame_delta", 0.0))), 3)
    inv_elapsed = -float(row.get("elapsed_s", 9999.0))
    return (is_valid, zero_errs, low_hud, animated, visual_richness, inv_elapsed)


async def _run_single_cell(
    *,
    case_id: str,
    case_spec: dict[str, str],
    path_name: str,
    proxy: Any,
    enable_flux: bool,
    level: str,
    playtest_timeout: float,
    out_dir: Path,
    verbose: bool,
) -> dict[str, Any]:
    prompt = case_spec["prompt"]
    cell_dir = out_dir / case_id / path_name
    cell_dir.mkdir(parents=True, exist_ok=True)

    async def _on_progress(msg: str) -> None:
        if verbose and msg.strip():
            print(f"    {msg.rstrip()}", flush=True)

    ref_gen = VisualRefGenerator() if enable_flux else None
    t0 = time.perf_counter()
    html_code = ""
    usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0, "swarm_total_tokens": 0}
    ref_assets: list[Any] = []
    extra_meta: dict[str, Any] = {}
    gen_error = ""

    try:
        if path_name == "path1":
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
            ref_assets = list(res.get("reference_assets") or [])
            extra_meta["domain"] = res.get("domain")
            extra_meta["stats"] = res.get("stats") or {}
        elif path_name == "path4":
            res = await web_slot_swarm.run_path4_slot_tournament(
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
            ref_assets = list(res.get("reference_assets") or [])
            extra_meta["domain"] = res.get("domain")
            extra_meta["stats"] = res.get("stats") or {}
            extra_meta["slot_stats"] = res.get("slot_stats") or {}
            extra_meta["timings"] = res.get("timings") or {}
        else:
            raise ValueError(f"Unsupported path: {path_name}")

        usage = {
            "prompt_tokens": int(u.get("prompt_tokens", 0)),
            "completion_tokens": int(u.get("completion_tokens", 0)),
            "total_tokens": int(u.get("total_tokens", 0)),
            "swarm_total_tokens": int(u.get("swarm_total_tokens") or u.get("total_tokens") or 0),
        }
    except Exception as exc:
        gen_error = f"{type(exc).__name__}: {exc}"
    finally:
        if ref_gen is not None:
            try:
                await ref_gen.aclose()
            except Exception:
                pass

    elapsed_s = round(time.perf_counter() - t0, 3)

    html_path = cell_dir / "index.html"
    html_path.write_text(html_code or f"<!-- generation failed: {gen_error} -->\n", encoding="utf-8")
    ref_jpg_path, ref_data_url = _save_reference_jpg(ref_assets, cell_dir / "ref.jpg")

    static_ok, static_errs, _ = validate_web_artifact(html_code, "index.html")
    pt_report = await interactive_playtest(html_code, kind="web_app", timeout_sec=playtest_timeout)

    frame_t0_path = cell_dir / "frame_t0.jpg"
    frame_t1_path = cell_dir / "frame_t1.jpg"
    if pt_report.frame_t0_b64:
        frame_t0_path.write_bytes(base64.b64decode(pt_report.frame_t0_b64))
    t1_b64 = pt_report.frame_t1_b64 or pt_report.frame_t0_b64
    if t1_b64:
        frame_t1_path.write_bytes(base64.b64decode(t1_b64))

    all_errors = list(pt_report.console_errors) + list(pt_report.page_errors)
    fully_valid = bool(static_ok and pt_report.ok and not gen_error)
    total_tok = int(usage.get("swarm_total_tokens") or usage.get("total_tokens") or 0)
    html_lines = len(html_code.splitlines()) if html_code else 0

    return {
        "case": case_id,
        "title": case_spec["title"],
        "domain": case_spec["domain"],
        "path": path_name,
        "valid": fully_valid,
        "static_valid": bool(static_ok),
        "static_errors": static_errs,
        "playtest_ok": bool(pt_report.ok),
        "console_errors": all_errors,
        "console_error_count": len(all_errors),
        "frame_delta": float(pt_report.frame_delta),
        "color_std": float(pt_report.color_std),
        "hud_overlap_ratio": float(pt_report.hud_overlap_ratio),
        "html_lines": html_lines,
        "html_chars": len(html_code),
        "elapsed_s": elapsed_s,
        "total_tokens": total_tok,
        "usage": usage,
        "paths": {
            "html": str(html_path),
            "frame_t0": str(frame_t0_path) if pt_report.frame_t0_b64 else "",
            "frame_t1": str(frame_t1_path) if t1_b64 else "",
            "ref_jpg": ref_jpg_path,
        },
        "playtest": playtest_to_compact_dict(pt_report),
        "generation_error": gen_error,
        "meta": extra_meta,
        "_ref_data_url": ref_data_url,
        "_html_code": html_code,
    }


async def _run_polish_v2_on_winner(
    *,
    winner_row: dict[str, Any],
    case_spec: dict[str, str],
    proxy: Any,
    playtest_timeout: float,
    out_dir: Path,
) -> dict[str, Any]:
    """Run one monotonic `v1 -> v2` `run_harness_step(mode='polish')` pass on the winning artifact."""
    case_id = winner_row["case"]
    winner_path = winner_row["path"]
    v2_dir = out_dir / case_id / f"{winner_path}_v2"
    v2_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    v1_html = str(winner_row.get("_html_code") or "")
    ref_data_url = str(winner_row.get("_ref_data_url") or "")

    step_res = await run_harness_step(
        proxy._backend_chat,
        proxy.backend_model,
        code=v1_html,
        prompt=case_spec["prompt"],
        reference_b64=ref_data_url or None,
        mode="polish",
    )
    elapsed_s = round(time.perf_counter() - t0, 3)
    v2_html = str(step_res.get("code") or v1_html)
    (v2_dir / "index.html").write_text(v2_html, encoding="utf-8")

    pt_v2 = await interactive_playtest(v2_html, kind="web_app", timeout_sec=playtest_timeout)
    if pt_v2.frame_t0_b64:
        (v2_dir / "frame_t0.jpg").write_bytes(base64.b64decode(pt_v2.frame_t0_b64))
    t1_b64 = pt_v2.frame_t1_b64 or pt_v2.frame_t0_b64
    if t1_b64:
        (v2_dir / "frame_t1.jpg").write_bytes(base64.b64decode(t1_b64))

    u = step_res.get("usage") or {}
    return {
        "case": case_id,
        "base_winner_path": winner_path,
        "changed": bool(step_res.get("changed")),
        "action": str(step_res.get("action") or ""),
        "summary": str(step_res.get("summary") or ""),
        "valid": bool(pt_v2.ok),
        "console_errors": list(pt_v2.console_errors) + list(pt_v2.page_errors),
        "frame_delta": float(pt_v2.frame_delta),
        "color_std": float(pt_v2.color_std),
        "hud_overlap_ratio": float(pt_v2.hud_overlap_ratio),
        "html_lines": len(v2_html.splitlines()),
        "elapsed_s": elapsed_s,
        "total_tokens": int(u.get("swarm_total_tokens") or u.get("total_tokens") or 0),
        "html_path": str(v2_dir / "index.html"),
    }


def format_head_to_head_table(results: list[dict[str, Any]]) -> str:
    lines: list[str] = ["", "=== Path 1 vs Path 4 Head-to-Head Summary ==="]
    hdr = (
        f"{'Case':<12} | {'Path':<6} | {'Valid':<5} | {'Errs':>4} | "
        f"{'Frame Δ':>8} | {'ColorStd':>8} | {'HUD Occ':>7} | {'Lines':>5} | {'Time(s)':>7} | {'Tokens':>8}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    for r in results:
        lines.append(
            f"{r['case']:<12} | {r['path']:<6} | {('YES' if r['valid'] else 'NO'):<5} | "
            f"{int(r['console_error_count']):>4d} | {float(r['frame_delta']):>8.2f} | "
            f"{float(r['color_std']):>8.2f} | {float(r['hud_overlap_ratio']):>7.3f} | "
            f"{int(r['html_lines']):>5d} | {float(r['elapsed_s']):>7.2f} | {int(r['total_tokens']):>8d}"
        )
    lines.append("")
    return "\n".join(lines)


def _aggregate_by_path(results: list[dict[str, Any]], paths: list[str]) -> dict[str, dict[str, Any]]:
    agg: dict[str, dict[str, Any]] = {}
    for pname in paths:
        rows = [r for r in results if r["path"] == pname]
        n = len(rows)
        if n == 0:
            continue
        agg[pname] = {
            "cases": n,
            "valid_count": sum(1 for r in rows if r["valid"]),
            "valid_pct": round(100.0 * sum(1 for r in rows if r["valid"]) / n, 2),
            "console_errors_total": sum(int(r["console_error_count"]) for r in rows),
            "mean_frame_delta": round(sum(float(r["frame_delta"]) for r in rows) / n, 3),
            "mean_color_std": round(sum(float(r["color_std"]) for r in rows) / n, 3),
            "mean_hud_overlap_ratio": round(sum(float(r["hud_overlap_ratio"]) for r in rows) / n, 3),
            "mean_html_lines": int(round(sum(int(r["html_lines"]) for r in rows) / n)),
            "mean_elapsed_s": round(sum(float(r["elapsed_s"]) for r in rows) / n, 3),
            "mean_tokens": int(round(sum(int(r["total_tokens"]) for r in rows) / n)),
            "total_tokens": sum(int(r["total_tokens"]) for r in rows),
        }
    return agg


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Path 1 (Visual-Grounded) vs Path 4 (Slot Tournament) head-to-head benchmark."
    )
    parser.add_argument(
        "--cases",
        default="cyber_ronin,pagoda",
        help="Comma-separated case IDs (cyber_ronin,pagoda,tetris,arcade,cloth or 'all').",
    )
    parser.add_argument(
        "--paths",
        default="path1,path4",
        help="Comma-separated paths to compare (default: path1,path4).",
    )
    parser.add_argument(
        "--out-dir",
        "--out",
        dest="out_dir",
        default="output/apex_swarm/path1_vs_path4_live",
        help="Output directory for HTML, frame_t0/t1.jpg, ref.jpg, and summary.json.",
    )
    parser.add_argument(
        "--polish-v2",
        action="store_true",
        help="Run a v1 -> v2 run_harness_step(mode='polish') pass on the winning artifact per case.",
    )
    parser.add_argument(
        "--backend-url",
        default=os.environ.get("APEX_BACKEND_URL", "http://127.0.0.1:18888"),
        help="Primary LLM backend URL.",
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
        help="Optional fast sub-backend model identifier.",
    )
    parser.add_argument(
        "--backend-engine",
        default="hybrid",
        help="Backend engine mode passed to ApexSwarmProxy.",
    )
    parser.add_argument(
        "--level",
        default="deep",
        choices=("balanced", "deep", "ultra"),
        help="Compute level.",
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
        help="Disable VisualRefGenerator reference image synthesis.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress live progress lines.",
    )
    return parser.parse_args(argv)


async def async_main(args: argparse.Namespace) -> dict[str, Any]:
    raw_cases = [c.strip().lower() for c in str(args.cases).split(",") if c.strip()]
    if "all" in raw_cases:
        selected_cases = list(BENCHMARK_CASES.keys())
    else:
        unknown = [c for c in raw_cases if c not in BENCHMARK_CASES]
        if unknown:
            raise ValueError(f"Unknown --cases {unknown}; valid: {sorted(BENCHMARK_CASES)}")
        selected_cases = raw_cases

    selected_paths = [p.strip().lower() for p in str(args.paths).split(",") if p.strip()]
    unknown_paths = [p for p in selected_paths if p not in VALID_PATHS]
    if unknown_paths:
        raise ValueError(f"Unknown --paths {unknown_paths}; valid: {list(VALID_PATHS)}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    proxy = ApexSwarmProxy(
        backend_url=args.backend_url,
        backend_model=args.backend_model,
        backend_engine=args.backend_engine,
        fast_backend_url=args.fast_backend_url,
        fast_backend_model=args.fast_backend_model,
    )

    results: list[dict[str, Any]] = []
    case_winners: dict[str, str] = {}
    polish_v2_results: list[dict[str, Any]] = []
    t_suite0 = time.perf_counter()

    try:
        for case_id in selected_cases:
            case_spec = BENCHMARK_CASES[case_id]
            case_rows: list[dict[str, Any]] = []
            for path_name in selected_paths:
                print(
                    f"[bench_path1_vs_path4] Running case={case_id} ({case_spec['domain']}) · path={path_name}...",
                    flush=True,
                )
                row = await _run_single_cell(
                    case_id=case_id,
                    case_spec=case_spec,
                    path_name=path_name,
                    proxy=proxy,
                    enable_flux=not args.no_flux,
                    level=args.level,
                    playtest_timeout=args.playtest_timeout,
                    out_dir=out_dir,
                    verbose=not args.quiet,
                )
                case_rows.append(row)
                results.append(row)
                status = "VALID" if row["valid"] else "FAIL"
                print(
                    f"  -> {status} | elapsed={row['elapsed_s']:.2f}s | errs={row['console_error_count']} "
                    f"| frame_delta={row['frame_delta']:.2f} | color_std={row['color_std']:.1f} "
                    f"| hud_occ={row['hud_overlap_ratio']:.3f} | lines={row['html_lines']} | tokens={row['total_tokens']}",
                    flush=True,
                )

            if case_rows:
                best_row = max(case_rows, key=_score_cell_for_winner)
                case_winners[case_id] = str(best_row["path"])
                if args.polish_v2 and best_row.get("_html_code"):
                    print(
                        f"[bench_path1_vs_path4] Running v1 -> v2 polish on winner ({case_id} / {best_row['path']})...",
                        flush=True,
                    )
                    v2_res = await _run_polish_v2_on_winner(
                        winner_row=best_row,
                        case_spec=case_spec,
                        proxy=proxy,
                        playtest_timeout=args.playtest_timeout,
                        out_dir=out_dir,
                    )
                    polish_v2_results.append(v2_res)
                    print(
                        f"  -> v2 changed={v2_res['changed']} ({v2_res['action']}) | elapsed={v2_res['elapsed_s']:.2f}s "
                        f"| frame_delta={v2_res['frame_delta']:.2f} | color_std={v2_res['color_std']:.1f}",
                        flush=True,
                    )
    finally:
        await proxy.close()

    # Strip private transient fields before serializing summary.json.
    public_rows = [
        {k: v for k, v in r.items() if not k.startswith("_")}
        for r in results
    ]
    print(format_head_to_head_table(public_rows), flush=True)

    summary_payload: dict[str, Any] = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "backend_url": args.backend_url,
        "backend_model": args.backend_model,
        "level": args.level,
        "flux_enabled": not bool(args.no_flux),
        "polish_v2_enabled": bool(args.polish_v2),
        "cases": selected_cases,
        "paths": selected_paths,
        "suite_elapsed_s": round(time.perf_counter() - t_suite0, 3),
        "case_winners": case_winners,
        "aggregate": _aggregate_by_path(public_rows, selected_paths),
        "results": public_rows,
        "polish_v2": polish_v2_results,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")
    print(f"[bench_path1_vs_path4] Saved summary to {summary_path}", flush=True)
    return summary_payload


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    asyncio.run(async_main(args))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
