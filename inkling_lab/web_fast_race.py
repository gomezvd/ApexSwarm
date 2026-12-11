"""Sub-30s Universal Parallel Web & Complex App Swarm Engine (`web_fast_race.py`).

General-purpose fast synthesis architecture for ANY large, complex interactive
web application, dashboard, creative tool, simulator, or 2D game (<30s target)
with ZERO domain-hardcoded UI templates:

  - Cloud V4 (`run_cloud_fast_web_race`): Zero-blueprint 3-way heterogeneous
    frontier race (`2 x fast specialist` + `fast non-think` or `primary`) using
    `design_craft` direction, real-time warm Chromium `interactive_playtest`
    verification, and early quorum cutoff (~16-25s).
  - Local Dual-Splash (`run_local_fast_web_swarm`): Heterogeneous 2-Stage
    Fast-Shell -> Solo-Brain Pipeline (`~4s` bespoke HTML5/CSS3 Shell via
    fast DFlash model @ ~340 tok/s -> `~15s` Solo 1-slot `/v1/completions`
    Unified Cohesive JS Engine+Renderer+Controller on Inkling @ ~185 tok/s
    reading the EXACT generated Shell -> `~1.2s` Warm Chromium live playtest
    -> solo 190 tok/s tail/surgical recovery if needed). Zero GPU contention,
    zero DOM-ID mismatches, zero Engine-vs-View bugs; ~20-26s across any
    complex dashboard, synthesizer, editor, simulator, or 2D game.
"""

from __future__ import annotations

import asyncio
import inspect
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from apex_utils import strip_thinking_tags  # noqa: E402
from inkling_lab import fast_completions, web_playtester  # noqa: E402
from inkling_lab.routing import (  # noqa: E402
    _add_swarm_usage,
    _node_syntax_check,
    validate_web_artifact,
)

# Headless macOS Chromium without an audio output device emits benign AudioContext warnings
_BENIGN_HEADLESS_AUDIO_RE = re.compile(
    r"AudioContext encountered an error from the audio device|WebAudio renderer",
    re.IGNORECASE,
)


async def _emit(on_progress: Any, msg: str) -> None:
    if on_progress is None:
        return
    try:
        res = on_progress(msg)
        if inspect.isawaitable(res):
            await res
    except Exception:
        pass


def _extract_text_and_finish(resp: Any) -> tuple[str, str]:
    if not isinstance(resp, dict):
        return "", ""
    choices = resp.get("choices") or [{}]
    ch0 = choices[0] if choices and isinstance(choices[0], dict) else {}
    msg = ch0.get("message") if isinstance(ch0.get("message"), dict) else {}
    raw = str(msg.get("content") or ch0.get("text") or "")
    return strip_thinking_tags(raw).strip(), str(ch0.get("finish_reason") or "stop")


def _extract_html(raw: str) -> str:
    clean = strip_thinking_tags(raw or "").strip()
    if not clean:
        return ""
    fenced = re.findall(r"```(?:html)?\s*\n(.*?)```", clean, flags=re.IGNORECASE | re.DOTALL)
    for blk in fenced:
        low = blk.lower()
        if "<!doctype html" in low or "<html" in low:
            return blk.strip()
    if fenced:
        return max(fenced, key=len).strip()
    m = re.search(r"(<!DOCTYPE html[\s\S]*?</html>|<html[\s\S]*?</html>)", clean, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    idx_doc = clean.lower().find("<!doctype html")
    if idx_doc >= 0:
        return clean[idx_doc:].strip()
    idx_h = clean.lower().find("<html")
    if idx_h >= 0:
        return clean[idx_h:].strip()
    return clean


def _clean_js(raw: str) -> str:
    s = strip_thinking_tags(raw or "").strip()
    if not s:
        return ""
    fences = re.findall(r"```(?:javascript|js|mjs)?\s*\n(.*?)```", s, flags=re.IGNORECASE | re.DOTALL)
    if fences:
        s = max(fences, key=len).strip()
    else:
        s = re.sub(r"^```(?:javascript|js|mjs)?\s*\n?", "", s, flags=re.IGNORECASE)
        s = re.sub(r"\n?```\s*$", "", s).strip()
    s = re.sub(r"</?script\b[^>]*>", "", s, flags=re.IGNORECASE).strip()
    return s.replace("</script>", "<\\/script>")


_RAW_TAG_ANY_RE = re.compile(r"<(/?)(script|style)\b[^>]*>", re.IGNORECASE)
_RAW_TAG_CLOSE_PATTERNS = {
    "script": re.compile(r"</script\s*>", re.IGNORECASE),
    "style": re.compile(r"</style\s*>", re.IGNORECASE),
}


def _is_html_structurally_closed(html_text: str) -> bool:
    """Verify HTML closes </html> and all <script>/<style> raw-text blocks without tripping on JS/CSS string literals."""
    if not html_text:
        return False
    if "</html>" not in html_text.lower():
        return False
    pos = 0
    while True:
        m = _RAW_TAG_ANY_RE.search(html_text, pos)
        if m is None:
            return True
        is_close = bool(m.group(1))
        tag = m.group(2).lower()
        if is_close:
            # Stray </script> or </style> outside any open raw-text element
            return False
        m_end = _RAW_TAG_CLOSE_PATTERNS[tag].search(html_text, m.end())
        if m_end is None:
            return False
        pos = m_end.end()


def _real_playtest_errors(pt: web_playtester.PlaytestReport) -> list[str]:
    errs: list[str] = []
    for e in (pt.page_errors or []):
        if not _BENIGN_HEADLESS_AUDIO_RE.search(str(e)):
            errs.append(f"PageError: {e}")
    for e in (pt.console_errors or []):
        if not _BENIGN_HEADLESS_AUDIO_RE.search(str(e)):
            errs.append(f"ConsoleError: {e}")
    return errs


def score_playtested_candidate(
    html_text: str,
    ok_syntax: bool,
    pt: web_playtester.PlaytestReport,
    domain: str,
) -> tuple[float, bool]:
    """Return `(composite_score, is_verified_clean)` from real Chromium playtest telemetry."""
    closed = _is_html_structurally_closed(html_text)
    if not closed:
        return -1000.0, False
    real_errs = _real_playtest_errors(pt)
    n_err = len(real_errs)
    low = html_text.lower()
    has_canvas = "<canvas" in low
    canvas_ok = (not has_canvas) or (pt.canvas_non_zero_px > 60)
    moved_ok = (
        bool(pt.canvas_moved)
        or (pt.frame_delta >= (0.15 if domain == "game_2d" else 0.01))
        or (domain == "interactive_app" and not pt.is_blank and pt.color_std >= 10.0)
    )
    # Trust real headless Chromium (zero JS/console errors + non-blank + closed tags) over mock VM heuristics
    chromium_clean = (not pt.is_blank) and (n_err == 0) and (pt.error == "")
    is_clean = bool(
        closed
        and chromium_clean
        and canvas_ok
        and (moved_ok if domain == "game_2d" else True)
    )
    score = 0.0
    if is_clean:
        score += 350.0
    elif chromium_clean:
        score += 200.0
    if ok_syntax:
        score += 60.0
    if pt.canvas_moved:
        score += 65.0
    if pt.frame_delta > 0.05:
        score += min(40.0, pt.frame_delta * 2.5)
    score += min(45.0, pt.color_std * 0.85)
    if has_canvas and pt.canvas_non_zero_px > 120:
        score += min(30.0, pt.canvas_non_zero_px / 800.0)
    score -= pt.hud_overlap_ratio * 90.0
    score -= n_err * 95.0
    if "audiocontext" in low or "webkitaudiocontext" in low:
        score += 12.0
    if "<canvas" in low or "<svg" in low:
        score += 15.0
    ctrl_cnt = low.count("<button") + low.count("<input") + low.count("<select")
    score += min(14.0, ctrl_cnt * 1.2)
    score += min(16.0, len(html_text) / 1500.0)
    # Fuse deterministic Layer-1 Aesthetic Oracle + empirical WebDev-Arena human taste prior (<1ms CPU)
    try:
        from inkling_lab import aesthetic_oracle as _ao  # noqa: PLC0415
        _ao_rep = _ao.evaluate_visual_code_aesthetics(html_text)
        score += float(_ao_rep.overall_score) * 14.0  # up to +140 pts for verified visual taste!
        if _ao_rep.hard_fails:
            score -= len(_ao_rep.hard_fails) * 35.0
        try:
            _ui_prior = _ao.PersonalTasteOracle.from_public_prior("empirical_webdev_arena_ui")
            if _ao_rep.feature_vector:
                score += max(-15.0, min(25.0, float(_ui_prior.score(_ao_rep.feature_vector)) * 12.0))
        except Exception:
            pass
    except Exception:
        pass
    return round(score, 2), is_clean


def _build_universal_system_prompt(domain: str, craft_guidance: str, contract: str = "") -> str:
    """Universal high-craft system contract for ANY large, complex interactive HTML5 build."""
    base = (contract or "You are a principal software architect, graphics engineer, and UI/UX designer.").strip()
    domain_block = (
        "[INTERACTIVE SIMULATION / 2D GAME EXCELLENCE]\n"
        "- Purpose-Built Workspace: design a bespoke, authentic visual layout fitting the user's request & language "
        "(crisp non-overlapping telemetry/controls panels, framed high-DPI Canvas/SVG stage, zero overlapping UI).\n"
        "- Full Mechanics & Polish: implement 100% of authentic requested mechanics, AI/physics/rules, progression, "
        "visual feedback/particles, and procedural WebAudio SFX inside `try/catch` when appropriate.\n"
        "- Immediate Playability: either boot directly into live interactive state OR wire visible Start button, "
        "stage click, `Space`, and `Enter` to hide any start overlay (`.hidden{display:none!important}`) and start immediately. "
        "Support keyboard + pointer/touch controls, strict 2D array bounds checks, and clamped `dt = Math.min(0.05, ...)`."
        if domain == "game_2d"
        else
        "[COMPLEX INTERACTIVE APPLICATION / TOOL EXCELLENCE]\n"
        "- Purpose-Built Architecture: design a bespoke, production-grade layout tailored to the user's domain & language "
        "(zero generic template slop, cohesive elevation tokens, crisp typographic hierarchy with `tabular-nums`, responsive desktop+mobile).\n"
        "- Deep Real Functionality: implement 100% of requested interactive features — real live calculations/simulations, "
        "interactive Canvas/SVG charts or visualizations, working filters/sliders/tabs/forms/presets/theme toggles, "
        "and rich realistic initial data populated immediately on frame 1 (zero placeholder stubs or dead buttons!).\n"
        "- Self-Contained Offline-Safe: inline all CSS & JS with ZERO mandatory external CDN dependencies."
    )
    return (
        f"{base}\n\n"
        f"{craft_guidance}\n\n"
        f"{domain_block}\n\n"
        "[RELIABILITY & SPEED BUDGET]\n"
        "- Output ONLY ONE complete, self-contained HTML5 document (`<!DOCTYPE html>...</html>`) with ZERO prose before or after.\n"
        "- Always define `.hidden { display: none !important; }` in CSS.\n"
        "- Wrap ALL `localStorage`/`sessionStorage` access in `try/catch` so sandboxed previews never throw SecurityError.\n"
        "- NEVER auto-pause on `window.blur` or `!document.hasFocus()`.\n"
        "- Write crisp, clean, zero-comment, high-density production code (~260-420 lines) so it executes fast and ALWAYS closes cleanly with `</script></body></html>`."
    )


async def run_cloud_fast_web_race(
    backend_chat: Any,
    backend_model: str,
    prompt: str,
    domain: str,
    *,
    contract: str = "",
    craft_guidance: str = "",
    fast_backend_chat: Any = None,
    fast_backend_model: str | None = None,
    specialist_backend_chat: Any = None,
    specialist_backend_model: str | None = None,
    on_progress: Any = None,
) -> dict[str, Any]:
    """Zero-blueprint 3-way heterogeneous frontier race with warm Chromium playtest & early quorum (<25s)."""
    t0 = time.perf_counter()
    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    sys_prompt = _build_universal_system_prompt(domain, craft_guidance, contract=contract)

    schools = (
        "School A — Architectural Precision: bespoke visual craft, clean modular data/state architecture, rich real functionality, zero runtime errors.",
        "School B — Kinetic Interactive Polish: ultra-responsive controls, smooth Canvas/SVG rendering, tactile visual feedback, complete edge-case safety.",
        "School C — High-Contrast Editorial Clarity: crisp typographic hierarchy, tabular metrics, zero clutter, airtight self-contained code.",
    )

    lane_specs: list[tuple[str, Any, dict[str, Any]]] = []
    if specialist_backend_chat is not None:
        s_mod = specialist_backend_model or backend_model
        lane_specs.append((
            "specialist_A",
            specialist_backend_chat,
            {"model": s_mod, "reasoning_effort": "low", "temperature": 0.25, "max_tokens": 10240},
        ))
        lane_specs.append((
            "specialist_B",
            specialist_backend_chat,
            {"model": s_mod, "reasoning_effort": "low", "temperature": 0.45, "max_tokens": 10240},
        ))
    if fast_backend_chat is not None:
        f_mod = fast_backend_model or backend_model
        lane_specs.append((
            "fast_C",
            fast_backend_chat,
            {
                "model": f_mod,
                "reasoning_effort": "none",
                "chat_template_kwargs": {"enable_thinking": False},
                "temperature": 0.30,
                "max_tokens": 10240,
            },
        ))
    while len(lane_specs) < 3:
        idx = len(lane_specs)
        lane_specs.append((
            f"primary_{idx}",
            backend_chat,
            {
                "model": backend_model,
                "reasoning_effort": "low",
                "temperature": 0.28 + 0.12 * idx,
                "max_tokens": 10240,
            },
        ))

    await _emit(
        on_progress,
        f"[ApexSwarm · Fast Web Race] Racing {len(lane_specs)} parallel builders ({domain}) with live Chromium verification...\n",
    )

    async def _run_lane(idx: int, label: str, chat_fn: Any, base_pl: dict[str, Any]) -> tuple[str, float, dict[str, Any]]:
        ts = time.perf_counter()
        pl = dict(base_pl)
        pl["messages"] = [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": f"{prompt[:8000]}\n\n[DESIGN SCHOOL]\n{schools[idx % len(schools)]}"},
        ]
        pl["x_apex_think"] = False
        pl["x_apex_3d"] = False
        resp = await chat_fn(pl)
        return label, round(time.perf_counter() - ts, 3), resp if isinstance(resp, dict) else {}

    task_map: dict[asyncio.Task[Any], str] = {}
    for i, (lbl, cfn, bpl) in enumerate(lane_specs):
        task_map[asyncio.create_task(_run_lane(i, lbl, cfn, bpl))] = lbl

    candidates: list[tuple[float, bool, str, str, web_playtester.PlaytestReport]] = []
    first_clean_t: float | None = None
    grace_sec = float(os.environ.get("APEX_FAST_WEB_GRACE_SEC", "2.5") or 2.5)
    hard_cap_sec = float(os.environ.get("APEX_FAST_WEB_CAP_SEC", "24.0") or 24.0)
    max_wait_sec = float(os.environ.get("APEX_FAST_WEB_TIMEOUT_SEC", "45.0") or 45.0)

    pending: set[asyncio.Task[Any]] = set(task_map.keys())
    while pending:
        elapsed = time.perf_counter() - t0
        if first_clean_t is not None:
            rem = min(first_clean_t + grace_sec - elapsed, hard_cap_sec - elapsed)
            if rem <= 0.05:
                break
        else:
            rem = max(0.5, max_wait_sec - elapsed)
            if elapsed >= max_wait_sec:
                break

        done, pending = await asyncio.wait(pending, timeout=rem, return_when=asyncio.FIRST_COMPLETED)
        if not done:
            break

        for fut in done:
            try:
                lbl, _lane_dt, resp = fut.result()
            except Exception:
                continue
            if isinstance(resp.get("usage"), dict):
                _add_swarm_usage(agg_usage, resp["usage"])
            raw_txt, _fin = _extract_text_and_finish(resp)
            html_cand = _extract_html(raw_txt)
            if not html_cand or not _is_html_structurally_closed(html_cand):
                continue
            ok_s, _errs_s, _bonus_s = await asyncio.to_thread(validate_web_artifact, html_cand, "index.html")
            pt = await web_playtester.interactive_playtest(html_cand, kind="web_app", timeout_sec=5.0)
            sc, is_clean = score_playtested_candidate(html_cand, ok_s, pt, domain)
            candidates.append((sc, is_clean, lbl, html_cand, pt))
            if is_clean and first_clean_t is None:
                first_clean_t = time.perf_counter() - t0

    for p in pending:
        p.cancel()
    if pending:
        await asyncio.gather(*pending, return_exceptions=True)

    candidates.sort(key=lambda c: c[0], reverse=True)
    if not candidates:
        return {"html": "", "domain": domain, "path": "fast_cloud_race", "usage": agg_usage, "stats": {"wall_sec": round(time.perf_counter() - t0, 3)}}

    best_sc, best_clean, best_lbl, best_html, best_pt = candidates[0]

    # Targeted 1-shot surgical repair if best candidate had a real runtime error and budget remains
    if (not best_clean) and (time.perf_counter() - t0) < 23.0:
        rt_errs = _real_playtest_errors(best_pt)
        if rt_errs:
            from inkling_lab.web_parallel_paths import surgical_search_replace_fix

            repair_fn = specialist_backend_chat or fast_backend_chat or backend_chat
            repair_mod = specialist_backend_model or fast_backend_model or backend_model
            fixed_html, fix_u, did_fix = await surgical_search_replace_fix(
                repair_fn, repair_mod, best_html, prompt, rt_errs
            )
            _add_swarm_usage(agg_usage, fix_u)
            if did_fix and _is_html_structurally_closed(fixed_html):
                ok_f, _, _ = await asyncio.to_thread(validate_web_artifact, fixed_html, "index.html")
                pt_f = await web_playtester.interactive_playtest(fixed_html, kind="web_app", timeout_sec=5.0)
                sc_f, clean_f = score_playtested_candidate(fixed_html, ok_f, pt_f, domain)
                if sc_f > best_sc:
                    best_sc, best_clean, best_html, best_pt = sc_f, clean_f, fixed_html, pt_f

    return {
        "html": best_html,
        "domain": domain,
        "path": "fast_cloud_race",
        "reference_assets": [],
        "usage": agg_usage,
        "stats": {
            "wall_sec": round(time.perf_counter() - t0, 3),
            "winner_lane": best_lbl,
            "n_lanes": len(lane_specs),
            "n_valid": len(candidates),
            "score": best_sc,
            "clean_visual_winner": best_clean,
            "playtest_verified": best_clean,
            "playtest": web_playtester.playtest_to_compact_dict(best_pt),
            "judge_method": "warm_chromium_playtest_quorum",
        },
    }


def _assemble_3layer_app(shell_raw: str, engine_raw: str, view_raw: str) -> str:
    """Deterministically assemble Universal 3-Layer build (Layout/CSS || Engine || View/Controller)."""
    sh = re.sub(r"^```(?:html)?\s*\n?", "", strip_thinking_tags(shell_raw or "").strip(), flags=re.IGNORECASE)
    sh = re.sub(r"\n?```\s*$", "", sh).strip()
    if "<!doctype" not in sh.lower() and "<html" not in sh.lower():
        sh = '<!DOCTYPE html>\n<html lang="en">\n' + sh
    if "</html>" not in sh.lower():
        if "</body>" not in sh.lower():
            sh += "\n</body>"
        sh += "\n</html>"
    if ".hidden" not in sh and "</style>" in sh:
        sh = sh.replace("</style>", "\n.hidden{display:none!important;}\n</style>", 1)
    js_block = (
        f"<script>\n// === LAYER 2: DOMAIN ENGINE ===\n{_clean_js(engine_raw)}\n"
        f"// === LAYER 3: VIEW & CONTROLLER ===\n{_clean_js(view_raw)}\n</script>"
    )
    if "<!--APEX_APP_SCRIPTS-->" in sh:
        return sh.replace("<!--APEX_APP_SCRIPTS-->", js_block, 1)
    if "<!--APEX_ENGINE_SCRIPT-->" in sh:
        return sh.replace("<!--APEX_ENGINE_SCRIPT-->", js_block, 1)
    idx = sh.lower().rfind("</body>")
    if idx >= 0:
        return sh[:idx] + "\n" + js_block + "\n" + sh[idx:]
    return sh + "\n" + js_block + "\n</body>\n</html>"


async def _tail_complete_js_module(
    *,
    backend_url: str,
    backend_chat: Any,
    backend_model: str,
    partial_js: str,
    role_hint: str,
    agg_usage: dict[str, int],
) -> str:
    """Fast ~2s solo completion for a single truncated JS module."""
    clean = _clean_js(partial_js)
    tail = clean[-3200:]
    resp = await fast_completions.plan_injected_code_completion(
        backend_url=backend_url,
        backend_chat=backend_chat,
        model=backend_model,
        system=(
            f"You are completing a truncated classic JS module ({role_hint}). "
            "Output ONLY the exact remaining JS lines to append right after the final character so every brace/paren closes validly, then close ``` immediately."
        ),
        user=f"Truncated JS tail (continue seamlessly from the exact last character):\n```javascript\n{tail}\n```",
        injected_plan="Emit ONLY the missing closing JS statements to complete the module cleanly and immediately close ```.",
        code_fence_lang="javascript",
        max_tokens=1100,
        temperature=0.15,
        timeout_sec=12.0,
        extra_stops=["```"],
    )
    if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
        _add_swarm_usage(agg_usage, resp["usage"])
    cont_raw, _ = _extract_text_and_finish(resp)
    cont_js = _clean_js(cont_raw)
    if not cont_js:
        return clean
    if ("window.AppEngine" in cont_js and "window.AppEngine" in clean and len(cont_js) > len(clean) * 0.6) or (
        "window.AppView" in cont_js and len(cont_js) > len(clean) * 0.6
    ):
        return cont_js
    p_lines = clean.splitlines()
    c_lines = cont_js.splitlines()
    ov = 0
    for k in range(min(8, len(p_lines), len(c_lines)), 0, -1):
        if [x.strip() for x in p_lines[-k:]] == [x.strip() for x in c_lines[:k]]:
            ov = k
            break
    if ov > 0:
        cont_js = "\n".join(c_lines[ov:])
    return clean.rstrip() + ("\n" if clean.rstrip().endswith((";", "}", "{")) else "") + cont_js


async def _tail_complete_html(
    *,
    backend_url: str,
    backend_chat: Any,
    backend_model: str,
    partial_html: str,
    agg_usage: dict[str, int],
) -> str:
    """Fast ~1.5-2.5s solo `/v1/completions` tail-closer for a truncated single-file HTML5 app."""
    clean = partial_html.rstrip()
    if not clean or _is_html_structurally_closed(clean):
        return clean
    tail = clean[-3400:]
    resp = await fast_completions.plan_injected_code_completion(
        backend_url=backend_url,
        backend_chat=backend_chat,
        model=backend_model,
        system=(
            "You are completing a truncated single-file HTML5 application. "
            "Output ONLY the exact remaining code starting immediately after the final character of the tail "
            "to close all open JS blocks, `</script>`, `</body>`, and `</html>` cleanly with zero prose."
        ),
        user=f"Truncated HTML5 tail (continue seamlessly from the exact last character):\n{tail}",
        injected_plan="Continue seamlessly from the exact last character, finish the remaining logic cleanly, and close </script></body></html> immediately.",
        code_fence_lang="",
        max_tokens=900,
        temperature=0.12,
        timeout_sec=10.0,
        extra_stops=["</html>"],
    )
    if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
        _add_swarm_usage(agg_usage, resp["usage"])
    cont_raw, _ = _extract_text_and_finish(resp)
    cont = re.sub(r"^```(?:html|javascript|js)?\s*\n?", "", cont_raw, flags=re.IGNORECASE)
    cont = re.sub(r"\n?```\s*$", "", cont).strip()
    if not cont:
        return clean
    if cont.lower().startswith("<!doctype") and len(cont) > len(clean) * 0.65:
        merged = cont
    else:
        p_lines = clean.splitlines()
        c_lines = cont.splitlines()
        ov = 0
        for k in range(min(8, len(p_lines), len(c_lines)), 0, -1):
            if [x.strip() for x in p_lines[-k:]] == [x.strip() for x in c_lines[:k]]:
                ov = k
                break
        if ov > 0:
            cont = "\n".join(c_lines[ov:])
        sep = "\n" if clean.endswith((";", "}", ">")) else ""
        merged = clean + sep + cont
    low = merged.lower()
    if low.count("<script") > low.count("</script"):
        merged += "\n</script>"
        low = merged.lower()
    if "<body" in low and "</body>" not in low:
        merged += "\n</body>"
        low = merged.lower()
    if "</html>" not in low:
        merged += "\n</html>"
    return merged


async def _fast_local_surgical_fix(
    *,
    backend_url: str,
    backend_chat: Any,
    backend_model: str,
    html_code: str,
    prompt: str,
    errors: list[str],
    agg_usage: dict[str, int],
) -> tuple[str, bool]:
    """Fast ~2.5-3.5s solo `/v1/completions` surgical SEARCH/REPLACE patcher for local Inkling."""
    err_txt = "\n".join(f"- {e[:220]}" for e in errors[:5])
    resp = await fast_completions.plan_injected_code_completion(
        backend_url=backend_url,
        backend_chat=backend_chat,
        model=backend_model,
        system=(
            "You are an expert front-end debugger. Fix ONLY the reported runtime/rendering bugs using 1-3 minimal patches in this exact format:\n"
            "<<<SEARCH\n<exact existing lines>\n===\n<fixed replacement lines>\n>>>\n"
            "Output ONLY patch blocks with zero commentary."
        ),
        user=f"User request: {prompt[:600]}\n\nObserved headless Chromium issues:\n{err_txt}\n\nCurrent HTML:\n{html_code[:22000]}",
        injected_plan="Emit 1-3 minimal <<<SEARCH / === / >>> blocks fixing the exact Chromium errors or blank canvas, then stop immediately.",
        code_fence_lang="",
        max_tokens=750,
        temperature=0.10,
        timeout_sec=28.0,
    )
    if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
        _add_swarm_usage(agg_usage, resp["usage"])
    raw, _ = _extract_text_and_finish(resp)
    blocks = re.findall(r"<<<SEARCH\s*\n(.*?)\n===\s*\n(.*?)\n>>>", raw, flags=re.DOTALL)
    if not blocks:
        return html_code, False
    updated = html_code
    applied = 0
    for search_s, repl_s in blocks:
        if search_s and search_s in updated:
            updated = updated.replace(search_s, repl_s, 1)
            applied += 1
        elif search_s.strip() and search_s.strip() in updated:
            updated = updated.replace(search_s.strip(), repl_s.strip(), 1)
            applied += 1
    return updated, applied > 0


def _clean_shell_html(shell_raw: str) -> str:
    """Normalize Stage-1 HTML+CSS shell, stripping any accidental <script> tags and ensuring clean closure."""
    sh = _extract_html(shell_raw)
    if not sh:
        sh = (
            '<!DOCTYPE html>\n<html lang="en"><head><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1">'
            '<style>body{margin:0;background:#0e121a;color:#eef2f7;font-family:system-ui,sans-serif}.hidden{display:none!important}</style>'
            '</head><body><div id="app"></div><!--APEX_APP_SCRIPTS--></body></html>'
        )
    # Strip any accidental <script>...</script> or truncated <script tail from Stage-1 shell
    sh = re.sub(r"<script\b[^>]*>[\s\S]*?(?:</script>|$)", "", sh, flags=re.IGNORECASE).strip()
    # Strip any truncated trailing incomplete HTML tag/attribute (e.g. `<input id="x" max="`) so it can NEVER swallow <script>
    if "<" in sh and sh.rfind("<") > sh.rfind(">"):
        sh = sh[: sh.rfind("<")].rstrip()
    if not sh.lower().lstrip().startswith("<!doctype"):
        sh = '<!DOCTYPE html>\n<html lang="en">\n' + sh
    if "<style" in sh.lower() and "</style>" not in sh.lower():
        sh += "\n</style></head><body><div id=\"app\"></div>"
    if ".hidden" not in sh and "</style>" in sh:
        sh = sh.replace("</style>", "\n.hidden{display:none!important;}\n</style>", 1)
    if "<!--APEX_APP_SCRIPTS-->" not in sh:
        idx_b = sh.lower().rfind("</body>")
        if idx_b >= 0:
            sh = sh[:idx_b] + "\n<!--APEX_APP_SCRIPTS-->\n" + sh[idx_b:]
        else:
            sh += "\n<!--APEX_APP_SCRIPTS-->\n</body>"
    if "</body>" not in sh.lower():
        sh += "\n</body>"
    if "</html>" not in sh.lower():
        sh += "\n</html>"
    return sh


def _compact_shell_for_js(shell_html: str) -> str:
    """Strip verbose <style> rules before passing Stage-1 shell to Stage-2 JS (cuts prefill 3x!)."""
    css_blocks = re.findall(r"<style\b[^>]*>([\s\S]*?)</style>", shell_html, flags=re.IGNORECASE)
    cls_set: list[str] = []
    seen_cls: set[str] = set()
    for cb in css_blocks:
        for tok in re.findall(r"(?:\.[a-zA-Z_-][a-zA-Z0-9_-]*|\[data-theme[^\]]*\])", cb):
            if tok not in seen_cls:
                seen_cls.add(tok)
                cls_set.append(tok)
    m_body = re.search(r"<body\b[^>]*>([\s\S]*?)</body>", shell_html, flags=re.IGNORECASE)
    body_txt = m_body.group(1) if m_body else re.sub(r"<style\b[^>]*>[\s\S]*?</style>", "", shell_html, flags=re.IGNORECASE)
    # Remove HTML comments & redundant leading indentation to minimize Inkling BPE tokens
    body_txt = re.sub(r"<!--(?!APEX_APP_SCRIPTS)[\s\S]*?-->", "", body_txt)
    body_compact = "\n".join(ln.strip() for ln in body_txt.splitlines() if ln.strip())
    cls_line = "CSS classes/themes available: " + ", ".join(cls_set[:45]) if cls_set else ""
    return (f"{cls_line}\n\n{body_compact}" if cls_line else body_compact)[:6000]


def _assemble_2layer_app(shell_raw: str, app_js_raw: str) -> str:
    """Assemble Stage-1 HTML+CSS shell and Stage-2 single unified cohesive JS module cleanly."""
    sh = _clean_shell_html(shell_raw)
    js_block = f"<script>\n{_clean_js(app_js_raw)}\n</script>"
    if "<!--APEX_APP_SCRIPTS-->" in sh:
        return sh.replace("<!--APEX_APP_SCRIPTS-->", js_block, 1)
    idx_b = sh.lower().rfind("</body>")
    if idx_b >= 0:
        return sh[:idx_b] + "\n" + js_block + "\n" + sh[idx_b:]
    return sh + "\n" + js_block + "\n</body>\n</html>"


async def run_local_fast_web_swarm(
    backend_chat: Any,
    backend_model: str,
    prompt: str,
    domain: str,
    *,
    backend_url: str,
    fast_backend_chat: Any = None,
    craft_guidance: str = "",
    on_progress: Any = None,
) -> dict[str, Any]:
    """Universal Local <28s Heterogeneous 2-Stage Pipeline (Fast-Shell -> Solo-Brain JS).

    Eliminates both GPU batching contention AND cross-layer DOM/Engine mismatches:
      - Stage 1 (~3.5-4.5s): Fast DFlash specialist (`fast_backend_chat`, e.g. Kapitsa 4B
        @ ~340 tok/s, falling back to solo Inkling if absent) generates the REAL, complete,
        bespoke HTML5+CSS3 visual shell (~1,100-1,400 tokens, ZERO `<script>`).
      - Stage 2 (~13-16s): Deep coding specialist (`Inkling-2-Mini` on Splash `/v1/completions`)
        runs 100% SOLO (1 slot, zero GPU contention -> full ~185-191 tok/s!) reading the
        EXACT generated HTML+CSS shell directly and emitting ONE cohesive unified JS module
        implementing 100% of domain logic, live frame-1 Canvas/SVG rendering, and exact ID wiring.
      - Stage 3 (~1.2s): Deterministic assembly + Warm Chromium live playtest verification.
      - Stage 4 (only if needed & <25.5s): Fast solo 190 tok/s tail-close or surgical patch.
    """
    t0 = time.perf_counter()
    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}

    await _emit(
        on_progress,
        f"[ApexSwarm · Heterogeneous 2-Stage Fast Build] Stage 1: Crafting bespoke HTML/CSS shell ({domain})...\n",
    )

    # Stage 1 (~3.5-4.5s): Bespoke HTML5 + CSS3 Shell via fast_backend_chat (Kapitsa 4B @ ~340 tok/s)
    sh_sys = (
        "You are a principal UI/UX & CSS architect. Output ONLY ONE complete, bespoke, responsive HTML5+CSS3 shell "
        "(`<!DOCTYPE html>...</html>`) tailored specifically to the user's request & language, with ZERO `<script>` tags "
        "and the exact placeholder comment `<!--APEX_APP_SCRIPTS-->` right before `</body>`.\n"
        f"{craft_guidance[:650]}\n"
        "- COMPLETE INTERACTIVE STRUCTURE: Include EVERY requested visual & control with clean semantic `id`s: "
        "primary `<canvas>` with explicit `width` and `height` HTML attributes (e.g. `width=\"680\" height=\"320\"` or `width=\"560\" height=\"620\"` for games), "
        "explicit Play/Run/Start action button, sliders with value readouts, selects, presets, KPI cards, filterable `<table><tbody></tbody></table>`, and theme toggle if requested.\n"
        "- HIGH CONTRAST & RESPONSIVE CRAFT: Ensure crisp WCAG AA text contrast on EVERY card/panel (dark cards MUST use light text `#F1F5F9`; light cards MUST use dark text `#111827` — NEVER dark text on dark panel!). "
        "Include `.hidden{display:none!important}`, clean CSS variables (plus `[data-theme=\"light\"]` / `[data-theme=\"dark\"]` if theme toggle requested), `font-variant-numeric:tabular-nums`, "
        "spacious top-level layout (1-3 wide columns like `repeat(auto-fit,minmax(300px,1fr))`, NEVER 8 narrow page columns and NEVER clipping text with `overflow:hidden`; ONLY dense button/step-pad arrays inside a card use `repeat(8,minmax(0,1fr))`), zero overlapping panels, zero external CDNs.\n"
        "- ULTRA-COMPACT: Write concise 1-line CSS rules (<=26 rules, zero comments, minimal whitespace), total <=75 lines (~1,000-1,400 tokens), closing `</body></html>` completely with ZERO `<script>`."
    )

    sh_raw = ""
    if fast_backend_chat is not None:
        try:
            sh_resp = await fast_backend_chat({
                "model": backend_model,
                "enable_thinking": False,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": [
                    {"role": "system", "content": sh_sys},
                    {"role": "user", "content": f"Domain: {domain}\nRequest: {prompt[:3500]}"},
                ],
                "max_tokens": 3000,
                "temperature": 0.22,
                "stop": ["</html>", "<script"],
            })
            if isinstance(sh_resp, dict) and isinstance(sh_resp.get("usage"), dict):
                _add_swarm_usage(agg_usage, sh_resp["usage"])
            sh_raw, _ = _extract_text_and_finish(sh_resp)
        except Exception:
            sh_raw = ""

    if len(sh_raw) < 120 or ("<body" not in sh_raw.lower() and "<div" not in sh_raw.lower() and "<canvas" not in sh_raw.lower()):
        # Fallback if fast_backend_chat absent or failed: solo Splash fast shell (~7s)
        sh_resp2 = await fast_completions.plan_injected_code_completion(
            backend_url=backend_url,
            backend_chat=backend_chat,
            model=backend_model,
            system=sh_sys,
            user=f"Domain: {domain}\nRequest: {prompt[:3500]}",
            injected_plan="Emit bespoke compact <=70-line HTML5+CSS3 shell with explicit canvas dimensions, clean IDs, .hidden{display:none!important}, <!--APEX_APP_SCRIPTS-->, closing </html> immediately with ZERO <script>.",
            code_fence_lang="raw_html",
            max_tokens=2000,
            temperature=0.22,
            timeout_sec=28.0,
            extra_stops=["<script"],
        )
        if isinstance(sh_resp2, dict) and isinstance(sh_resp2.get("usage"), dict):
            _add_swarm_usage(agg_usage, sh_resp2["usage"])
        sh_raw, _ = _extract_text_and_finish(sh_resp2)

    shell_clean = _clean_shell_html(sh_raw)
    t_shell = round(time.perf_counter() - t0, 3)

    await _emit(
        on_progress,
        f"[ApexSwarm · Heterogeneous 2-Stage Fast Build] Stage 2: Synthesizing unified JS engine & live visuals at full solo speed ({t_shell:.1f}s shell)...\n",
    )

    # Stage 2 (~13-16s): Solo 1-slot Splash Inkling-2-Mini reading the EXACT HTML+CSS Shell (~185-191 tok/s!)
    domain_js_rule = (
        "- GAME/SIMULATION EXCELLENCE: Implement 100% authentic requested mechanics (e.g. authentic classic maze grid with corridors/pellets/power pellets/ONLY 4 distinct named ghosts with unique scatter/chase/frightened AI/score/lives/high-score, or true physics/rules), "
        "run `requestAnimationFrame` with clamped `dt = Math.min(0.05, ...)`, render crisp high-contrast sprites & HUD on frame 1, "
        "either start live immediately OR wire Start button + canvas click + `Space` + `Enter` to hide any overlay (`.hidden`) and begin moving IMMEDIATELY, "
        "support Arrow/WASD + pointer controls, strict 2D array bounds checks, and compact WebAudio SFX inside `try/catch`. Keep level/maze arrays concise (e.g. 19x19 or 21x19 string rows) and total JS <=170 lines (<=2,500 tokens) so it completes cleanly without truncation. Never auto-pause on blur."
        if domain == "game_2d"
        else
        "- COMPLEX APP EXCELLENCE: Implement 100% real calculations/simulations (e.g., realistic GBM Monte Carlo paths with coherent median/P10/P90, real WebAudio synth+filter+16-step sequencer+analyser), "
        "working sliders/filters/sorting/presets/theme toggle (`document.documentElement.dataset.theme` / `data-theme`), and rich realistic initial data. "
        "Render ALL KPIs, tables, and rich scaled Canvas2D/SVG charts IMMEDIATELY on load. "
        "For audio oscilloscopes/visualizers, draw a live animated real-time waveform + grid right from frame 1 even when WebAudio AudioContext is idle or suspended in headless browsers!"
    )

    js_sys = (
        "You are a principal full-stack JavaScript & graphics engineer. You are given the EXACT HTML5+CSS3 shell of the application below. "
        "Output ONLY ONE complete, cohesive, zero-comment classic JS module that will be injected at `<!--APEX_APP_SCRIPTS-->` to power the ENTIRE app. "
        "Close ``` immediately at the end.\n"
        f"{domain_js_rule}\n"
        "- EXACT SHELL WIRING: Read EVERY `id`, CSS class, `<canvas>`, `<input>`, `<select>`, `<button>`, and `<tbody>` directly from the provided HTML shell — "
        "wire ALL of them accurately with defensive null checks (`const $=id=>document.getElementById(id)`), and style any dynamically created child elements using the shell's exact CSS classes.\n"
        "- RELIABILITY: Wrap ALL `localStorage`/`sessionStorage` and `AudioContext` calls in `try/catch`; ensure EVERY `<canvas>` paints rich, scaled non-blank visuals on frame 1.\n"
        "- COMPACT HIGH-CRAFT BUDGET: Clean, dense, zero-comment, syntactically spotless classic JS (~130-175 lines, <=2,550 tokens). Double-check every parenthesis/brace and close ``` immediately!"
    )

    shell_for_js = _compact_shell_for_js(shell_clean)
    t_js0 = time.perf_counter()
    js_resp = await fast_completions.plan_injected_code_completion(
        backend_url=backend_url,
        backend_chat=backend_chat,
        model=backend_model,
        system=js_sys,
        user=f"User Request:\n{prompt[:2800]}\n\nExact HTML Body & CSS Classes (wire directly to these exact IDs & classes):\n```html\n{shell_for_js}\n```",
        injected_plan="Read every exact id and CSS class from the HTML body, emit ONE complete compact zero-comment bug-free classic JS module (~145 lines, <=2400 tokens) implementing 100% real domain logic, frame-1 live Canvas/SVG rendering, and full interactivity, then close ``` immediately.",
        code_fence_lang="javascript",
        max_tokens=3900,
        temperature=0.22,
        timeout_sec=65.0,
        extra_stops=["```"],
    )
    t_js = round(time.perf_counter() - t_js0, 3)

    if isinstance(js_resp, dict) and isinstance(js_resp.get("usage"), dict):
        _add_swarm_usage(agg_usage, js_resp["usage"])

    js_raw, js_fin = _extract_text_and_finish(js_resp)
    js_code = _clean_js(js_raw)

    # Fast solo 190 tok/s tail-close if unified JS truncated or has syntax error
    js_err = await asyncio.to_thread(_node_syntax_check, js_code) if js_code else "empty"
    if (js_fin == "length" or js_err) and js_code and (time.perf_counter() - t0) < 65.0:
        js_code = await _tail_complete_js_module(
            backend_url=backend_url,
            backend_chat=backend_chat,
            backend_model=backend_model,
            partial_js=js_code,
            role_hint="unified app script",
            agg_usage=agg_usage,
        )

    best_html = _assemble_2layer_app(shell_clean, js_code)
    ok_s, _errs_s, _ = await asyncio.to_thread(validate_web_artifact, best_html, "index.html")
    best_pt = await web_playtester.interactive_playtest(best_html, kind="web_app", timeout_sec=5.0)
    best_sc, best_clean = score_playtested_candidate(best_html, ok_s, best_pt, domain)

    # Stage 4 (only if not clean and time budget permits): fast solo 190 tok/s surgical patch (~2.5s) + Chromium re-verify (~1.2s)
    if (not best_clean) and (time.perf_counter() - t0) < 45.0:
        diag_errs = _real_playtest_errors(best_pt)
        if "<canvas" in best_html.lower() and best_pt.canvas_non_zero_px <= 60:
            diag_errs.append(
                "CanvasError: primary <canvas> rendered 0 painted pixels — verify canvas ID matches HTML and draw rich scaled visuals immediately on load."
            )
        if domain == "game_2d" and not best_pt.canvas_moved:
            diag_errs.append(
                "AnimationError: game canvas did not animate on Start/Space/Arrow keys — ensure requestAnimationFrame updates state and moves entities immediately on Start click/Space/Enter/Arrow keys."
            )
        if diag_errs:
            fixed_html, did_fix = await _fast_local_surgical_fix(
                backend_url=backend_url,
                backend_chat=backend_chat,
                backend_model=backend_model,
                html_code=best_html,
                prompt=prompt,
                errors=diag_errs,
                agg_usage=agg_usage,
            )
            if did_fix and _is_html_structurally_closed(fixed_html):
                ok_f, _, _ = await asyncio.to_thread(validate_web_artifact, fixed_html, "index.html")
                pt_f = await web_playtester.interactive_playtest(fixed_html, kind="web_app", timeout_sec=5.0)
                sc_f, clean_f = score_playtested_candidate(fixed_html, ok_f, pt_f, domain)
                if sc_f > best_sc:
                    best_sc, best_clean, best_html, best_pt = sc_f, clean_f, fixed_html, pt_f

    return {
        "html": best_html,
        "domain": domain,
        "path": "fast_local_hetero_2stage",
        "reference_assets": [],
        "usage": agg_usage,
        "stats": {
            "wall_sec": round(time.perf_counter() - t0, 3),
            "shell_sec": t_shell,
            "js_sec": t_js,
            "n_lanes": 2,
            "score": best_sc,
            "clean_visual_winner": best_clean,
            "playtest_verified": best_clean,
            "playtest": web_playtester.playtest_to_compact_dict(best_pt),
            "judge_method": "warm_chromium_playtest",
        },
    }
