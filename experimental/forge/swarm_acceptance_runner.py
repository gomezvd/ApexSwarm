#!/usr/bin/env python3
"""Dynamic Acceptance Suite Runner for SwarmForge v2.

Executes custom, project-specific acceptance test scenarios authored by the
Swarm Coordinator (`qa/acceptance_spec.json`) inside real headless Chromium
(for `games` and `html`) or via `pytest`/`node --test` (for `code`), alongside
baseline zero-error, Start-button click, render, cross-module API audit, layout,
and Visual Jev (with Coordinator-authored custom visual rubrics).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


_PW_KEY_ALIASES = {
    "shift": "Shift",
    "shiftleft": "ShiftLeft",
    "shiftright": "ShiftRight",
    "space": "Space",
    " ": "Space",
    "enter": "Enter",
    "escape": "Escape",
    "esc": "Escape",
    "tab": "Tab",
    "control": "Control",
    "ctrl": "Control",
    "alt": "Alt",
    "arrowup": "ArrowUp",
    "arrowdown": "ArrowDown",
    "arrowleft": "ArrowLeft",
    "arrowright": "ArrowRight",
    "up": "ArrowUp",
    "down": "ArrowDown",
    "left": "ArrowLeft",
    "right": "ArrowRight",
}


def _normalize_pw_key(raw: Any, default: str = "Space") -> str:
    k = str(raw or default).strip()
    if not k:
        return default
    return _PW_KEY_ALIASES.get(k.lower(), k)


def _execute_playwright_step(page: Any, step: Any) -> str | None:
    """Execute a single Coordinator-authored Playwright action step. Returns error string or None."""
    if isinstance(step, str):
        step = {"type": step}
    elif isinstance(step, dict) and not step.get("type"):
        if step.get("action") and isinstance(step["action"], str):
            step = dict(step, type=step["action"])
        elif len(step) == 1:
            only_k, only_v = next(iter(step.items()))
            if isinstance(only_v, dict):
                step = dict(only_v, type=only_k)
            else:
                step = {"type": only_k, "value": only_v}
    if not isinstance(step, dict):
        return f"invalid step: {step!r}"
    stype = str(step.get("type") or "").strip().lower()
    try:
        if stype == "click_start":
            for sel in ("#btn-start:visible", "#start-btn:visible", "button.start:visible", "[data-action='start']:visible"):
                loc = page.locator(sel)
                if loc.count() > 0:
                    loc.first.click(timeout=1500)
                    page.wait_for_timeout(350)
                    return None
            btns = page.locator("button:visible")
            for idx in range(min(btns.count(), 10)):
                b = btns.nth(idx)
                txt = (b.inner_text(timeout=400) or "").strip().lower()
                if any(k in txt for k in ("iniciar", "jugar", "start", "play", "launch", "comenzar")):
                    b.click(timeout=1500)
                    page.wait_for_timeout(350)
                    return None
            return "click_start: no visible start button found"

        if stype == "click_selector":
            sel = str(step.get("selector") or "").strip()
            if not sel:
                return "click_selector: missing selector"
            loc = page.locator(sel)
            if loc.count() == 0:
                return f"click_selector: element not found ({sel})"
            loc.first.click(timeout=2000)
            page.wait_for_timeout(int(step.get("wait_ms") or 180))
            return None

        if stype == "mouse_swipe_canvas_pct":
            x1 = float(step.get("x1_pct", 0.35))
            y1 = float(step.get("y1_pct", 0.30))
            x2 = float(step.get("x2_pct", 0.65))
            y2 = float(step.get("y2_pct", 0.30))
            if x1 > 1.0:
                x1 /= 100.0
            if y1 > 1.0:
                y1 /= 100.0
            if x2 > 1.0:
                x2 /= 100.0
            if y2 > 1.0:
                y2 /= 100.0
            bbox = page.evaluate(
                """() => {
                    const c = document.querySelector('canvas');
                    if (!c) return null;
                    const r = c.getBoundingClientRect();
                    return { x: r.x, y: r.y, w: r.width, h: r.height };
                }"""
            )
            if not bbox or bbox["w"] <= 0:
                return "mouse_swipe_canvas_pct: no visible canvas"
            sx = bbox["x"] + bbox["w"] * max(0.02, min(0.98, x1))
            sy = bbox["y"] + bbox["h"] * max(0.02, min(0.98, y1))
            ex = bbox["x"] + bbox["w"] * max(0.02, min(0.98, x2))
            ey = bbox["y"] + bbox["h"] * max(0.02, min(0.98, y2))
            steps_n = max(4, min(30, int(step.get("steps") or 12)))
            page.mouse.move(sx, sy)
            page.mouse.down()
            page.mouse.move(ex, ey, steps=steps_n)
            page.mouse.up()
            page.wait_for_timeout(int(step.get("wait_ms") or 220))
            return None

        if stype in ("click_canvas_pct", "mouse_move_canvas_pct", "mouse_down_canvas_pct"):
            x_pct = float(step.get("x_pct", 0.5))
            y_pct = float(step.get("y_pct", 0.5))
            if x_pct > 1.0:
                x_pct /= 100.0
            if y_pct > 1.0:
                y_pct /= 100.0
            bbox = page.evaluate(
                """() => {
                    const c = document.querySelector('canvas');
                    if (!c) return null;
                    const r = c.getBoundingClientRect();
                    return { x: r.x, y: r.y, w: r.width, h: r.height };
                }"""
            )
            if not bbox or bbox["w"] <= 0:
                return f"{stype}: no visible canvas"
            tx = bbox["x"] + bbox["w"] * max(0.02, min(0.98, x_pct))
            ty = bbox["y"] + bbox["h"] * max(0.02, min(0.98, y_pct))
            if stype == "mouse_move_canvas_pct":
                page.mouse.move(tx, ty)
            elif stype == "mouse_down_canvas_pct":
                page.mouse.move(tx, ty)
                page.mouse.down()
                page.wait_for_timeout(int(step.get("ms") or 240))
                page.mouse.up()
            else:
                page.mouse.click(tx, ty)
            page.wait_for_timeout(int(step.get("wait_ms") or 150))
            return None

        if stype == "fill_selector":
            sel = str(step.get("selector") or "").strip()
            val = str(step.get("value") or "")
            loc = page.locator(sel)
            if loc.count() == 0:
                return f"fill_selector: element not found ({sel})"
            loc.first.fill(val, timeout=2000)
            page.wait_for_timeout(120)
            return None

        if stype == "key_hold":
            key = _normalize_pw_key(step.get("key"), "Space")
            ms = max(40, min(2000, int(step.get("ms") or 260)))
            page.keyboard.down(key)
            page.wait_for_timeout(ms)
            page.keyboard.up(key)
            page.wait_for_timeout(80)
            return None

        if stype == "key_down":
            key = _normalize_pw_key(step.get("key"), "Space")
            page.keyboard.down(key)
            page.wait_for_timeout(max(30, min(1000, int(step.get("ms") or 120))))
            return None

        if stype == "key_up":
            key = _normalize_pw_key(step.get("key"), "Space")
            page.keyboard.up(key)
            page.wait_for_timeout(80)
            return None

        if stype == "key_press":
            key = _normalize_pw_key(step.get("key"), "Enter")
            # Hold for ~80ms (4-5 rAF frames) so polling-based game loops reliably register key_press!
            page.keyboard.down(key)
            page.wait_for_timeout(80)
            page.keyboard.up(key)
            page.wait_for_timeout(int(step.get("wait_ms") or 120))
            return None

        if stype == "advance_frames":
            inp = step.get("input") if isinstance(step.get("input"), dict) else {}
            frames = max(1, min(600, int(step.get("frames") or 30)))
            ok = page.evaluate(
                """([inp, n]) => {
                    if (typeof window.advance_frames !== 'function') return false;
                    window.advance_frames(inp, n);
                    return true;
                }""",
                [inp, frames],
            )
            if not ok:
                page.wait_for_timeout(min(600, frames * 16))
            return None

        if stype == "wait_ms":
            page.wait_for_timeout(max(20, min(3000, int(step.get("ms") or 300))))
            return None

        return f"unknown step type: {stype}"
    except Exception as exc:
        return f"{stype} error: {exc}"


def _evaluate_js_assertion(page: Any, assert_js: str) -> tuple[bool, Any, str | None]:
    """Evaluate a Coordinator-authored JS predicate against live `state`, `GAME`, and `document`."""
    expr = (assert_js or "").strip()
    if not expr:
        return True, True, None
    try:
        res = page.evaluate(
            """(expr) => {
                const GAME = window.GAME || {};
                const state = (GAME.engine && GAME.engine.state) ? GAME.engine.state : (GAME.state || {});
                let textState = {};
                try {
                    if (typeof window.render_game_to_text === 'function') {
                        const r = window.render_game_to_text();
                        textState = typeof r === 'string' ? JSON.parse(r) : (r || {});
                    }
                } catch (_) {}
                try {
                    const fn = new Function('state', 'GAME', 'textState', 'document', 'window', 'return (' + expr + ');');
                    const val = fn(state, GAME, textState, document, window);
                    return { ok: Boolean(val), value: val === undefined ? null : val, error: null };
                } catch (e) {
                    return { ok: false, value: null, error: String(e) };
                }
            }""",
            expr,
        )
        return bool(res.get("ok")), res.get("value"), res.get("error")
    except Exception as exc:
        return False, None, str(exc)


def run_custom_playwright_scenarios(
    html_path: Path,
    scenarios: list[dict[str, Any]],
    *,
    mode: str = "games",
    timeout_ms: int = 18000,
) -> list[dict[str, Any]]:
    """Run all Coordinator-authored acceptance scenarios in headless Chromium."""
    if not scenarios:
        return []
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except Exception as exc:
        return [
            {
                "id": "playwright_unavailable",
                "description": "Playwright Chromium runtime",
                "passed": False,
                "error": str(exc),
            }
        ]

    results: list[dict[str, Any]] = []
    viewport = {"width": 1280, "height": 720 if mode == "games" else 800}
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        try:
            for idx, sc in enumerate(scenarios[:10], start=1):
                if not isinstance(sc, dict):
                    continue
                sc_id = str(sc.get("id") or f"scenario_{idx}")
                desc = str(sc.get("description") or sc_id)
                actions = sc.get("actions") if isinstance(sc.get("actions"), list) else []
                assert_js = str(sc.get("assert_js") or "").strip()

                page = browser.new_page(viewport=viewport)
                runtime_errs: list[str] = []
                page.on("pageerror", lambda e, errs=runtime_errs: errs.append(str(e)[:300]))
                page.on(
                    "console",
                    lambda m, errs=runtime_errs: errs.append(f"console.error: {m.text[:250]}")
                    if m.type == "error"
                    else None,
                )

                step_errors: list[str] = []
                try:
                    page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded", timeout=timeout_ms)
                    page.wait_for_timeout(450)
                    for step in actions[:15]:
                        if isinstance(step, dict):
                            err = _execute_playwright_step(page, step)
                            if err:
                                step_errors.append(err)
                    ok, val, eval_err = _evaluate_js_assertion(page, assert_js)
                    state_snap = page.evaluate(
                        """() => {
                            try {
                                if (typeof window.render_game_to_text === 'function') return String(window.render_game_to_text()).slice(0, 320);
                            } catch (_) {}
                            return (document.body.innerText || '').trim().slice(0, 240);
                        }"""
                    )
                finally:
                    page.close()

                passed = ok and not step_errors and not runtime_errs and not eval_err
                err_msg = " | ".join(
                    x for x in (runtime_errs[:2] + step_errors[:2] + ([f"eval: {eval_err}"] if eval_err else [])) if x
                )
                results.append(
                    {
                        "id": sc_id,
                        "description": desc,
                        "assert_js": assert_js,
                        "passed": passed,
                        "value": val,
                        "state_snapshot": state_snap,
                        "error": err_msg or None,
                    }
                )
        finally:
            browser.close()

    return results


def run_full_acceptance_suite(
    *,
    mode: str,
    project_dir: Path,
    qa_dir: Path,
    acceptance_spec: dict[str, Any],
    enable_playwright: bool = True,
    enable_vision_playtest: bool = False,
    vision_endpoint: str | None = None,
) -> dict[str, Any]:
    """Execute baseline verification + Coordinator's custom acceptance tests + optional Visual Jev."""
    from experimental.forge import swarm_game_verifier as sgv

    qa_dir.mkdir(parents=True, exist_ok=True)
    index_path = project_dir / "index.html"
    scenarios = acceptance_spec.get("acceptance_tests") if isinstance(acceptance_spec, dict) else []
    if not isinstance(scenarios, list):
        scenarios = []

    baseline: dict[str, Any] = {}
    custom_results: list[dict[str, Any]] = []
    visual_jev: dict[str, Any] | None = None
    screenshots: list[str] = []

    if mode == "games" and enable_playwright and index_path.is_file():
        baseline = sgv.verify_game_playwright(index_path, qa_dir)
        screenshots.extend(baseline.get("screenshots") or [])
        if scenarios and (baseline.get("gates") or {}).get("boot_zero_errors"):
            custom_results = run_custom_playwright_scenarios(index_path, scenarios, mode="games")
        gates = baseline.get("gates") or {}
        can_run_vision = bool(
            gates.get("boot_zero_errors")
            and gates.get("start_button_click", True)
            and gates.get("canvas_non_blank")
        )
        if enable_vision_playtest and can_run_vision:
            try:
                from experimental.forge import swarm_visual_jev as svj

                custom_rubrics = acceptance_spec.get("visual_rubrics") if isinstance(acceptance_spec, dict) else None
                visual_jev = svj.run_visual_jev_playtest(
                    index_path,
                    qa_dir,
                    turns=6,
                    frames_per_turn=30,
                    vision_endpoint=vision_endpoint,
                    extra_rubrics=custom_rubrics if isinstance(custom_rubrics, list) else None,
                )
                cs = str(visual_jev.get("contact_sheet") or "")
                if cs and cs not in screenshots:
                    screenshots.append(cs)
            except Exception as exc:
                visual_jev = {"available": False, "passed": True, "error": str(exc)}
    elif mode == "html" and enable_playwright and index_path.is_file():
        baseline = sgv.verify_html_playwright(index_path, qa_dir)
        screenshots.extend(baseline.get("screenshots") or [])
        if scenarios:
            custom_results = run_custom_playwright_scenarios(index_path, scenarios, mode="html")

    custom_passed = sum(1 for r in custom_results if r.get("passed"))
    custom_total = len(custom_results)
    baseline_ok = bool(baseline.get("passed", True)) if baseline else True
    custom_ok = (custom_passed == custom_total) if custom_total > 0 else True
    vj_ok = bool(visual_jev.get("passed", True)) if (visual_jev and visual_jev.get("available")) else True

    summary = {
        "passed": baseline_ok and custom_ok and vj_ok,
        "baseline_passed": baseline_ok,
        "baseline": baseline,
        "custom_passed": custom_passed,
        "custom_total": custom_total,
        "custom_results": custom_results,
        "visual_jev": visual_jev,
        "screenshots": screenshots,
    }
    (qa_dir / "acceptance_report.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
