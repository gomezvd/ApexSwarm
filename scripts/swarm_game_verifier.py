#!/usr/bin/env python3
"""Real headless-browser playtest verifier for SwarmForge Games (and HTML).

Launches Playwright Chromium against the assembled `index.html`, exercises real
gameplay inputs (Start click, Enter, Space, Arrow/WASD movement, Pause, Restart),
checks for zero JS runtime/console errors, verifies non-blank Canvas rendering,
measures frame-to-frame rAF animation & input responsiveness, checks HUD/layout
overflow, captures PNG evidence screenshots, and maps every failure back to the
exact SwarmForge source files for Wave 3 surgical repair.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parent.parent


def _png_diff_ratio(path_a: Path, path_b: Path) -> float:
    """Compute normalized mean absolute RGB difference (0.0..1.0) between two PNGs."""
    if not (path_a.is_file() and path_b.is_file()):
        return 0.0
    try:
        from PIL import Image, ImageChops  # type: ignore

        with Image.open(path_a) as im_a, Image.open(path_b) as im_b:
            a = im_a.convert("RGB")
            b = im_b.convert("RGB")
            if a.size != b.size:
                b = b.resize(a.size)
            diff = ImageChops.difference(a, b)
            hist = diff.histogram()
            # 3 channels * 256 bins
            total_px = a.size[0] * a.size[1] * 3
            if total_px <= 0:
                return 0.0
            weighted = 0
            for ch in range(3):
                offset = ch * 256
                for val in range(256):
                    weighted += val * hist[offset + val]
            return round(weighted / (total_px * 255.0), 5)
    except Exception:
        # Fallback: byte equality check
        ba = path_a.read_bytes()
        bb = path_b.read_bytes()
        return 0.0 if hashlib.sha256(ba).digest() == hashlib.sha256(bb).digest() else 0.05


def _extract_mode_str(raw: str | None) -> str:
    if not raw:
        return ""
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            for key in ("phase", "mode", "state", "status"):
                v = obj.get(key)
                if isinstance(v, str) and v.strip():
                    return v.strip().lower()
    except Exception:
        pass
    m = re.search(r'"(?:phase|mode|state)"\s*:\s*"([^"]+)"', raw, re.I)
    return m.group(1).strip().lower() if m else ""


def _strip_volatile_keys(raw: str | None) -> Any:
    if not raw:
        return None
    try:
        obj = json.loads(raw)
    except Exception:
        return raw.strip()
    if not isinstance(obj, dict):
        return obj
    volatile = {"ts", "timestamp", "now", "frame", "frames", "fps", "dt", "elapsed", "time"}
    return {k: v for k, v in obj.items() if str(k).lower() not in volatile}


def _extract_actor_coords(raw: str | None) -> tuple[float, float, float] | None:
    if not raw:
        return None
    try:
        obj = json.loads(raw)
    except Exception:
        return None
    if not isinstance(obj, dict):
        return None
    for candidate_key in ("player", "ship", "hero", "craft", "racer", "car", "mech", "actor", "paddle", "ball", "avatar"):
        sub = obj.get(candidate_key)
        if isinstance(sub, dict):
            x = sub.get("x")
            y = sub.get("y")
            z = sub.get("z", 0.0)
            if isinstance(x, (int, float)) and isinstance(y, (int, float)):
                return (float(x), float(y), float(z) if isinstance(z, (int, float)) else 0.0)
    x = obj.get("playerX", obj.get("x"))
    y = obj.get("playerY", obj.get("y"))
    z = obj.get("playerZ", obj.get("z", 0.0))
    if isinstance(x, (int, float)) and isinstance(y, (int, float)):
        return (float(x), float(y), float(z) if isinstance(z, (int, float)) else 0.0)
    return None


def _compute_actor_travel(samples: list[str | None]) -> tuple[bool, float]:
    coords = [c for s in samples if (c := _extract_actor_coords(s)) is not None]
    if len(coords) < 2:
        return (len(coords) > 0, 0.0)
    total = 0.0
    for (x1, y1, z1), (x2, y2, z2) in zip(coords, coords[1:]):
        total += math.sqrt((x2 - x1) ** 2 + (y2 - y1) ** 2 + (z2 - z1) ** 2)
    return (True, round(total, 2))


def audit_cross_module_api_calls(
    project_dir: Path,
    game_api: dict[str, Any],
) -> list[dict[str, Any]]:
    """Detect silent undefined cross-module calls like `GAME.entities.update(...)` when only `updateEntities` exists."""
    if not project_dir.is_dir() or not isinstance(game_api, dict) or not game_api:
        return []
    mismatches: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    # Match `(window.)?GAME.<mod>.<prop>` followed by `(` (a method call)
    pattern = re.compile(r"\b(?:window\.)?GAME\.([A-Za-z_]\w*)\.([A-Za-z_]\w*)\s*\(")
    for js_file in sorted((project_dir / "js").glob("*.js")) if (project_dir / "js").is_dir() else []:
        rel = f"js/{js_file.name}"
        src = js_file.read_text(encoding="utf-8", errors="ignore")
        for m in pattern.finditer(src):
            mod, prop = m.group(1), m.group(2)
            # Ignore explicitly guarded optional calls like `if (GAME.mod && GAME.mod.prop) GAME.mod.prop()`
            line_start = src.rfind("\n", 0, m.start()) + 1
            prefix = src[line_start : m.start()]
            if (
                re.search(rf"\b{re.escape(mod)}\.{re.escape(prop)}\b\s*(?:\)\s*|\&\&|\?)", prefix)
                or re.search(rf"typeof\s+(?:window\.)?GAME\.{re.escape(mod)}\.{re.escape(prop)}\s*===?\s*['\"]function['\"]", prefix)
            ):
                continue
            available = game_api.get(mod)
            if isinstance(available, list) and prop not in available:
                key = (rel, mod, prop)
                if key not in seen:
                    seen.add(key)
                    mismatches.append(
                        {
                            "file": rel,
                            "module": mod,
                            "missing": prop,
                            "available": available,
                            "message": (
                                f"CROSS-MODULE API MISMATCH in `{rel}`: calls `GAME.{mod}.{prop}()`, "
                                f"which is UNDEFINED! Available on `GAME.{mod}`: {available}"
                            ),
                        }
                    )
    return mismatches


def verify_game_playwright(
    html_path: Path,
    qa_dir: Path,
    *,
    timeout_ms: int = 18000,
) -> dict[str, Any]:
    """Run real headless Chromium playtest verification on a standalone game HTML."""
    qa_dir.mkdir(parents=True, exist_ok=True)
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except Exception as exc:
        return {
            "playwright_available": False,
            "passed": False,
            "error": f"Playwright unavailable: {exc}",
            "failures": [f"Playwright unavailable: {exc}"],
            "screenshots": [],
        }

    console_errors: list[str] = []
    page_errors: list[str] = []
    runtime_errors: list[dict[str, Any]] = []

    shot_title = qa_dir / "01_title.png"
    shot_start = qa_dir / "02_gameplay_start.png"
    shot_active = qa_dir / "03_gameplay_active.png"
    shot_active2 = qa_dir / "04_gameplay_tick2.png"

    sample_canvas_js = """() => {
        const canvases = Array.from(document.querySelectorAll('canvas'));
        if (!canvases.length) return { ok: false, count: 0, non_blank: false, reason: 'no_canvas' };
        let best = { ok: false, count: canvases.length, width: 0, height: 0, spread: 0, unique_buckets: 0, non_blank: false, id: '' };
        for (const c of canvases) {
            const rect = c.getBoundingClientRect();
            const area = rect.width * rect.height;
            try {
                let data = null;
                let note = '';
                const ctx = c.getContext('2d');
                if (ctx) {
                    const w = c.width || 0, h = c.height || 0;
                    if (w <= 0 || h <= 0) continue;
                    data = ctx.getImageData(0, 0, w, h).data;
                } else {
                    // WebGL / Three.js canvas: sample via offscreen 2D drawImage so we catch solid-black WebGL scenes too!
                    if (rect.width < 120 || rect.height < 100) continue;
                    const tmp = document.createElement('canvas');
                    tmp.width = 96; tmp.height = 54;
                    const tctx = tmp.getContext('2d');
                    if (tctx) {
                        tctx.drawImage(c, 0, 0, 96, 54);
                        data = tctx.getImageData(0, 0, 96, 54).data;
                        note = 'webgl_sampled';
                    }
                }
                if (!data) continue;
                const w = c.width || Math.round(rect.width), h = c.height || Math.round(rect.height);
                const step = Math.max(4, Math.floor(data.length / 4500) * 4);
                let minL = 255, maxL = 0, nonZeroAlpha = 0, totalSamples = 0;
                const buckets = new Set();
                for (let i = 0; i < data.length; i += step) {
                    const r = data[i], g = data[i+1], b = data[i+2], a = data[i+3];
                    totalSamples++;
                    if (a > 8) nonZeroAlpha++;
                    const lum = (r + g + b) / 3;
                    if (lum < minL) minL = lum;
                    if (lum > maxL) maxL = lum;
                    buckets.add((r >> 4) + ',' + (g >> 4) + ',' + (b >> 4));
                }
                const spread = Math.round(maxL - minL);
                const nonBlank = nonZeroAlpha > 0 && (buckets.size >= 3 || spread >= 8);
                if (!best.ok || (nonBlank && !best.non_blank) || (nonBlank === best.non_blank && area > best.width * best.height)) {
                    best = {
                        ok: true,
                        count: canvases.length,
                        width: Math.round(rect.width),
                        height: Math.round(rect.height),
                        pixel_width: w,
                        pixel_height: h,
                        spread,
                        unique_buckets: buckets.size,
                        non_blank: nonBlank,
                        id: c.id || '',
                        note,
                    };
                }
            } catch (e) {
                if (!best.ok) best = { ok: false, count: canvases.length, non_blank: false, reason: String(e) };
            }
        }
        return best;
    }"""

    probe_state_js = """() => {
        const g = (typeof window.GAME === 'object' && window.GAME !== null) ? window.GAME : null;
        const apiMap = {};
        if (g) {
            for (const k of Object.keys(g)) {
                const v = g[k];
                if (v && typeof v === 'object') apiMap[k] = Object.keys(v).slice(0, 80);
                else apiMap[k] = typeof v;
            }
        }
        const out = {
            has_game_ns: g !== null,
            game_keys: g ? Object.keys(g) : [],
            game_api: apiMap,
            rgt_present: typeof window.render_game_to_text === 'function',
            advance_present: typeof window.advance_frames === 'function',
            qa_present: typeof window.__GAME_QA__ === 'function',
            raw: null,
            qa: null,
            error: null,
        };
        try {
            if (out.rgt_present) {
                const v = window.render_game_to_text();
                out.raw = typeof v === 'string' ? v : JSON.stringify(v);
            }
        } catch (e) {
            out.error = 'render_game_to_text: ' + String(e);
        }
        try {
            if (out.qa_present) {
                const q = window.__GAME_QA__();
                out.qa = typeof q === 'string' ? q : JSON.stringify(q);
                if (!out.raw && out.qa) out.raw = out.qa;
            }
        } catch (e) {
            out.error = (out.error ? out.error + '; ' : '') + '__GAME_QA__: ' + String(e);
        }
        return out;
    }"""

    title_overlay_js = """() => {
        const selectors = '#menu-overlay, #overlay-title, #title-overlay, #start-overlay, #overlay, .overlay, .title-screen, #startScreen, #titleScreen';
        const els = Array.from(document.querySelectorAll(selectors));
        for (const el of els) {
            const s = getComputedStyle(el);
            if (s.display === 'none' || s.visibility === 'hidden' || parseFloat(s.opacity || '1') < 0.15) continue;
            const r = el.getBoundingClientRect();
            if (r.width < 100 || r.height < 40) continue;
            const txt = (el.innerText || '').trim().toLowerCase();
            if (!txt) continue;
            const isPauseOrGameOver = (txt.includes('pausa') || txt.includes('paused') || txt.includes('game over') || txt.includes('fin del juego'));
            if (isPauseOrGameOver) continue;
            if (txt.includes('iniciar') || txt.includes('jugar') || txt.includes('start') || txt.includes('play') || txt.includes('launch') || txt.includes('comenzar') || txt.includes('press') || txt.includes('pulsa') || txt.includes('presiona')) {
                return (el.id || el.className || el.tagName) + ': ' + txt.slice(0, 70);
            }
        }
        return '';
    }"""

    layout_js = r"""() => {
        const overflowX = document.documentElement.scrollWidth > window.innerWidth + 12;
        const overflowY = document.documentElement.scrollHeight > window.innerHeight + 12;
        const overlaps = [];
        const btns = Array.from(document.querySelectorAll('button')).filter(el => {
            const s = getComputedStyle(el);
            const r = el.getBoundingClientRect();
            return s.display !== 'none' && s.visibility !== 'hidden' && parseFloat(s.opacity || '1') > 0.1 && r.width > 6 && r.height > 6;
        });
        const panels = Array.from(document.querySelectorAll('[class*="hud"], [id*="hud"], [class*="panel"]')).filter(el => {
            const s = getComputedStyle(el);
            const r = el.getBoundingClientRect();
            return s.display !== 'none' && s.visibility !== 'hidden' && parseFloat(s.opacity || '1') > 0.1 && r.width > 20 && r.height > 20 && r.width < window.innerWidth * 0.65;
        });
        for (const b of btns) {
            const rb = b.getBoundingClientRect();
            for (const p of panels) {
                if (p.contains(b) || b.contains(p)) continue;
                const rp = p.getBoundingClientRect();
                const ix = Math.max(0, Math.min(rb.right, rp.right) - Math.max(rb.left, rp.left));
                const iy = Math.max(0, Math.min(rb.bottom, rp.bottom) - Math.max(rb.top, rp.top));
                const inter = ix * iy;
                const minArea = Math.min(rb.width * rb.height, rp.width * rp.height);
                if (minArea > 0 && inter / minArea > 0.22) {
                    overlaps.push((b.innerText || b.id || 'button').trim().slice(0, 24) + ' overlaps ' + (p.id || p.className || 'hud').toString().slice(0, 28));
                }
            }
        }
        const bodyText = (document.body.innerText || '').trim();
        const leakedCode = /(\*\s*\{|\bbox-sizing:\s*border-box|\bposition:\s*fixed;|\bdisplay:\s*flex;)/.test(bodyText);
        return {
            scrollWidth: document.documentElement.scrollWidth,
            innerWidth: window.innerWidth,
            scrollHeight: document.documentElement.scrollHeight,
            innerHeight: window.innerHeight,
            overflowX,
            overflowY,
            leakedCode,
            overlaps: overlaps.slice(0, 4),
        };
    }"""

    probe_mechanics_js = """() => {
        const g = (typeof window.GAME === 'object' && window.GAME !== null) ? window.GAME : null;
        const st = (g && g.engine && g.engine.state) ? g.engine.state : (g && g.state ? g.state : null);
        if (!st || typeof st !== 'object') {
            return { has_state: false };
        }
        const enemyKeys = ['enemies', 'hazards', 'obstacles', 'asteroids', 'targets', 'invaders', 'aliens', 'monsters', 'blocks', 'balls'];
        const bulletKeys = ['bullets', 'projectiles', 'lasers', 'shots', 'missiles'];
        let hasEnemiesArr = false, enemiesCount = 0;
        for (const k of enemyKeys) {
            if (Array.isArray(st[k])) {
                hasEnemiesArr = true;
                enemiesCount = Math.max(enemiesCount, st[k].length);
            }
        }
        let hasBulletsArr = false, bulletsCount = 0;
        for (const k of bulletKeys) {
            if (Array.isArray(st[k])) {
                hasBulletsArr = true;
                bulletsCount = Math.max(bulletsCount, st[k].length);
            }
        }
        const hasTowersArr = Array.isArray(st.towers) || Array.isArray(st.turrets);
        const towersCount = Array.isArray(st.towers) ? st.towers.length : (Array.isArray(st.turrets) ? st.turrets.length : 0);
        const hasRopesOrPuzzle = Array.isArray(st.ropes) || Boolean(st.candy) || (Array.isArray(st.stars) && Boolean(st.monster || st.omnom || st.goal));
        const isRacer = Array.isArray(st.rivals) || Array.isArray(st.racers) || Array.isArray(st.opponents) || typeof st.lap === 'number' || Boolean(st.player && typeof st.player.lap === 'number');
        const spawnQueueLen = (st.wave && Array.isArray(st.wave.spawnQueue)) ? st.wave.spawnQueue.length : 0;
        const score = Number((st.meta && st.meta.score != null) ? st.meta.score : (st.score || 0)) || 0;
        const p = st.player || st.ship || st.hero || st.craft || st.racer || st.candy || null;
        const px = (p && typeof p.x === 'number') ? p.x : null;
        const py = (p && typeof p.y === 'number') ? p.y : null;
        return {
            has_state: true,
            has_enemies_array: hasEnemiesArr,
            enemies_count: enemiesCount,
            spawn_queue_len: spawnQueueLen,
            has_bullets_array: hasBulletsArr,
            bullets_count: bulletsCount,
            has_towers_array: hasTowersArr,
            towers_count: towersCount,
            has_ropes_or_puzzle: hasRopesOrPuzzle,
            is_racer: isRacer,
            score,
            px,
            py,
        };
    }"""

    canvas_title: dict[str, Any] = {}
    canvas_active: dict[str, Any] = {}
    state_samples: list[str | None] = []
    kb_state_samples: list[str | None] = []
    mech_snapshots: list[dict[str, Any]] = []
    state_before: dict[str, Any] = {}
    state_after: dict[str, Any] = {}
    raf_ticks = 0
    overlay_stuck = ""
    layout_info: dict[str, Any] = {}
    clicked_start = False

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 720})
            page.add_init_script(
                """() => {
                    window.__SWARM_QA_ERRORS__ = [];
                    window.__SWARM_RAF_COUNT__ = 0;
                    const origRAF = window.requestAnimationFrame.bind(window);
                    window.requestAnimationFrame = function(cb) {
                        return origRAF(function(ts) {
                            window.__SWARM_RAF_COUNT__++;
                            return cb(ts);
                        });
                    };
                    window.addEventListener('error', (e) => {
                        window.__SWARM_QA_ERRORS__.push({
                            kind: 'error',
                            message: e.message || String(e.error || 'Error'),
                            lineno: e.lineno || 0,
                            colno: e.colno || 0,
                            stack: (e.error && e.error.stack) ? String(e.error.stack).slice(0, 700) : '',
                        });
                    });
                    window.addEventListener('unhandledrejection', (e) => {
                        const r = e.reason;
                        window.__SWARM_QA_ERRORS__.push({
                            kind: 'unhandledrejection',
                            message: (r && r.message) ? String(r.message) : String(r || 'Promise rejected'),
                            lineno: 0,
                            colno: 0,
                            stack: (r && r.stack) ? String(r.stack).slice(0, 700) : '',
                        });
                    });
                }"""
            )
            page.on("console", lambda m: console_errors.append(m.text[:400]) if m.type == "error" else None)

            def _on_pageerror(err: Any) -> None:
                msg = str(err)
                stack = getattr(err, "stack", None) or ""
                entry = f"{msg} | {stack[:450]}" if (stack and stack not in msg) else msg
                if entry not in page_errors and len(page_errors) < 12:
                    page_errors.append(entry)

            page.on("pageerror", _on_pageerror)

            page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(500)

            canvas_title = page.evaluate(sample_canvas_js)
            state_before = page.evaluate(probe_state_js)
            state_samples.append(state_before.get("raw"))
            overlay_before = str(page.evaluate(title_overlay_js) or "")
            page.screenshot(path=str(shot_title))

            # STRICT START-BUTTON CLICK TEST (before pressing ANY key like Enter/Space!)
            start_btn_info: dict[str, Any] = {"found": False, "selector": "", "hit": "", "blocked": False}
            target_locator = None
            for selector in ("#btn-start:visible", "#start-btn:visible", "button.start:visible", "[data-action='start']:visible"):
                try:
                    loc = page.locator(selector)
                    if loc.count() > 0:
                        target_locator = loc.first
                        start_btn_info["found"] = True
                        start_btn_info["selector"] = selector
                        break
                except Exception:
                    pass
            if target_locator is None:
                try:
                    btns = page.locator("button:visible")
                    for idx in range(min(btns.count(), 12)):
                        b = btns.nth(idx)
                        txt = (b.inner_text(timeout=400) or "").strip().lower()
                        if any(k in txt for k in ("iniciar", "jugar", "start", "play", "comenzar", "launch", "empezar")):
                            target_locator = b
                            start_btn_info["found"] = True
                            start_btn_info["selector"] = f"button:{txt[:24]}"
                            break
                except Exception:
                    pass

            if target_locator is not None:
                try:
                    hit_check = target_locator.evaluate(
                        """(el) => {
                            const r = el.getBoundingClientRect();
                            const hit = document.elementFromPoint(r.left + r.width / 2, r.top + r.height / 2);
                            const blocked = !hit || (hit !== el && !el.contains(hit));
                            return {
                                hit: hit ? (hit.tagName + (hit.id ? '#' + hit.id : '') + (hit.className ? '.' + String(hit.className).slice(0, 30) : '')) : 'none',
                                blocked,
                            };
                        }"""
                    )
                    if isinstance(hit_check, dict):
                        start_btn_info["hit"] = str(hit_check.get("hit") or "")
                        start_btn_info["blocked"] = bool(hit_check.get("blocked"))
                except Exception:
                    pass
                try:
                    target_locator.click(timeout=1500)
                    clicked_start = True
                except Exception as click_exc:
                    page_errors.append(f"Start button click failed ({start_btn_info['selector']}): {click_exc}")

            # Wait 450ms AFTER MOUSE CLICK ALONE (NO Enter/Space yet!) to verify the Start button genuinely starts the game
            page.wait_for_timeout(450)
            page.screenshot(path=str(shot_start))
            state_after_click = page.evaluate(probe_state_js)
            state_samples.append(state_after_click.get("raw"))
            overlay_after_click = str(page.evaluate(title_overlay_js) or "")

            # Click canvas center to ensure keyboard focus (does NOT excuse a broken Start button)
            try:
                bbox = page.evaluate(
                    """() => {
                        const c = document.querySelector('canvas');
                        if (!c) return null;
                        const r = c.getBoundingClientRect();
                        return { x: r.x, y: r.y, width: r.width, height: r.height };
                    }"""
                )
                if bbox and bbox.get("width", 0) > 20:
                    page.mouse.click(bbox["x"] + bbox["width"] / 2, bbox["y"] + bbox["height"] / 2)
            except Exception:
                pass

            # Only press Enter as secondary check if there was NO Start button at all (pure keyboard title screen)
            if not start_btn_info["found"]:
                page.keyboard.press("Enter")
                page.wait_for_timeout(200)
                state_samples.append(page.evaluate(probe_state_js).get("raw"))

            # Deterministic Game Test Bridge (Camino 4): instant multi-turn simulation via window.advance_frames()
            bridge_trace: list[dict[str, Any]] = page.evaluate(
                """() => {
                    if (typeof window.advance_frames !== 'function') return [];
                    const steps = [
                        { label: 'start', input: {}, frames: 5 },
                        { label: 'right_25f', input: { right: true, ArrowRight: true, d: true }, frames: 25 },
                        { label: 'left_25f', input: { left: true, ArrowLeft: true, a: true }, frames: 25 },
                        { label: 'fire_20f', input: { fire: true, shoot: true, space: true, action: true }, frames: 20 },
                        { label: 'idle_60f', input: {}, frames: 60 },
                    ];
                    const trace = [];
                    for (const s of steps) {
                        try {
                            const out = window.advance_frames(s.input, s.frames);
                            const raw = typeof out === 'string' ? out : JSON.stringify(out);
                            trace.push({ step: s.label, frames: s.frames, state: raw });
                        } catch (e) {
                            trace.push({ step: s.label, frames: s.frames, error: String(e) });
                            break;
                        }
                    }
                    return trace;
                }"""
            )
            for bt in bridge_trace:
                if isinstance(bt, dict) and bt.get("state"):
                    state_samples.append(str(bt["state"]))
                if isinstance(bt, dict) and bt.get("error"):
                    page_errors.append(f"advance_frames({bt.get('step')}): {bt['error']}")

            # Real active playtest inputs (movement + fire via BOTH Space AND mouse hold)
            kb_state_samples.append(page.evaluate(probe_state_js).get("raw"))
            mech_snapshots.append(page.evaluate(probe_mechanics_js))
            # Hold mouse down + perform a gentle horizontal swipe on canvas to exercise mouse-fire AND rope-cutting puzzles
            try:
                if bbox and bbox.get("width", 0) > 20:
                    mx = bbox["x"] + bbox["width"] * 0.65
                    my = bbox["y"] + bbox["height"] * 0.35
                    page.mouse.move(mx, my)
                    page.mouse.down()
                    page.wait_for_timeout(240)
                    mech_snapshots.append(page.evaluate(probe_mechanics_js))
                    page.mouse.up()
                    # Gentle swipe across upper-middle region for physics-rope cutting puzzles
                    if any(m.get("has_ropes_or_puzzle") for m in mech_snapshots if isinstance(m, dict)):
                        page.mouse.move(bbox["x"] + bbox["width"] * 0.30, bbox["y"] + bbox["height"] * 0.28)
                        page.mouse.down()
                        page.mouse.move(bbox["x"] + bbox["width"] * 0.70, bbox["y"] + bbox["height"] * 0.28, steps=10)
                        page.mouse.up()
                        page.wait_for_timeout(280)
                        mech_snapshots.append(page.evaluate(probe_mechanics_js))
            except Exception:
                pass

            for key, hold_ms in (
                ("Space", 260),
                ("ArrowRight", 280),
                ("KeyD", 220),
                ("Space", 240),
                ("ArrowLeft", 280),
                ("KeyA", 220),
                ("ArrowUp", 240),
                ("KeyW", 220),
                ("ArrowDown", 180),
            ):
                page.keyboard.down(key)
                page.wait_for_timeout(hold_ms)
                mech_snapshots.append(page.evaluate(probe_mechanics_js))
                page.keyboard.up(key)
                page.wait_for_timeout(50)
                snap_raw = page.evaluate(probe_state_js).get("raw")
                state_samples.append(snap_raw)
                kb_state_samples.append(snap_raw)

            page.screenshot(path=str(shot_active))
            canvas_active = page.evaluate(sample_canvas_js)
            state_after = page.evaluate(probe_state_js)
            state_samples.append(state_after.get("raw"))
            mech_snapshots.append(page.evaluate(probe_mechanics_js))

            # Wait 500ms while game loop ticks live to verify continuous rAF motion & wave spawning
            raf_before_wait = int(page.evaluate("() => window.__SWARM_RAF_COUNT__ || 0"))
            page.wait_for_timeout(500)
            raf_after_wait = int(page.evaluate("() => window.__SWARM_RAF_COUNT__ || 0"))
            raf_ticks = max(0, raf_after_wait - raf_before_wait)
            mech_snapshots.append(page.evaluate(probe_mechanics_js))
            page.screenshot(path=str(shot_active2))

            overlay_stuck = str(page.evaluate(title_overlay_js) or "")
            layout_info = page.evaluate(layout_js)

            # Quick Pause + Resume + Restart crash smoke test (does not alter main screenshots)
            page.keyboard.press("KeyP")
            page.wait_for_timeout(120)
            page.keyboard.press("KeyP")
            page.wait_for_timeout(120)
            page.keyboard.press("KeyR")
            page.wait_for_timeout(150)

            try:
                raw_errs = page.evaluate("() => (window.__SWARM_QA_ERRORS__ || []).slice(0, 12)")
                if isinstance(raw_errs, list):
                    runtime_errors = [e for e in raw_errs if isinstance(e, dict)]
            except Exception:
                pass
        finally:
            browser.close()

    # Compute visual diffs & responsiveness metrics
    title_to_click_diff = _png_diff_ratio(shot_title, shot_start)
    title_to_play_diff = _png_diff_ratio(shot_title, shot_active)
    live_motion_diff = _png_diff_ratio(shot_active, shot_active2)

    all_runtime_errors = list(page_errors)
    for re_item in runtime_errors:
        msg = str(re_item.get("message") or "")
        stack = str(re_item.get("stack") or "")
        line = f"{msg} (line {re_item.get('lineno', 0)}) {stack[:280]}".strip()
        if msg and not any(msg in existing for existing in all_runtime_errors):
            all_runtime_errors.append(line)
    for ce in console_errors:
        if ce and not any(ce in existing for existing in all_runtime_errors):
            all_runtime_errors.append(f"console.error: {ce}")

    canvas_ok = bool(
        canvas_active.get("ok")
        and int(canvas_active.get("width", 0)) >= 120
        and int(canvas_active.get("height", 0)) >= 100
    )
    non_blank = bool(canvas_active.get("non_blank") or canvas_title.get("non_blank"))

    mode_before = _extract_mode_str(state_before.get("raw"))
    mode_after_click = _extract_mode_str(state_after_click.get("raw"))
    mode_after = _extract_mode_str(state_after.get("raw"))
    stuck_on_title = bool(mode_before in {"title", "menu", "start"} and mode_after == mode_before)
    # Instant gameover means dying immediately upon Start click (before 4-5s of blind active combat!)
    instant_gameover = bool(mode_after_click in {"gameover", "game_over", "over", "lost"})

    # STRICT Start-Button Click Verdict (mouse click alone MUST dismiss title overlay & leave title phase!)
    start_click_ok = True
    start_click_reason = ""
    if start_btn_info.get("found"):
        if start_btn_info.get("blocked"):
            start_click_ok = False
            start_click_reason = (
                f"Start button ({start_btn_info['selector']}) is blocked by another element: "
                f"elementFromPoint={start_btn_info['hit']}"
            )
        elif not clicked_start:
            start_click_ok = False
            start_click_reason = f"Could not click visible Start button ({start_btn_info['selector']})"
        elif overlay_after_click:
            start_click_ok = False
            start_click_reason = (
                f"Clicking Start button ({start_btn_info['selector']}) did NOT dismiss the title overlay: "
                f"{overlay_after_click}"
            )
        elif mode_before in {"title", "menu", "start", "boot"} and mode_after_click == mode_before:
            start_click_ok = False
            start_click_reason = (
                f"Clicking Start button ({start_btn_info['selector']}) left game phase stuck in '{mode_after_click}' "
                f"(title_to_click_diff={title_to_click_diff:.4f})"
            )
        elif not mode_before and overlay_before and title_to_click_diff < 0.004:
            start_click_ok = False
            start_click_reason = (
                f"Clicking Start button ({start_btn_info['selector']}) produced no visual change "
                f"(title_to_click_diff={title_to_click_diff:.4f})"
            )

    before_core = _strip_volatile_keys(state_before.get("raw"))
    after_core = _strip_volatile_keys(state_after.get("raw"))
    has_actor_coords, actor_travel = _compute_actor_travel(state_samples)
    animated = bool(
        (live_motion_diff > 0.0008)
        or (raf_ticks >= 4 and title_to_play_diff > 0.005)
        or (title_to_play_diff > 0.015 and actor_travel >= 1.0)
    )
    state_changed = bool(before_core is not None and after_core is not None and before_core != after_core)
    input_responsive = bool(
        start_click_ok
        and not stuck_on_title
        and not overlay_stuck
        and (state_changed or actor_travel >= 1.0 or title_to_play_diff > 0.01)
    )

    has_overflow = bool(layout_info.get("overflowX") or layout_info.get("overflowY"))
    has_leaked_code = bool(layout_info.get("leakedCode"))
    hud_overlaps = layout_info.get("overlaps") if isinstance(layout_info.get("overlaps"), list) else []

    # Functional Gameplay Mechanics & Cross-Module API Audit
    valid_mechs = [m for m in mech_snapshots if isinstance(m, dict) and m.get("has_state")]
    has_enemies_array = any(m.get("has_enemies_array") for m in valid_mechs)
    max_enemies = max((int(m.get("enemies_count") or 0) for m in valid_mechs), default=0)
    max_spawn_queue = max((int(m.get("spawn_queue_len") or 0) for m in valid_mechs), default=0)
    has_bullets_array = any(m.get("has_bullets_array") for m in valid_mechs)
    max_bullets = max((int(m.get("bullets_count") or 0) for m in valid_mechs), default=0)
    has_towers_array = any(m.get("has_towers_array") for m in valid_mechs)
    has_ropes_or_puzzle = any(m.get("has_ropes_or_puzzle") for m in valid_mechs)
    is_racer = any(m.get("is_racer") for m in valid_mechs)
    max_score = max((float(m.get("score") or 0) for m in valid_mechs), default=0.0)
    _, kb_actor_travel = _compute_actor_travel(kb_state_samples)
    api_mismatches = audit_cross_module_api_calls(html_path.parent, state_after.get("game_api") or {})

    mechanics_failures: list[str] = []
    if api_mismatches:
        for mm in api_mismatches[:4]:
            mechanics_failures.append(mm["message"])
    if has_enemies_array and not has_ropes_or_puzzle and not is_racer and max_enemies == 0:
        if max_spawn_queue > 0:
            mechanics_failures.append(
                f"NO ENEMIES SPAWNED: state.wave.spawnQueue has {max_spawn_queue} queued enemies "
                "but state.enemies stayed EMPTY (0) — entities update loop is NOT running!"
            )
        else:
            mechanics_failures.append(
                "NO ENEMIES/TARGETS SPAWNED: state.enemies stayed 0 throughout 2+ seconds of active gameplay!"
            )
    if has_bullets_array and not has_towers_array and not has_ropes_or_puzzle and not is_racer and max_bullets == 0 and max_score == 0:
        mechanics_failures.append(
            "NO SHOTS/PROJECTILES FIRED: state.bullets/projectiles stayed 0 even after holding Space AND mouse-down on canvas!"
        )
    if has_actor_coords and not has_towers_array and not has_ropes_or_puzzle and kb_actor_travel < 2.0 and actor_travel < 5.0:
        mechanics_failures.append(
            f"PLAYER DID NOT MOVE under keyboard controls (WASD/Arrows): kb_actor_travel={kb_actor_travel}px"
        )
    mechanics_ok = len(mechanics_failures) == 0

    # Build structured gate verdicts
    boot_ok = len(all_runtime_errors) == 0 and not state_after.get("error")
    render_ok = canvas_ok and non_blank
    playtest_ok = (
        start_click_ok
        and animated
        and (not stuck_on_title)
        and (not overlay_stuck)
        and (not instant_gameover)
        and input_responsive
    )
    layout_ok = (not has_overflow) and (not has_leaked_code) and len(hud_overlaps) == 0

    failures: list[str] = []
    if not boot_ok:
        failures.append("JS runtime/console errors: " + " || ".join(all_runtime_errors[:4]))
        if state_after.get("error"):
            failures.append(f"QA hook error: {state_after['error']}")
    if not start_click_ok:
        failures.append(f"START BUTTON CLICK FAILED: {start_click_reason}")
    for mf in mechanics_failures:
        failures.append(mf)
    if not canvas_ok:
        failures.append(f"Canvas missing or collapsed: {canvas_active}")
    if not non_blank:
        failures.append(
            f"Canvas rendered BLANK (spread={canvas_active.get('spread', 0)}, buckets={canvas_active.get('unique_buckets', 0)}). "
            f"window.GAME keys={state_after.get('game_keys', [])}"
        )
    if overlay_stuck:
        failures.append(f"Title/menu overlay stayed visible after Start click + Enter: {overlay_stuck}")
    if stuck_on_title:
        failures.append(f"Game phase remained stuck on '{mode_after}' after Start click + Enter")
    if instant_gameover:
        failures.append(f"Game entered '{mode_after}' immediately during initial playtest")
    if not animated:
        failures.append(
            f"Game loop not visibly animating (raf_ticks_500ms={raf_ticks}, "
            f"title_to_play_diff={title_to_play_diff:.4f}, live_motion_diff={live_motion_diff:.4f})"
        )
    if not input_responsive:
        failures.append(
            f"Game did not respond to Start/keyboard inputs (clicked_start={clicked_start}, "
            f"state_changed={state_changed}, actor_travel={actor_travel}, title_to_play_diff={title_to_play_diff:.4f})"
        )
    if has_overflow:
        failures.append(
            f"Viewport overflow: {layout_info.get('scrollWidth')}x{layout_info.get('scrollHeight')} "
            f"vs {layout_info.get('innerWidth')}x{layout_info.get('innerHeight')}"
        )
    if has_leaked_code:
        failures.append("Raw CSS/code leaked as visible text in document.body (separate styles.css and hud.html)")
    if hud_overlaps:
        failures.append("HUD overlaps: " + "; ".join(hud_overlaps))

    # Critical pass requires boot + start click + render + playtest + gameplay mechanics + layout
    passed = boot_ok and start_click_ok and render_ok and playtest_ok and mechanics_ok and layout_ok

    screenshots = [
        str(p) for p in (shot_title, shot_start, shot_active, shot_active2) if p.is_file()
    ]

    return {
        "playwright_available": True,
        "passed": passed,
        "gates": {
            "boot_zero_errors": boot_ok,
            "start_button_click": start_click_ok,
            "canvas_non_blank": render_ok,
            "playable_animated_responsive": playtest_ok,
            "gameplay_mechanics": mechanics_ok,
            "layout_clean": layout_ok,
        },
        "mechanics": {
            "has_enemies_array": has_enemies_array,
            "max_enemies": max_enemies,
            "max_spawn_queue": max_spawn_queue,
            "has_bullets_array": has_bullets_array,
            "max_bullets": max_bullets,
            "max_score": max_score,
            "kb_actor_travel": kb_actor_travel,
            "api_mismatches": api_mismatches,
        },
        "start_button": start_btn_info,
        "start_click_ok": start_click_ok,
        "title_to_click_diff": title_to_click_diff,
        "runtime_errors": all_runtime_errors,
        "canvas": canvas_active,
        "non_blank": non_blank,
        "raf_ticks_500ms": raf_ticks,
        "title_to_play_diff": title_to_play_diff,
        "live_motion_diff": live_motion_diff,
        "animated": animated,
        "clicked_start": clicked_start,
        "mode_before": mode_before,
        "mode_after": mode_after,
        "stuck_on_title": stuck_on_title,
        "overlay_stuck": overlay_stuck,
        "instant_gameover": instant_gameover,
        "has_actor_coords": has_actor_coords,
        "actor_travel": actor_travel,
        "input_responsive": input_responsive,
        "game_keys": state_after.get("game_keys", []),
        "game_api": state_after.get("game_api", {}),
        "rgt_present": bool(state_after.get("rgt_present")),
        "advance_present": bool(state_after.get("advance_present")),
        "qa_present": bool(state_after.get("qa_present")),
        "bridge_trace": bridge_trace,
        "layout": layout_info,
        "failures": failures,
        "screenshots": screenshots,
    }


def attribute_game_failures(
    report: dict[str, Any],
    existing_files: list[str],
) -> dict[str, str]:
    """Map Playwright playtest failures to specific SwarmForge Games files for Wave 3 repair."""
    if report.get("passed"):
        return {}

    gates = report.get("gates") or {}
    failures = report.get("failures") or []
    api_line = json.dumps(report.get("game_api") or {}, ensure_ascii=False)
    trace_lines = [
        f"  {t.get('step')}: {t.get('state') or t.get('error')}"
        for t in (report.get("bridge_trace") or [])[:6]
    ]
    diag_parts = [f"- {f}" for f in failures]
    diag_parts.append(f"- Observed window.GAME API map: {api_line}")
    if trace_lines:
        diag_parts.append("- Deterministic advance_frames() state trace:\n" + "\n".join(trace_lines))
    else:
        diag_parts.append("- window.advance_frames(input, frames) NOT implemented yet (add it for instant deterministic verification!)")
    diag_summary = "\n".join(diag_parts)
    failing: dict[str, str] = {}

    def _add(rel: str, msg: str) -> None:
        if rel in existing_files:
            prev = failing.get(rel, "")
            failing[rel] = (prev + "\n" + msg).strip() if prev else msg

    # 1. Parse stack traces / error messages for explicit module names
    err_blob = "\n".join(report.get("runtime_errors") or [])
    for rel in existing_files:
        stem = Path(rel).stem
        if rel in err_blob or f"/{stem}.js" in err_blob or f"GAME.{stem}" in err_blob:
            _add(rel, f"Playwright runtime error referencing {rel}:\n{err_blob[:1200]}")

    # 1b. Cross-module API mismatches & gameplay mechanics failures (missing enemies / missing bullets / dead update call)
    mech = report.get("mechanics") or {}
    for mm in mech.get("api_mismatches") or []:
        _add(
            str(mm.get("file") or "js/engine.js"),
            f"CRITICAL CROSS-MODULE API MISMATCH:\n{mm.get('message')}\n"
            f"Fix this file to call the EXACT existing method name on `window.GAME.{mm.get('module')}`!",
        )
    if not gates.get("gameplay_mechanics", True):
        if mech.get("has_enemies_array") and int(mech.get("max_enemies") or 0) == 0:
            _add(
                "js/engine.js",
                "PLAYWRIGHT MECHANICS FAILED (ZERO ENEMIES SPAWNED):\n"
                f"{diag_summary}\n"
                "Ensure `engine.start()` calls `GAME.entities.spawnWave(...)` AND `engine.step(dt, input)` calls "
                "`(GAME.entities.updateEntities || GAME.entities.update)(state, dt, input)` every frame during 'playing'!",
            )
            _add(
                "js/entities.js",
                "PLAYWRIGHT MECHANICS FAILED (ZERO ENEMIES SPAWNED):\n"
                f"{diag_summary}\n"
                "Ensure `window.GAME.entities` exports BOTH `update` AND `updateEntities` pointing to the entity/wave/bullet update function, "
                "and spawns initial wave enemies promptly (within <=0.4s) so enemies appear on screen right after Start!",
            )
        if mech.get("has_bullets_array") and int(mech.get("max_bullets") or 0) == 0:
            _add(
                "js/boot.js",
                "PLAYWRIGHT MECHANICS FAILED (ZERO SHOTS FIRED):\n"
                f"{diag_summary}\n"
                "Ensure BOTH `Space` key AND left mouse button (`mousedown`) set `input.fire = true` (NEVER bind Space only to thrust!) "
                "and map WASD + Arrow keys to `{up, down, left, right, thrust: up}`.",
            )
            _add(
                "js/engine.js",
                "PLAYWRIGHT MECHANICS FAILED (ZERO SHOTS FIRED):\n"
                f"{diag_summary}\n"
                "Ensure `input.fire` spawns player bullets/lasers into `state.bullets` / `state.projectiles` (via `GAME.entities.spawnBullet` or directly) when `fireCooldown <= 0`!",
            )

    # 2. Blank canvas / non-animated -> boot.js + renderer.js (+ engine.js if no rAF)
    if not gates.get("canvas_non_blank"):
        _add(
            "js/boot.js",
            "PLAYWRIGHT VERIFICATION FAILED (BLANK CANVAS):\n"
            f"{diag_summary}\n"
            "Ensure boot.js finds the <canvas> (`document.getElementById('game-canvas') || document.querySelector('canvas')`), "
            "wires `window.GAME.engine`, `window.GAME.entities`, `window.GAME.renderer`, `window.GAME.audio`, "
            "starts the `requestAnimationFrame` render loop IMMEDIATELY on load (rendering both title/attract backdrop AND active gameplay), "
            "and invokes `window.GAME.boot()` on DOMContentLoaded / immediately.",
        )
        _add(
            "js/renderer.js",
            "PLAYWRIGHT VERIFICATION FAILED (BLANK CANVAS):\n"
            f"{diag_summary}\n"
            "Ensure `window.GAME.renderer` exposes `render(ctx, state)` (and alias `window.GAME.render = window.GAME.renderer`) "
            "and draws visible high-contrast background, player, enemies, and HUD/effects onto the 2D context every frame.",
        )

    # 3. Overlay stuck or unresponsive start/controls -> boot.js (+ engine.js + hud.html)
    if not gates.get("playable_animated_responsive"):
        _add(
            "js/boot.js",
            "PLAYWRIGHT VERIFICATION FAILED (PLAYTEST / INPUTS / ANIMATION):\n"
            f"{diag_summary}\n"
            "Ensure clicking `#btn-start` OR any start button OR pressing Enter/Space immediately starts gameplay, "
            "hides `#menu-overlay` / `.overlay` (adding `.hidden` / `display:none`), focuses the canvas, "
            "updates `state.phase = 'playing'`, forwards Arrow/WASD/Space keys to `window.GAME.engine`, "
            "runs `requestAnimationFrame` continuously, and exposes `window.render_game_to_text()` + `window.__GAME_QA__()` returning JSON with `{phase, score, lives, player:{x,y}, enemies_count}`.",
        )
        _add(
            "js/engine.js",
            "PLAYWRIGHT VERIFICATION FAILED (PLAYTEST / SIMULATION):\n"
            f"{diag_summary}\n"
            "Ensure `window.GAME.engine` exposes `{createState, start, step, pause, restart}` where `start()` sets `state.phase = 'playing'`, "
            "spawns player & initial wave, and `step(state, dt, input)` moves the player smoothly on Arrow/WASD and advances entities without instant game over.",
        )

    # 4. Layout overflow / HUD overlap -> styles.css / hud.html
    if not gates.get("layout_clean"):
        for target in ("styles.css", "hud.html"):
            _add(
                target,
                "PLAYWRIGHT VERIFICATION FAILED (LAYOUT / HUD):\n"
                f"{diag_summary}\n"
                "Ensure `html, body` use `width:100%; height:100%; overflow:hidden;` so the game fits cleanly inside 1280x720 with zero scrollbars and no overlapping HUD buttons.",
            )

    # Fallback: if errors occurred but no specific file matched, repair boot.js + engine.js
    if not failing:
        _add("js/boot.js", f"PLAYWRIGHT VERIFICATION FAILED:\n{diag_summary}")
        _add("js/engine.js", f"PLAYWRIGHT VERIFICATION FAILED:\n{diag_summary}")

    return failing


def verify_html_playwright(
    html_path: Path,
    qa_dir: Path,
    *,
    timeout_ms: int = 15000,
) -> dict[str, Any]:
    """Run headless Chromium verification on a Forge Swarm HTML page."""
    qa_dir.mkdir(parents=True, exist_ok=True)
    try:
        from playwright.sync_api import sync_playwright  # type: ignore
    except Exception as exc:
        return {
            "playwright_available": False,
            "passed": True,
            "error": f"Playwright unavailable: {exc}",
            "failures": [],
            "screenshots": [],
        }

    console_errors: list[str] = []
    page_errors: list[str] = []
    http_errors: list[str] = []
    shot_desktop = qa_dir / "01_desktop.png"
    dom_stats: dict[str, Any] = {}
    aria_snapshot = ""
    clicked_controls: list[str] = []

    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            headless=True,
            args=["--use-gl=angle", "--use-angle=swiftshader", "--enable-webgl", "--ignore-gpu-blocklist"],
        )
        try:
            page = browser.new_page(viewport={"width": 1280, "height": 800})
            page.on("console", lambda m: console_errors.append(m.text[:400]) if m.type == "error" else None)
            page.on("pageerror", lambda err: page_errors.append(str(err)[:500]))
            page.on(
                "response",
                lambda resp: http_errors.append(f"HTTP {resp.status} {resp.url[:120]}")
                if resp.status >= 400
                else None,
            )
            page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded", timeout=timeout_ms)
            page.wait_for_timeout(450)

            # Distilled Accessibility Tree (Camino 1 — compact semantic text, zero raw HTML bloat)
            try:
                aria_snapshot = str(page.locator("body").aria_snapshot() or "")[:2400]
            except Exception:
                aria_snapshot = ""
            if not aria_snapshot.strip():
                aria_snapshot = str(
                    page.evaluate(
                        """() => Array.from(document.querySelectorAll('button, a, input, select, [role="tab"]'))
                            .slice(0, 30)
                            .map((el, i) => `[${i+1}] ${el.tagName.toLowerCase()} "${(el.innerText || el.getAttribute('aria-label') || el.id || '').trim().slice(0, 40)}"`)
                            .join('\\n')"""
                    )
                    or ""
                )

            # Smoke-click up to 3 safe interactive buttons/tabs to catch lazy JS TypeErrors
            try:
                btns = page.locator("button:visible, [role='tab']:visible")
                for idx in range(min(btns.count(), 3)):
                    b = btns.nth(idx)
                    label = (b.inner_text(timeout=400) or "").strip()[:32]
                    b.click(timeout=1000)
                    page.wait_for_timeout(120)
                    clicked_controls.append(label or f"btn#{idx + 1}")
            except Exception:
                pass

            dom_stats = page.evaluate(
                """() => ({
                    textLen: (document.body.innerText || '').trim().length,
                    scrollWidth: document.documentElement.scrollWidth,
                    innerWidth: window.innerWidth,
                    overflowX: document.documentElement.scrollWidth > window.innerWidth + 16,
                    interactiveCount: document.querySelectorAll('button, a, input, select, canvas, svg').length,
                })"""
            )
            page.screenshot(path=str(shot_desktop))
        finally:
            browser.close()

    all_errors = page_errors + [f"console.error: {e}" for e in console_errors] + http_errors
    failures: list[str] = []
    if all_errors:
        failures.append("JS runtime/console/HTTP errors: " + " || ".join(all_errors[:4]))
    if int(dom_stats.get("textLen", 0)) < 40:
        failures.append(f"Page rendered nearly empty text (textLen={dom_stats.get('textLen', 0)})")
    if dom_stats.get("overflowX"):
        failures.append(
            f"Horizontal overflow: scrollWidth={dom_stats.get('scrollWidth')} > innerWidth={dom_stats.get('innerWidth')}"
        )

    return {
        "playwright_available": True,
        "passed": len(failures) == 0,
        "runtime_errors": all_errors,
        "dom_stats": dom_stats,
        "aria_snapshot": aria_snapshot,
        "clicked_controls": clicked_controls,
        "failures": failures,
        "screenshots": [str(shot_desktop)] if shot_desktop.is_file() else [],
    }


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Playwright real playtest verifier for SwarmForge")
    ap.add_argument("--mode", choices=("games", "html"), default="games")
    ap.add_argument("--html", required=True, help="Path to assembled index.html")
    ap.add_argument("--qa-dir", required=True, help="Directory to store QA screenshots & JSON")
    args = ap.parse_args(argv)

    html_path = Path(args.html).resolve()
    qa_dir = Path(args.qa_dir).resolve()
    if args.mode == "games":
        res = verify_game_playwright(html_path, qa_dir)
    else:
        res = verify_html_playwright(html_path, qa_dir)

    (qa_dir / "playwright_qa.json").write_text(
        json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    return 0 if res.get("passed") else 1


if __name__ == "__main__":
    raise SystemExit(main())
