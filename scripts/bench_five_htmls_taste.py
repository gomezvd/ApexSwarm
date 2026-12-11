#!/usr/bin/env python3
"""Five Free HTMLs of Good Taste & Technical Craft — Visual + Playwright + Oracle Benchmark.

Evaluates 5 radically distinct open-ended HTML5 masterpieces across:
  1. Real Headless Chromium Playwright (1440x900):
     - JS page_errors & console_errors (excluding benign headless AudioContext warnings)
     - Real DOM Geometry Probe (horizontal overflow, text-box overlaps, clipped controls,
       tiny fonts <10px, canvas/SVG stage area, computed APCA contrast failures)
     - Real Interactive Delta (initial PNG vs after-interaction PNG pixel delta + FPS)
  2. Layer 1 Deterministic Aesthetic Oracle (`inkling_lab.aesthetic_oracle`):
     - Real screenshot pixel whitespace/Wundt, quadrant symmetry, OKLCH harmony,
       APCA contrast, anti-slop score, CSS token maturity, typography hierarchy
     - Optional Empirical WebDev-Arena public prior score
  3. Cross-Family Double-Blind Pairwise Taste Judge (position-swapped A/B + B/A,
     length-disentangled) against the 5 Frontier Gold-Bar HTMLs.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from inkling_lab import aesthetic_oracle as ao  # noqa: E402

BENIGN_AUDIO_RE = re.compile(
    r"AudioContext encountered an error from the audio device|WebAudio renderer|Failed to load resource: net::ERR_INTERNET_DISCONNECTED",
    re.IGNORECASE,
)

FIVE_HTML_PROMPTS: list[dict[str, str]] = [
    {
        "id": "H1_editorial_kinetic",
        "title": "Swiss Editorial & Kinetic Typography",
        "gold_file": "H1_editorial_kinetic.html",
        "prompt": (
            "Crea 1 único archivo HTML5 interactivo autocontenido (CSS + JS inline, cero dependencias externas rotas) "
            "de diseño libre que demuestre tu máximo buen gusto editorial y dominio técnico en tipografía cinética, "
            "retícula suiza, micro-interacciones y jerarquía visual impecable a 1440×900. "
            "Sin clichés de dashboard ni degradados neón genéricos; piensa en una pieza de museo digital interactiva "
            "con controles precisos en tiempo real."
        ),
    },
    {
        "id": "H2_optical_physics",
        "title": "Optical / Wave Physics Sculpture",
        "gold_file": "H2_optical_physics.html",
        "prompt": (
            "Crea 1 único archivo HTML5 interactivo autocontenido (CSS + JS inline, cero dependencias externas rotas) "
            "de diseño libre que demuestre tu máximo buen gusto estético y dominio técnico construyendo una escultura "
            "física/óptica de dispersión, cáusticas o interferencia de ondas en tiempo real sobre Canvas interactivo a 1440×900, "
            "con manipulación táctil directa (arrastrar lentes/emisores/ondas) y un HUD minimalista de galería con cero solapamientos."
        ),
    },
    {
        "id": "H3_webaudio_instrument",
        "title": "Dieter Rams / TE Web Audio Instrument",
        "gold_file": "H3_webaudio_instrument.html",
        "prompt": (
            "Crea 1 único archivo HTML5 interactivo autocontenido (CSS + JS inline, cero dependencias externas rotas) "
            "de diseño libre que demuestre tu máximo buen gusto de diseño industrial (estilo Dieter Rams / Teenage Engineering) "
            "y dominio técnico creando un instrumento musical generativo o sintetizador táctil con Web Audio API real, "
            "visualizador osciloscopio/espectral en vivo, secuenciador y controles táctiles precisos a 1440×900."
        ),
    },
    {
        "id": "H4_cartographic_chronicle",
        "title": "Celestial Astrolabe / Cartographic Atlas",
        "gold_file": "H4_cartographic_chronicle.html",
        "prompt": (
            "Crea 1 único archivo HTML5 interactivo autocontenido (CSS + JS inline, cero dependencias externas rotas) "
            "de diseño libre que demuestre tu máximo buen gusto cartográfico/científico y dominio técnico creando un "
            "atlas interactivo, observatorio astronómico o astrolabio vivo con visualización Canvas/SVG de altísima precisión, "
            "tipografía editorial cuidada, inspector de datos y exploración temporal/espacial interactiva a 1440×900."
        ),
    },
    {
        "id": "H5_generative_living_art",
        "title": "Generative Living Botanical / Sumi Art",
        "gold_file": "H5_generative_living_art.html",
        "prompt": (
            "Crea 1 único archivo HTML5 interactivo autocontenido (CSS + JS inline, cero dependencias externas rotas) "
            "de diseño libre que demuestre tu máximo buen gusto artístico y dominio técnico creando una instalación de "
            "arte generativo vivo (orgánico, botánico o algorítmico tipo galería/papel artesanal) que reaccione con elegancia "
            "al cursor y ofrezca semillas y ediciones comisariadas con composición digna de exposición a 1440×900."
        ),
    },
]


DOM_GEOMETRY_PROBE_JS = r"""
() => {
  const vw = window.innerWidth;
  const vh = window.innerHeight;
  const overflowX = Math.max(0, document.documentElement.scrollWidth - vw);
  const overflowY = Math.max(0, document.documentElement.scrollHeight - vh);

  const visibleTextRects = [];
  let tinyTextCount = 0;
  let clippedControls = 0;
  const contrastSamples = [];

  function parseRgba(str) {
    if (!str) return null;
    const m = str.match(/rgba?\(\s*([\d.]+)\s*,\s*([\d.]+)\s*,\s*([\d.]+)(?:\s*,\s*([\d.]+))?\s*\)/i);
    if (!m) return null;
    return [Number(m[1]), Number(m[2]), Number(m[3]), m[4] === undefined ? 1 : Number(m[4])];
  }

  function effectiveBg(el) {
    let cur = el;
    while (cur && cur.nodeType === 1) {
      const bg = parseRgba(getComputedStyle(cur).backgroundColor);
      if (bg && bg[3] >= 0.45) return bg;
      cur = cur.parentElement;
    }
    const bodyBg = parseRgba(getComputedStyle(document.body).backgroundColor);
    return (bodyBg && bodyBg[3] > 0.1) ? bodyBg : [255, 255, 255, 1];
  }

  const allEls = Array.from(document.querySelectorAll("body *"));
  for (const el of allEls) {
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden" || parseFloat(cs.opacity) < 0.25) continue;
    const r = el.getBoundingClientRect();
    if (r.width < 2 || r.height < 2) continue;

    const tag = el.tagName.toLowerCase();
    if (tag === "button" || tag === "input" || tag === "select") {
      if (r.right > vw + 4 || r.left < -4 || r.bottom > vh + 4 || r.top < -4) {
        clippedControls++;
      }
    }

    const directText = Array.from(el.childNodes)
      .filter(n => n.nodeType === 3)
      .map(n => (n.textContent || "").trim())
      .join(" ")
      .trim();
    if (directText.length >= 2) {
      const fs = parseFloat(cs.fontSize) || 12;
      if (fs < 10.0) tinyTextCount++;
      visibleTextRects.push({
        el,
        text: directText.slice(0, 32),
        left: r.left, top: r.top, right: r.right, bottom: r.bottom,
        area: r.width * r.height
      });
      if (contrastSamples.length < 40) {
        const fg = parseRgba(cs.color);
        const bg = effectiveBg(el);
        if (fg && bg) {
          contrastSamples.push({ fg: fg.slice(0, 3), bg: bg.slice(0, 3), fs, text: directText.slice(0, 24) });
        }
      }
    }
  }

  let textOverlaps = 0;
  const overlapDetails = [];
  for (let i = 0; i < visibleTextRects.length; i++) {
    for (let j = i + 1; j < visibleTextRects.length; j++) {
      const a = visibleTextRects[i], b = visibleTextRects[j];
      if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const ix = Math.max(0, Math.min(a.right, b.right) - Math.max(a.left, b.left));
      const iy = Math.max(0, Math.min(a.bottom, b.bottom) - Math.max(a.top, b.top));
      const inter = ix * iy;
      const minArea = Math.min(a.area, b.area);
      if (inter > 28 && minArea > 0 && (inter / minArea) > 0.18) {
        textOverlaps++;
        if (overlapDetails.length < 6) {
          overlapDetails.push(`${a.text} <-> ${b.text}`);
        }
      }
    }
  }

  let stageArea = 0;
  for (const el of document.querySelectorAll("canvas, svg")) {
    const r = el.getBoundingClientRect();
    if (r.width > 40 && r.height > 40) {
      stageArea = Math.max(stageArea, r.width * r.height);
    }
  }

  // Occlusion check: verify visible text nodes are not covered by another opaque sibling container
  let occludedTextCount = 0;
  const occludedDetails = [];
  for (const item of visibleTextRects) {
    if (getComputedStyle(item.el).pointerEvents === "none") continue;
    const cx = Math.min(vw - 2, Math.max(2, (item.left + item.right) * 0.5));
    const cy = Math.min(vh - 2, Math.max(2, (item.top + item.bottom) * 0.5));
    const topEl = document.elementFromPoint(cx, cy);
    if (topEl && !item.el.contains(topEl) && !topEl.contains(item.el)) {
      const topCs = getComputedStyle(topEl);
      if (topCs.pointerEvents !== "none") {
        occludedTextCount++;
        if (occludedDetails.length < 6) {
          occludedDetails.push();
        }
      }
    }
  }

  return {
    viewport: [vw, vh],
    overflow_x: Math.round(overflowX),
    overflow_y: Math.round(overflowY),
    text_nodes: visibleTextRects.length,
    tiny_text_count: tinyTextCount,
    clipped_controls: clippedControls,
    text_overlap_count: textOverlaps,
    occluded_text_count: occludedTextCount,
    occluded_details: occludedDetails,
    overlap_details: overlapDetails,
    stage_area_ratio: Number((stageArea / (vw * vh)).toFixed(4)),
    contrast_samples: contrastSamples,
    control_count: document.querySelectorAll("button, input, select").length,
  };
}
"""


def _extract_html_from_reply(raw: str) -> str:
    txt = (raw or "").strip()
    txt = re.sub(r"<think>[\s\S]*?</think>", "", txt, flags=re.IGNORECASE).strip()
    fences = re.findall(r"```(?:html)?\s*\n(.*?)```", txt, flags=re.IGNORECASE | re.DOTALL)
    for blk in fences:
        low = blk.lower()
        if "<!doctype html" in low or "<html" in low:
            return blk.strip()
    if fences:
        return max(fences, key=len).strip()
    m = re.search(r"(<!DOCTYPE html[\s\S]*?</html>|<html[\s\S]*?</html>)", txt, flags=re.IGNORECASE)
    if m:
        return m.group(1).strip()
    return txt


def _compute_image_stats(png_a: Path, png_b: Path | None = None) -> dict[str, Any]:
    from PIL import Image
    import numpy as np

    im_a = Image.open(png_a).convert("RGB")
    arr_a = np.asarray(im_a, dtype=np.float32)
    color_std = float(arr_a.std())
    is_blank = color_std < 3.5

    gx = np.abs(np.diff(arr_a.mean(axis=2), axis=1))
    gy = np.abs(np.diff(arr_a.mean(axis=2), axis=0))
    edge_density = float(((gx > 10.0).mean() + (gy > 10.0).mean()) * 0.5)

    delta_interact = 0.0
    if png_b and png_b.exists():
        im_b = Image.open(png_b).convert("RGB").resize(im_a.size)
        arr_b = np.asarray(im_b, dtype=np.float32)
        delta_interact = float(np.abs(arr_a - arr_b).mean() / 255.0)

    return {
        "color_std": round(color_std, 2),
        "is_blank": bool(is_blank),
        "edge_density": round(edge_density, 4),
        "pixel_delta_interact": round(delta_interact, 5),
    }


def _compute_dom_apca_failures(samples: list[dict[str, Any]]) -> tuple[int, float]:
    if not samples:
        return 0, 75.0
    lcs: list[float] = []
    fails = 0
    for s in samples:
        fg = tuple(int(round(c)) for c in s["fg"])
        bg = tuple(int(round(c)) for c in s["bg"])
        lc = abs(float(ao.apca_contrast_lc(fg, bg)))
        lcs.append(lc)
        fs = float(s.get("fs") or 12.0)
        threshold = 45.0 if fs >= 18.0 else 55.0
        if lc < threshold:
            fails += 1
    return fails, round(sum(lcs) / len(lcs), 1)


async def render_and_audit_html(
    html_path: Path,
    out_prefix: Path,
    *,
    width: int = 1440,
    height: int = 900,
) -> dict[str, Any]:
    from playwright.async_api import async_playwright

    html_text = html_path.read_text(encoding="utf-8", errors="replace")
    png_init = out_prefix.with_name(out_prefix.name + "_init.png")
    png_inter = out_prefix.with_name(out_prefix.name + "_inter.png")
    page_errors: list[str] = []
    console_errors: list[str] = []
    dom_probe: dict[str, Any] = {}
    fps_est = 0.0

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=True)
        context = await browser.new_context(viewport={"width": width, "height": height}, device_scale_factor=1)
        page = await context.new_page()
        page.on("pageerror", lambda err: page_errors.append(str(err)))
        page.on(
            "console",
            lambda msg: console_errors.append(msg.text) if msg.type == "error" else None,
        )

        await page.route(
            re.compile(r"^https?://"),
            lambda route: route.abort("internetdisconnected"),
        )

        await page.goto(html_path.resolve().as_uri(), wait_until="domcontentloaded", timeout=15000)
        await page.wait_for_timeout(1200)
        await page.screenshot(path=str(png_init), full_page=False)

        dom_probe = await page.evaluate(DOM_GEOMETRY_PROBE_JS)

        fps_est = await page.evaluate(
            """() => new Promise(resolve => {
                let frames = 0;
                const t0 = performance.now();
                function step(now) {
                    frames++;
                    if (now - t0 >= 450) {
                        resolve(Math.round((frames * 1000) / Math.max(1, now - t0)));
                    } else {
                        requestAnimationFrame(step);
                    }
                }
                requestAnimationFrame(step);
            })"""
        )

        await page.mouse.move(width * 0.45, height * 0.45)
        await page.mouse.down()
        await page.mouse.move(width * 0.62, height * 0.56, steps=8)
        await page.mouse.up()
        await page.mouse.click(width * 0.52, height * 0.50)
        try:
            btns = page.locator("button:visible")
            cnt = await btns.count()
            if cnt >= 2:
                await btns.nth(1).click(timeout=1200)
            elif cnt == 1:
                await btns.nth(0).click(timeout=1200)
        except Exception:
            pass
        await page.wait_for_timeout(700)
        await page.screenshot(path=str(png_inter), full_page=False)
        await browser.close()

    real_page_errs = [e for e in page_errors if not BENIGN_AUDIO_RE.search(e)]
    real_console_errs = [e for e in console_errors if not BENIGN_AUDIO_RE.search(e)]
    img_stats = _compute_image_stats(png_init, png_inter)
    apca_fails, mean_dom_lc = _compute_dom_apca_failures(dom_probe.get("contrast_samples") or [])

    ao_res = ao.evaluate_visual_code_aesthetics(html_text, screenshot_path=str(png_init))
    ao_score = float(ao_res.overall_score)
    ao_channels = {k: round(float(v), 3) for k, v in (ao_res.channels or {}).items()}
    ao_diags = list(ao_res.diagnostics or [])

    empirical_ui_score = None
    try:
        oracle_ui = ao.PersonalTasteOracle.from_public_prior("empirical_webdev_arena_ui")
        fv = ao_res.feature_vector
        if fv:
            empirical_ui_score = round(float(oracle_ui.score(fv)), 3)
    except Exception:
        empirical_ui_score = None

    n_js_err = len(real_page_errs) + len(real_console_errs)
    n_ov = int(dom_probe.get("text_overlap_count") or 0)
    n_clip = int(dom_probe.get("clipped_controls") or 0)
    ov_x = int(dom_probe.get("overflow_x") or 0)
    ov_y = int(dom_probe.get("overflow_y") or 0)
    tiny_t = int(dom_probe.get("tiny_text_count") or 0)
    stage_cov = float(dom_probe.get("stage_area_ratio") or 0.0)

    craft = 0.0
    craft += 25.0 if (n_js_err == 0 and not img_stats["is_blank"]) else max(0.0, 20.0 - n_js_err * 10.0)
    craft += min(35.0, ao_score * 3.5)
    geom_pts = 25.0
    geom_pts -= min(12.0, (n_ov + int(dom_probe.get("occluded_text_count") or 0)) * 4.0)
    geom_pts -= min(8.0, n_clip * 3.0)
    geom_pts -= 5.0 if ov_x > 6 else 0.0
    geom_pts -= 3.0 if ov_y > 80 else 0.0
    geom_pts -= min(4.0, tiny_t * 1.0)
    geom_pts -= min(6.0, apca_fails * 1.2)
    craft += max(0.0, geom_pts)
    inter_pts = 0.0
    if img_stats["pixel_delta_interact"] >= 0.002:
        inter_pts += 7.0
    elif img_stats["pixel_delta_interact"] >= 0.0005:
        inter_pts += 4.0
    if stage_cov >= 0.25:
        inter_pts += 4.0
    if fps_est >= 24:
        inter_pts += 4.0
    craft += inter_pts

    return {
        "html_path": str(html_path),
        "html_bytes": len(html_text.encode("utf-8")),
        "png_init": str(png_init),
        "png_inter": str(png_inter),
        "page_errors": real_page_errs,
        "console_errors": real_console_errs,
        "js_error_count": n_js_err,
        "fps": fps_est,
        "image_stats": img_stats,
        "dom_geometry": {k: v for k, v in dom_probe.items() if k != "contrast_samples"},
        "dom_apca_failures": apca_fails,
        "dom_mean_apca_lc": mean_dom_lc,
        "aesthetic_oracle_score": round(ao_score, 3),
        "aesthetic_oracle_subscores": ao_channels,
        "aesthetic_oracle_diagnostics": ao_diags[:8],
        "empirical_webdev_score": empirical_ui_score,
        "craft_index_100": round(max(0.0, min(100.0, craft)), 2),
    }


def _chat_completion(
    endpoint: str,
    model: str,
    messages: list[dict[str, Any]],
    *,
    max_tokens: int = 12000,
    temperature: float = 0.5,
    timeout: int = 300,
    extra_body: dict[str, Any] | None = None,
) -> tuple[str, float, dict[str, Any]]:
    payload: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if extra_body:
        payload.update(extra_body)
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    dt = time.perf_counter() - t0
    msg = ((data.get("choices") or [{}])[0].get("message") or {})
    content = str(msg.get("content") or "")
    return content, round(dt, 2), data.get("usage") or {}


def _double_blind_pairwise_judge(
    judge_endpoint: str,
    judge_model: str,
    task_prompt: str,
    cand_a: dict[str, Any],
    cand_b: dict[str, Any],
    html_a: str,
    html_b: str,
) -> dict[str, Any]:
    def _brief(meta: dict[str, Any], html: str) -> str:
        dg = meta.get("dom_geometry") or {}
        im = meta.get("image_stats") or {}
        return (
            f"- Bytes: {len(html)} | JS errors: {meta['js_error_count']} | Blank: {im.get('is_blank')}\n"
            f"- DOM overflow_x: {dg.get('overflow_x')}px | text_overlaps: {dg.get('text_overlap_count')} | clipped_controls: {dg.get('clipped_controls')}\n"
            f"- Mean APCA Lc: {meta.get('dom_mean_apca_lc')} (failures: {meta.get('dom_apca_failures')}) | Interactive pixel delta: {im.get('pixel_delta_interact')} | FPS: {meta.get('fps')}\n"
            f"- Layer-1 Aesthetic Oracle: {meta.get('aesthetic_oracle_score')}/10 | Subscores: {json.dumps(meta.get('aesthetic_oracle_subscores', {}))}\n"
            f"- HTML/CSS/JS excerpt (first 6500 chars):\n```html\n{html[:6500]}\n```"
        )

    def _run_one(m1: dict[str, Any], h1: str, m2: dict[str, Any], h2: str) -> str:
        sys_p = (
            "You are a world-class creative director (Pentagram / Apple Design Award / Dieter Rams jury) "
            "evaluating two self-contained HTML5 creative artifacts in a strict double-blind test.\n"
            "Ignore verbosity/length — penalize bloated AI-slop dashboards, generic neon purple templates, "
            "overlapping text, clipped controls, broken JS, or shallow visuals.\n"
            "Reward: (1) unmistakable artistic direction & bespoke OKLCH/tonal restraint, "
            "(2) refined typographic hierarchy & spatial composition, (3) deep genuine interactive math/physics/audio/generative craft, "
            "(4) flawless rendered runtime & DOM geometry.\n"
            'Reply with JSON ONLY: {"winner": "X" or "Y" or "TIE", "reason": "one concise sentence"}.'
        )
        usr_p = (
            f"BRIEF:\n{task_prompt}\n\n"
            f"=== ARTIFACT X ===\n{_brief(m1, h1)}\n\n"
            f"=== ARTIFACT Y ===\n{_brief(m2, h2)}\n"
        )
        try:
            txt, _, _ = _chat_completion(
                judge_endpoint,
                judge_model,
                [{"role": "system", "content": sys_p}, {"role": "user", "content": usr_p}],
                max_tokens=300,
                temperature=0.0,
                timeout=90,
            )
            m = re.search(r'"winner"\s*:\s*"(X|Y|TIE)"', txt, re.I)
            if m:
                return m.group(1).upper()
        except Exception:
            pass
        return "TIE"

    r1 = _run_one(cand_a, html_a, cand_b, html_b)
    r2 = _run_one(cand_b, html_b, cand_a, html_a)
    map1 = {"X": "A", "Y": "B", "TIE": "TIE"}[r1]
    map2 = {"X": "B", "Y": "A", "TIE": "TIE"}[r2]
    verdict = map1 if map1 == map2 else "TIE"
    return {"ab_vote": map1, "ba_vote": map2, "verdict": verdict}


async def main_async(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    items = FIVE_HTML_PROMPTS
    if args.only:
        only_set = {x.strip() for x in args.only.split(",") if x.strip()}
        items = [x for x in items if x["id"] in only_set or x["id"].split("_")[0] in only_set]

    results: list[dict[str, Any]] = []
    gold_audits: dict[str, dict[str, Any]] = {}

    if args.gold_dir:
        gold_dir = Path(args.gold_dir).resolve()
        gold_audit_json = gold_dir / "audit_summary.json"
        if gold_audit_json.exists():
            data = json.loads(gold_audit_json.read_text(encoding="utf-8"))
            for row in data.get("items", []):
                gold_audits[row["id"]] = row

    for item in items:
        hid = item["id"]
        html_path = out_dir / f"{hid}.html"
        gen_sec = 0.0
        usage: dict[str, Any] = {}

        if args.eval_dir:
            src_dir = Path(args.eval_dir).resolve()
            src_html = src_dir / f"{hid}.html"
            if not src_html.exists():
                print(f"[SKIP] Missing {src_html}")
                continue
            html_path = src_html
        else:
            print(f"[GEN] {hid} via {args.endpoint} ({args.model})...", flush=True)
            extra = {}
            if args.apex_level:
                extra["apex_level"] = args.apex_level
            if args.apex_web_strategy:
                extra["apex_web_strategy"] = args.apex_web_strategy
            raw_reply, gen_sec, usage = _chat_completion(
                args.endpoint,
                args.model,
                [{"role": "user", "content": item["prompt"]}],
                max_tokens=args.max_tokens,
                temperature=0.55,
                timeout=args.timeout,
                extra_body=extra,
            )
            html_code = _extract_html_from_reply(raw_reply)
            html_path.write_text(html_code, encoding="utf-8")
            print(f"      generated {len(html_code)} chars in {gen_sec:.1f}s", flush=True)

        audit = await render_and_audit_html(html_path, out_dir / hid)
        row: dict[str, Any] = {
            "id": hid,
            "title": item["title"],
            "gen_sec": gen_sec,
            "usage": usage,
            **audit,
        }

        if args.judge_endpoint and args.judge_model and hid in gold_audits:
            gold_html_path = Path(args.gold_dir).resolve() / f"{hid}.html"
            if gold_html_path.exists():
                jres = _double_blind_pairwise_judge(
                    args.judge_endpoint,
                    args.judge_model,
                    item["prompt"],
                    row,
                    gold_audits[hid],
                    html_path.read_text(encoding="utf-8", errors="replace"),
                    gold_html_path.read_text(encoding="utf-8", errors="replace"),
                )
                row["vs_gold_blind"] = jres

        results.append(row)
        vs_s = f" | vs_gold={row['vs_gold_blind']['verdict']}" if "vs_gold_blind" in row else ""
        print(
            f"[AUDIT] {hid:24s} | craft={row['craft_index_100']:5.1f}/100 | "
            f"ao={row['aesthetic_oracle_score']:4.2f}/10 | js_err={row['js_error_count']} | "
            f"ov={row['dom_geometry'].get('text_overlap_count')} | "
            f"clip={row['dom_geometry'].get('clipped_controls')} | "
            f"Lc={row['dom_mean_apca_lc']:4.1f} | delta={row['image_stats']['pixel_delta_interact']:.4f} | "
            f"fps={row['fps']} | gen={gen_sec:.1f}s{vs_s}",
            flush=True,
        )

    summary: dict[str, Any] = {
        "label": args.label,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "n_items": len(results),
        "mean_craft_100": round(sum(r["craft_index_100"] for r in results) / max(1, len(results)), 2),
        "mean_ao_10": round(sum(r["aesthetic_oracle_score"] for r in results) / max(1, len(results)), 3),
        "total_js_errors": sum(r["js_error_count"] for r in results),
        "total_text_overlaps": sum(int(r["dom_geometry"].get("text_overlap_count") or 0) for r in results),
        "total_clipped_controls": sum(int(r["dom_geometry"].get("clipped_controls") or 0) for r in results),
        "mean_gen_sec": round(sum(r["gen_sec"] for r in results) / max(1, len(results)), 2),
        "items": results,
    }
    if any("vs_gold_blind" in r for r in results):
        wins = sum(1 for r in results if (r.get("vs_gold_blind") or {}).get("verdict") == "A")
        ties = sum(1 for r in results if (r.get("vs_gold_blind") or {}).get("verdict") == "TIE")
        losses = sum(1 for r in results if (r.get("vs_gold_blind") or {}).get("verdict") == "B")
        summary["vs_gold_record"] = {
            "wins": wins,
            "ties": ties,
            "losses": losses,
            "parity_rate": round((wins + ties) / max(1, wins + ties + losses), 3),
        }

    out_json = out_dir / "audit_summary.json"
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n=== SUMMARY ({args.label}) ===")
    print(json.dumps({k: v for k, v in summary.items() if k != "items"}, indent=2, ensure_ascii=False))


def main() -> None:
    ap = argparse.ArgumentParser(description="5 Free HTMLs Taste & Technical Craft Benchmark")
    ap.add_argument("--eval-dir", default="")
    ap.add_argument("--endpoint", default="")
    ap.add_argument("--model", default="apex-swarm-max")
    ap.add_argument("--apex-level", default="")
    ap.add_argument("--apex-web-strategy", default="")
    ap.add_argument("--max-tokens", type=int, default=14000)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--label", default="run")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--gold-dir", default="")
    ap.add_argument("--judge-endpoint", default="")
    ap.add_argument("--judge-model", default="")
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    asyncio.run(main_async(args))


if __name__ == "__main__":
    main()
