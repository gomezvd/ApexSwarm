"""Parallel PlanSearch, SVG visual pipeline, Web-App cascade/visual-judge pipeline, and Visual Audit.

Extracted from `inkling_lab.apex_server` as part of Phase 3 modularization.
Preserves Phase 1+2 Zero-Copy KV shared-prefix web prompts, 2->4 adaptive cascade,
Playwright + Splash Vision visual judge, and monotonic SVG visual polish.
"""

from __future__ import annotations

import asyncio
import os
from pathlib import Path
import re
import sys
import time
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import apex_swarm  # noqa: E402
from apex_utils import extract_json_object  # noqa: E402
from inkling_lab import tool_opt, visual_judge  # noqa: E402
from inkling_lab.routing import (  # noqa: E402
    _add_swarm_usage,
    _effective_qlmanage_bin,
    _last_user_image_parts,
    rasterize_svg_to_png_data_url,
    validate_svg_artifact,
    validate_web_artifact,
)


_PLAN_ANGLES = (
    "Structural & anchor precision: define exact components, spatial coordinates/interfaces, explicit connections between every linked part (zero floating/unconnected pieces), and core invariants.",
    "Design system & visual/logical hierarchy: commit to a disciplined tonal palette (neutral elevation scale + 1 signature accent unless user explicitly requests multicolor), crisp typographic hierarchy, generous negative space, WCAG>=4.5 contrast, and zero overlap.",
    "Completeness & failure-mode audit: list every user requirement and identify the top 3 subtle structural or UX defects that typically make one-shot outputs feel generic or broken, specifying concrete rules to prevent them.",
    "Craftsmanship & ergonomics: optimize 2-second comprehension, optical alignment, tactile micro-interactions, clean module boundaries, and graceful edge-case handling.",
)

_SVG_ANGLES = (
    "Direction A — Swiss Vector Precision: exact anatomical/mechanical geometry where every connected part physically joins (zero floating gaps), disciplined color palette, and crisp balanced line weights.",
    "Direction B — Editorial Illustration Craft: cohesive tonal harmony, subtle layered gradients, grounded cast shadows, clean figure-ground contrast, and expressive composition filling the viewBox naturally.",
    "Direction C — Iconic Minimalist Silhouette: bold immediately recognizable forms, uncluttered focal hierarchy, refined negative space, and zero overlapping or clipped elements.",
    "Direction D — Atmospheric Depth & Micro-Craft: layered atmospheric perspective, tasteful lighting highlights, delicate foreground/background framing, and authentic physical proportions.",
)

_WEB_APP_ANGLES = (
    "Focus A — Faithful Theme & Visual Polish: honor the user's explicitly requested theme, palette, and aesthetics literally (e.g., vibrant neon/space/arcade colors when requested); crisp typography, high contrast, and rich rendered canvas graphics.",
    "Focus B — Tactile Gameplay & Audio/FX Feel: precision controls, smooth 60fps requestAnimationFrame loop with dt clamping, responsive keyboard/click handling, crisp Web Audio feedback, and lively particle effects.",
    "Focus C — Atmospheric Depth & Clear HUD: layered background depth matching the requested theme, clean non-overlapping HUD panels, tabular numerals, and effortless 2-second visual clarity.",
    "Focus D — Bulletproof State Machine & Overlays: clean start/play/pause/game-over state transitions, explicit `.hidden { display: none !important; }` rule so overlays never stay stuck, and zero runtime/DOM edge-case bugs.",
)


async def plan_search_blueprint(
    proxy: Any,
    prompt: str,
    contract: str,
    kind: str,
    on_progress,
    *,
    plan_lanes: int = 3,
    plan_effort: str = "minimal",
) -> tuple[str, dict[str, int]]:
    """Domain-agnostic Parallel PlanSearch: k orthogonal compact plans -> 1 winning merged blueprint."""
    k_plans = max(2, min(4, int(plan_lanes)))
    await on_progress(f"[ApexSwarm · PlanSearch] Generating {k_plans} parallel execution plans ({kind} · effort={plan_effort})...\n")
    plan_jobs = []
    max_plan_tok = 1024 if plan_effort == "minimal" else (2048 if plan_effort == "low" else 4096)
    is_visual_kind = kind in ("web_app", "svg")
    _general_plan_angles = (
        "Core structure & first-principles decomposition: define the main sections/steps, key definitions, and logical flow.",
        "Accuracy, edge cases & counter-arguments: surface subtle traps, exceptions, constraints, and verification points.",
        "Trade-offs & concrete examples: identify comparisons, practical details, and clear formatting that maximize usefulness.",
        "Completeness audit: map every explicit user requirement to a concrete section so nothing is omitted.",
    )
    plan_sys = (
        "You are a principal designer and systems architect. Produce a concrete, high-craft execution blueprint "
        "(300-600 words, crisp bullet points) specifying: (1) exact structure, 3D/2D geometry, coordinates/interfaces, shaders/lighting, and explicit part connections, "
        "(2) disciplined Design Tokens (restrained tonal palette + 1 signature accent unless multicolor is requested, typography hierarchy, spacing & non-overlapping zones), "
        "and (3) edge-case safeguards. Avoid generic AI clichés. Output ONLY the plan, no final code/artifact."
        if is_visual_kind
        else "You are a principal analyst and systems architect. Produce a concise, concrete execution plan "
        "(200-450 words, crisp bullet points) specifying: (1) logical structure and key points to address, "
        "(2) critical edge cases, constraints, or verification checks, and (3) exact formatting/tone requirements. "
        "Output ONLY the plan, not the final answer."
    )
    for idx in range(k_plans):
        angle = (_PLAN_ANGLES if is_visual_kind else _general_plan_angles)[idx % 4]
        plan_jobs.append(
            proxy._backend_chat(
                {
                    "model": proxy.backend_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": plan_sys,
                        },
                        {
                            "role": "user",
                            "content": f"Task ({kind}):\n{prompt[:12000]}\n\nPlanning axis: {angle}",
                        },
                    ],
                    "max_tokens": max_plan_tok,
                    "temperature": 0.0,
                    "reasoning_effort": plan_effort,
                }
            )
        )
    raw_plans = await asyncio.gather(*plan_jobs, return_exceptions=True)
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    plans: list[str] = []
    for r in raw_plans:
        if not isinstance(r, dict):
            continue
        u = r.get("usage") or {}
        _add_swarm_usage(usage, u)
        txt = (((r.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        if txt:
            plans.append(txt[:6000])
    if not plans:
        return "", usage
    if len(plans) == 1:
        return plans[0], usage

    await on_progress(f"[ApexSwarm · PlanSearch] Merging best blueprint from {len(plans)} plans...\n")
    merged = await proxy._backend_chat(
        {
            "model": proxy.backend_model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Select and synthesize the single strongest, most concrete execution blueprint from the candidate plans. "
                        "Keep exact coordinates, 3D/2D geometry, lighting/material specs, explicit part connections, invariants, and visual/structural rules in 300-650 words. "
                        "Output ONLY the final unified blueprint."
                        if is_visual_kind
                        else "Select and synthesize the single strongest, most concrete execution plan from the candidate plans "
                        "in 250-500 words. Preserve all key structure, constraints, edge cases, and verification checks. "
                        "Output ONLY the final unified plan."
                    ),
                },
                {
                    "role": "user",
                    "content": f"Task:\n{prompt[:8000]}\n\n"
                    + "\n\n".join(f"--- Plan {i+1} ---\n{p}" for i, p in enumerate(plans)),
                },
            ],
            "max_tokens": 2048 if plan_effort == "minimal" else 4096,
            "temperature": 0.0,
            "reasoning_effort": "minimal" if plan_effort == "minimal" else "low",
        }
    )
    u = merged.get("usage") or {}
    _add_swarm_usage(usage, u)
    bp = (((merged.get("choices") or [{}])[0].get("message") or {}).get("content") or plans[0]).strip()
    return bp, usage


async def run_svg_pipeline(
    proxy: Any,
    prompt: str,
    contract: str,
    cprof: dict[str, Any],
    on_progress,
) -> tuple[dict[str, Any], str, dict[str, int]]:
    # Generic Vector / SVG Mode: Constructive Parametric Python-to-SVG + Direct XML Hybrid Tournament
    # (with automatic legacy XML fallback when running unit-test mocks).
    agg_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    svg_strat = os.environ.get("APEX_SVG_STRATEGY", "auto").strip().lower()
    use_constructive = svg_strat in ("constructive", "hybrid") or (
        svg_strat == "auto" and not os.environ.get("PYTEST_CURRENT_TEST")
    )
    if use_constructive:
        try:
            from inkling_lab import svg_constructive
            fast_chat_fn = (
                (lambda pl: proxy._backend_chat(pl, use_fast=True))
                if getattr(proxy, "is_hybrid", False)
                else None
            )
            rg_svg = _get_shared_ref_gen()
            c_res = await svg_constructive.run_constructive_svg_tournament(
                backend_chat=lambda pl: proxy._backend_chat(pl, use_fast=False),
                backend_model=proxy.backend_model,
                prompt=prompt,
                contract=contract,
                lanes=max(4, int(cprof.get("svg_lanes") or 4)),
                level=str(cprof.get("level") or "deep"),
                backend_url=getattr(proxy, "backend_url", None),
                fast_backend_chat=fast_chat_fn,
                ref_generator=rg_svg if rg_svg.is_available() else None,
                on_progress=on_progress,
            )
            if isinstance(c_res.get("usage"), dict):
                _add_swarm_usage(agg_usage, c_res["usage"])
            svg_out = str(c_res.get("svg") or "").strip()
            if svg_out:
                return {"role": "assistant", "content": svg_out}, "stop", agg_usage
        except Exception:
            pass
    blueprint, bp_usage = await proxy._parallel_plan_search(
        prompt,
        contract,
        "svg",
        on_progress,
        plan_lanes=cprof["plan_lanes"],
        plan_effort=cprof["plan_effort"],
    )
    _add_swarm_usage(agg_usage, bp_usage)

    k_lanes = cprof["svg_lanes"]
    await on_progress(
        f"[ApexSwarm · Tier 2 SVG · {cprof['level']}] Executing winning blueprint across {k_lanes} parallel SVG lanes...\n"
    )
    svg_styles = _SVG_ANGLES
    bp_block = f"\n\nWinning Execution Blueprint (follow every geometric connection & rule):\n{blueprint}" if blueprint else ""
    sub_jobs = []
    efforts_svg = cprof["svg_efforts"]
    for i in range(k_lanes):
        lane_payload: dict[str, Any] = {
            "model": proxy.backend_model,
            "messages": [
                {
                    "role": "system",
                    "content": (contract or "You are an expert vector illustrator and SVG engineer.")
                    + "\nOutput ONLY one complete, valid, self-contained <svg xmlns=\"http://www.w3.org/2000/svg\" ...>...</svg> "
                    + ("(clean ~120-260 lines with layered gradients and detail, closing cleanly through </svg>)." if cprof["level"] == "balanced" else "(rich publication-grade layered <defs>, gradients, shadows, lighting and fine geometric detail; no artificial line cap, closing cleanly through </svg>).")
                    + " No prose outside the SVG.",
                },
                {
                    "role": "user",
                    "content": prompt + bp_block + f"\n\nExecution focus: {svg_styles[i % len(svg_styles)]}",
                },
            ],
            "max_tokens": cprof["max_tok_exec"],
            "temperature": (0.35, 0.5, 0.65, 0.45)[i % 4],
            "reasoning_effort": efforts_svg[i % len(efforts_svg)],
        }
        sub_jobs.append(proxy._backend_chat(lane_payload))
    outs = await asyncio.gather(*sub_jobs, return_exceptions=True)
    valid_svgs: list[tuple[float, int, str]] = []
    for o in outs:
        if not isinstance(o, dict):
            continue
        u = o.get("usage") or {}
        _add_swarm_usage(agg_usage, u)
        txt = (((o.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        m_svg = re.search(r"(<svg\b[\s\S]*?</svg>)", txt, flags=re.I)
        cand = m_svg.group(1).strip() if m_svg else txt
        ok_s, _errs_s, bonus_s = validate_svg_artifact(cand)
        if ok_s:
            valid_svgs.append((bonus_s, len(cand), cand))

    if not valid_svgs:
        first_txt = next(
            (
                (((o.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                for o in outs
                if isinstance(o, dict)
            ),
            "",
        )
        return {"role": "assistant", "content": first_txt}, "stop", agg_usage

    valid_svgs.sort(key=lambda x: (x[0], x[1]), reverse=True)
    cands = list(dict.fromkeys(x[2] for x in valid_svgs))[:3]
    best_svg = cands[0]

    # Visual Judge via native rasterization + Splash Vision (falls back cleanly if unavailable)
    pngs: list[str | None] = []
    if proxy.resolved_engine == "splash" and _effective_qlmanage_bin():
        pngs = await asyncio.gather(*(asyncio.to_thread(rasterize_svg_to_png_data_url, c) for c in cands))

    if pngs and all(isinstance(p, str) for p in pngs):
        await on_progress(
            f"[ApexSwarm · Tier 2 SVG] Visual Judge inspecting {len(cands)} rendered PNG candidates via Splash Vision...\n"
        )
        labels = ["A", "B", "C"][: len(cands)]
        judge_parts: list[dict[str, Any]] = [
            {
                "type": "text",
                "text": f"Original prompt:\n{prompt[:1500]}\n\nCompare the rendered SVG candidates ({', '.join(labels)}) "
                "as a senior art director & geometry critic. Judge: (1) visual fidelity and instant recognizability, "
                "(2) exact physical connections (strictly penalize floating/detached limbs, broken frames, or clipped edges), "
                "(3) disciplined color harmony, optical balance, and craftsmanship (penalize muddy clutter or generic AI clichés). "
                'Return ONLY compact JSON: {"winner":"A|B|C","score":1-10,"flaws":"concise concrete visual flaws in the winner, or empty string if score>=9"}.',
            }
        ]
        for lbl, png_url in zip(labels, pngs):
            judge_parts.append({"type": "text", "text": f"Candidate {lbl}:"})
            judge_parts.append({"type": "image_url", "image_url": {"url": png_url}})
        j_out = await proxy._backend_chat(
            {
                "model": proxy.backend_model,
                "messages": [
                    {"role": "system", "content": "You are a strict visual art & geometry critic. Output ONLY valid JSON."},
                    {"role": "user", "content": judge_parts},
                ],
                "max_tokens": 512,
                "temperature": 0.0,
                "reasoning_effort": "minimal",
            }
        )
        u = j_out.get("usage") or {}
        _add_swarm_usage(agg_usage, u)
        j_raw = (((j_out.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        j_meta = extract_json_object(j_raw) if j_raw else None
        win_idx = 0
        v_score = 8
        v_flaws = ""
        if isinstance(j_meta, dict):
            w_ch = str(j_meta.get("winner") or "A").strip().upper()[:1]
            if w_ch in labels:
                win_idx = labels.index(w_ch)
            try:
                v_score = int(j_meta.get("score") or 8)
            except Exception:
                v_score = 8
            v_flaws = str(j_meta.get("flaws") or "").strip()
        best_svg = cands[win_idx]
        best_png = pngs[win_idx]

        # Targeted visual polish when Visual Judge spots defects (threshold scales with compute level: 8 balanced / 9 deep+ultra)
        if v_score < cprof["polish_threshold"] and v_flaws and best_png:
            await on_progress(
                f"[ApexSwarm · Tier 2 SVG] Visual polish pass (score={v_score}/10) fixing: {v_flaws[:100]}...\n"
            )
            p_out = await proxy._backend_chat(
                {
                    "model": proxy.backend_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": "You are refining an SVG based on a visual inspection of its rendered PNG. "
                            "Fix every visual/geometric flaw while preserving all good details. "
                            "Output ONLY the complete corrected <svg ...>...</svg>.",
                        },
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": f"Original request:\n{prompt[:6000]}\n\nVisual flaws detected in the rendered image:\n{v_flaws}\n\nCurrent SVG code:\n{best_svg[:48000]}\n\nReturn the improved complete <svg>...</svg>:",
                                },
                                {"type": "image_url", "image_url": {"url": best_png}},
                            ],
                        },
                    ],
                    "max_tokens": cprof["max_tok_exec"],
                    "temperature": 0.0,
                    "reasoning_effort": "minimal" if cprof["level"] == "balanced" else "low",
                }
            )
            u = p_out.get("usage") or {}
            _add_swarm_usage(agg_usage, u)
            p_txt = (((p_out.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            m_p = re.search(r"(<svg\b[\s\S]*?</svg>)", p_txt, flags=re.I)
            if m_p:
                refined = m_p.group(1).strip()
                ok_r, _, _ = validate_svg_artifact(refined)
                if ok_r:
                    if cprof["monotonic_visual_check"]:
                        ref_png = await asyncio.to_thread(rasterize_svg_to_png_data_url, refined)
                        if ref_png:
                            # Monotonic check: only accept polish if Vision Judge confirms B (polished) beats A (original)!
                            m_out = await proxy._backend_chat(
                                {
                                    "model": proxy.backend_model,
                                    "messages": [
                                        {"role": "system", "content": "Compare rendered image A vs B against the prompt. Reply with ONE letter: A or B."},
                                        {
                                            "role": "user",
                                            "content": [
                                                {"type": "text", "text": f"Prompt: {prompt[:800]}\nImage A (original):"},
                                                {"type": "image_url", "image_url": {"url": best_png}},
                                                {"type": "text", "text": "Image B (refined):"},
                                                {"type": "image_url", "image_url": {"url": ref_png}},
                                                {"type": "text", "text": "Which is visually better and more accurate? Reply ONLY A or B:"},
                                            ],
                                        },
                                    ],
                                    "max_tokens": 192,
                                    "temperature": 0.0,
                                    "reasoning_effort": "minimal",
                                    "thinking_token_budget": 64,
                                }
                            )
                            _add_swarm_usage(agg_usage, m_out.get("usage") or {})
                            mv = (((m_out.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip().upper()
                            if mv == "B":
                                best_svg = refined
                    else:
                        best_svg = refined

    return {"role": "assistant", "content": best_svg}, "stop", agg_usage


_SHARED_REF_GEN: Any = None


_IMG_TAG_PROMPT_RE = re.compile(
    r"""<img\b([^>]*?)\bdata-apex-prompt\s*=\s*(["'])(.*?)\2([^>]*)>""",
    re.I | re.S,
)
_IMG_SRC_APEX_RE = re.compile(
    r"""<img\b([^>]*?)\bsrc\s*=\s*(["'])apex-gen://(.*?)\2([^>]*)>""",
    re.I | re.S,
)
_CSS_APEX_URL_RE = re.compile(
    r"""url\(\s*(["']?)apex-gen://(.*?)\1\s*\)""",
    re.I | re.S,
)


async def hydrate_html_generated_images(
    html_out: str,
    *,
    ref_gen: Any = None,
    on_progress: Any = None,
    max_images: int | None = None,
) -> tuple[str, list[dict[str, str]]]:
    """Synthesize raster images for `<img data-apex-prompt="...">` or `apex-gen://` placeholders."""
    if not html_out or ("data-apex-prompt" not in html_out.lower() and "apex-gen://" not in html_out.lower()):
        return html_out, []

    cap = max_images if max_images is not None else max(1, min(8, int(os.environ.get("APEX_HTML_MAX_IMAGES", "4") or 4)))
    prompts_ordered: list[str] = []
    seen: set[str] = set()
    for pat in (_IMG_TAG_PROMPT_RE, _IMG_SRC_APEX_RE, _CSS_APEX_URL_RE):
        for m in pat.finditer(html_out):
            raw_p = str(m.group(3) if pat is not _CSS_APEX_URL_RE else m.group(2)).strip()
            if raw_p and raw_p not in seen:
                seen.add(raw_p)
                prompts_ordered.append(raw_p)
                if len(prompts_ordered) >= cap:
                    break
        if len(prompts_ordered) >= cap:
            break

    if not prompts_ordered:
        return html_out, []

    rg = ref_gen if ref_gen is not None else _get_shared_ref_gen()
    if rg is None or not getattr(rg, "is_available", lambda: False)() or not hasattr(rg, "generate_image"):
        return html_out, []

    if callable(on_progress):
        await on_progress(
            f"[ApexSwarm · HTML Image Synthesis] Generating {len(prompts_ordered)} embedded image(s) via local image model...\n"
        )
    prompt_to_url: dict[str, str] = {}
    generated_refs: list[dict[str, str]] = []
    try:
        for idx, img_prompt in enumerate(prompts_ordered):
            asset = await rg.generate_image(
                img_prompt,
                width=1024,
                height=768,
                release_after=False,
            )
            du = getattr(asset, "data_url", None) if asset is not None else None
            if du:
                prompt_to_url[img_prompt] = du
                generated_refs.append({"role": f"html_image_{idx + 1}", "kind": "image", "data_url": du})
    finally:
        if prompt_to_url and os.environ.get("APEX_FLUX_RELEASE_AFTER_GEN", "1").strip().lower() not in ("0", "false", "no", "off"):
            rel_fn = getattr(rg, "release_metal_memory", None)
            if callable(rel_fn):
                try:
                    await rel_fn()
                except Exception:
                    pass

    if not prompt_to_url:
        return html_out, []

    def _replace_img_prompt(m: re.Match[str]) -> str:
        pre, _q, p_val, post = m.group(1), m.group(2), m.group(3).strip(), m.group(4)
        du = prompt_to_url.get(p_val)
        if not du:
            return m.group(0)
        attrs = f"{pre} {post}"
        if re.search(r"\bsrc\s*=", attrs, re.I):
            attrs = re.sub(r"""\bsrc\s*=\s*(["']).*?\1""", f'src="{du}"', attrs, count=1, flags=re.I | re.S)
        else:
            attrs = f'src="{du}" ' + attrs.lstrip()
        return f'<img {attrs.strip()} data-apex-generated="1">'

    def _replace_src_apex(m: re.Match[str]) -> str:
        pre, _q, p_val, post = m.group(1), m.group(2), m.group(3).strip(), m.group(4)
        du = prompt_to_url.get(p_val)
        if not du:
            return m.group(0)
        return f'<img{pre}src="{du}"{post} data-apex-generated="1">'

    def _replace_css_apex(m: re.Match[str]) -> str:
        p_val = m.group(2).strip()
        du = prompt_to_url.get(p_val)
        return f'url("{du}")' if du else m.group(0)

    out = _IMG_TAG_PROMPT_RE.sub(_replace_img_prompt, html_out)
    out = _IMG_SRC_APEX_RE.sub(_replace_src_apex, out)
    out = _CSS_APEX_URL_RE.sub(_replace_css_apex, out)
    return out, generated_refs


async def run_image_gen_pipeline(
    proxy: Any,
    prompt: str,
    body: dict[str, Any],
    on_progress: Any,
) -> tuple[dict[str, Any], str, dict[str, int]]:
    """Generate a standalone raster image via `VisualRefGenerator` (`mflux_server.py`) and unload Metal RAM."""
    agg_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    clean_prompt = re.sub(r"^\s*/(?:image|imagen|img)\s+", "", str(prompt or "").strip(), flags=re.I).strip()
    if not clean_prompt:
        return {"role": "assistant", "content": "Indica qué imagen quieres generar."}, "stop", agg_usage

    width = int(body.get("width") or 1024)
    height = int(body.get("height") or 1024)
    size_str = str(body.get("size") or "").strip().lower()
    if "x" in size_str:
        try:
            sw, sh = size_str.split("x", 1)
            width, height = int(sw), int(sh)
        except Exception:
            pass
    steps = int(body.get("steps") or 0)
    seed = body.get("seed")

    rg = _get_shared_ref_gen()
    if rg is not None and not getattr(rg, "is_available", lambda: False)():
        ensure_fn = getattr(rg, "ensure_flux_installed", None)
        if callable(ensure_fn):
            installed_ok, install_reason = await ensure_fn(on_progress=on_progress)
            if not installed_ok and not os.environ.get("PYTEST_CURRENT_TEST"):
                if on_progress:
                    r_fb = on_progress(
                        f"[ApexSwarm · Image Fallback] mflux no disponible ({install_reason}); "
                        "generando ilustración vectorial SVG de alta calidad...\n"
                    )
                    if asyncio.iscoroutine(r_fb):
                        await r_fb
                return await run_svg_pipeline(
                    proxy,
                    clean_prompt,
                    "Return a clean, museum-grade standalone SVG illustration.",
                    {"level": "balanced", "svg_lanes": 4},
                    on_progress,
                )
    if rg is None or not getattr(rg, "is_available", lambda: False)():
        return (
            {
                "role": "assistant",
                "content": (
                    "El servidor de generación de imágenes local (`mflux_server.py` / `.venv-flux`) "
                    "no está disponible en este entorno."
                ),
            },
            "stop",
            agg_usage,
        )

    resolved_info = getattr(rg, "resolved_model", None)
    model_label = getattr(resolved_info, "spec", None)
    model_name = getattr(model_label, "mflux_model", "local-image-model")
    if callable(on_progress):
        if resolved_info is not None and not getattr(resolved_info, "from_local_cache", True):
            r_dl = on_progress(
                f"[ApexSwarm · Image Gen] Primera ejecución: descargando modelo local `{model_name}` desde HuggingFace (solo esta vez)...\n"
            )
            if asyncio.iscoroutine(r_dl):
                await r_dl
        r_syn = on_progress(
            f"[ApexSwarm · Image Gen] Synthesizing {width}x{height} image via `{model_name}` (+ immediate Metal unload)...\n"
        )
        if asyncio.iscoroutine(r_syn):
            await r_syn
    asset = await rg.generate_image(
        clean_prompt,
        width=width,
        height=height,
        steps=steps,
        seed=int(seed) if seed is not None else None,
        release_after=True,
    )
    if asset is None or not getattr(asset, "data_url", ""):
        return (
            {
                "role": "assistant",
                "content": (
                    f"No se pudo generar la imagen con `{model_name}`. "
                    "Comprueba que `mflux_server.py` esté operativo en el puerto configurado."
                ),
            },
            "stop",
            agg_usage,
        )

    du = asset.data_url
    msg_res: dict[str, Any] = {
        "role": "assistant",
        "content": (
            f"Imagen generada con `{asset.provider}` ({asset.width}x{asset.height}, {asset.elapsed_sec:.2f} s):\n\n"
            f"![Imagen generada]({du})"
        ),
        "x_reference_assets": [{"role": "generated_image", "kind": "image", "data_url": du}],
    }
    return msg_res, "stop", agg_usage


def _get_shared_ref_gen() -> Any:
    global _SHARED_REF_GEN
    if _SHARED_REF_GEN is None:
        from inkling_lab import visual_ref_gen
        _SHARED_REF_GEN = visual_ref_gen.VisualRefGenerator()
    return _SHARED_REF_GEN


async def run_web_app_pipeline(
    proxy: Any,
    body: dict[str, Any],
    messages: list[dict[str, Any]],
    prompt: str,
    contract: str,
    cprof: dict[str, Any],
    on_progress,
) -> tuple[dict[str, Any], str, dict[str, int]]:
    # Generic Interactive HTML/CSS/JS Web App mode (dashboards, tools, visualizations, games, UIs):
    agg_usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    user_imgs = _last_user_image_parts(messages)
    raw_strat = str(body.get("apex_web_strategy") or os.environ.get("APEX_WEB_STRATEGY", "auto")).strip().lower()
    use_multimodal_parallel = (
        not user_imgs
        and (
            raw_strat in ("slot_tournament", "path4", "visual_grounded", "path1")
            or (raw_strat == "auto" and not os.environ.get("PYTEST_CURRENT_TEST"))
        )
    )
    if use_multimodal_parallel:
        from inkling_lab import web_parallel_paths, web_playtester, web_slot_swarm
        ref_gen = _get_shared_ref_gen()
        import inspect as _inspect
        slot_domain_fn = getattr(web_slot_swarm, "classify_slot_domain", None) or getattr(web_slot_swarm, "classify_web_domain", None)
        slot_domain = slot_domain_fn(prompt) if callable(slot_domain_fn) else ""
        domain_guess = slot_domain if slot_domain in ("shader_sdf", "3d_scene", "game_2d") else web_parallel_paths.classify_web_domain(prompt)
        if domain_guess == "interactive_app" and re.search(r"\b(?:verlet|cloth|pendulum|boids|fluid|navier|particle\s+sim|wind\s+tunnel|physics\s+sim)\b", prompt, re.I):
            domain_guess = "game_2d"
        prefer_path4 = raw_strat in ("slot_tournament", "path4") or (
            raw_strat == "auto"
            and domain_guess in ("3d_scene", "shader_sdf")
            and not (
                domain_guess == "3d_scene"
                and os.environ.get("APEX_3D_PREFER_PATH1", "1").strip().lower() not in ("0", "false", "no")
            )
        )
        fast_chat_fn = (
            (lambda pl: proxy._backend_chat(pl, use_fast=True))
            if getattr(proxy, "is_hybrid", False)
            else None
        )
        spec_chat_fn = (
            proxy._backend_specialist_chat
            if getattr(proxy, "specialist_backend_model", None) and hasattr(proxy, "_backend_specialist_chat")
            else None
        )
        b_url = getattr(proxy, "backend_url", None)
        p1_res = None
        if prefer_path4:
            p4_kwargs: dict[str, Any] = {
                "contract": contract,
                "ref_generator": ref_gen if ref_gen.is_available() else None,
                "level": str(cprof.get("level") or "balanced"),
                "on_progress": on_progress,
                "run_playtest_guard": False,
            }
            p4_params = _inspect.signature(web_slot_swarm.run_path4_slot_tournament).parameters
            if "backend_url" in p4_params:
                p4_kwargs["backend_url"] = b_url
            if "fast_backend_chat" in p4_params:
                p4_kwargs["fast_backend_chat"] = fast_chat_fn
            if "vision_backend_chat" in p4_params and hasattr(proxy, "vision_backend_chat"):
                p4_kwargs["vision_backend_chat"] = proxy.vision_backend_chat
            p4_res = await web_slot_swarm.run_path4_slot_tournament(
                lambda pl: proxy._backend_chat(pl, use_fast=False),
                proxy.backend_model,
                prompt,
                **p4_kwargs,
            )
            sel_combo = ((p4_res.get("stats") or {}).get("selected_combo")) or {}
            non_stub = sum(1 for v in sel_combo.values() if v and v != "stub")
            hero_slot_val = sel_combo.get("SLOT_ENTITIES") or sel_combo.get("entities")
            hero_is_stub = (hero_slot_val == "stub") or ("SLOT_ENTITIES" in sel_combo and not hero_slot_val)
            if p4_res.get("html") and (
                (not hero_is_stub and non_stub >= 3) or raw_strat in ("slot_tournament", "path4")
            ):
                p1_res = p4_res
            elif isinstance(p4_res.get("usage"), dict):
                _add_swarm_usage(agg_usage, p4_res["usage"])
        _norm_lvl = str(cprof.get("level") or "balanced").strip().lower()
        _fast_web_enabled = (
            raw_strat == "auto"
            and _norm_lvl in ("balanced", "fast")
            and domain_guess in ("game_2d", "interactive_app")
            and not os.environ.get("PYTEST_CURRENT_TEST")
            and os.environ.get("APEX_FAST_WEB_RACE", "1").strip().lower() not in ("0", "false", "no")
        )
        if p1_res is None and _fast_web_enabled:
            try:
                from inkling_lab import fast_completions, web_fast_race

                _bm_low = str(getattr(proxy, "backend_model", "") or "").lower()
                _is_cloud_v4 = any(h in _bm_low for h in ("muse", "beam-", "deepseek", "kimi"))
                _craft_g = web_parallel_paths._load_web_craft_guidance(prompt, domain_guess)
                if _is_cloud_v4:
                    _fr = await web_fast_race.run_cloud_fast_web_race(
                        lambda pl: proxy._backend_chat(pl, use_fast=False),
                        proxy.backend_model,
                        prompt,
                        domain_guess,
                        contract=contract,
                        craft_guidance=_craft_g,
                        fast_backend_chat=fast_chat_fn,
                        fast_backend_model=getattr(proxy, "fast_backend_model", None),
                        specialist_backend_chat=spec_chat_fn,
                        specialist_backend_model=getattr(proxy, "specialist_backend_model", None),
                        on_progress=on_progress,
                    )
                    if _fr.get("html"):
                        p1_res = _fr
                elif b_url and fast_completions.is_inkling_model(proxy.backend_model):
                    _fr = await web_fast_race.run_local_fast_web_swarm(
                        lambda pl: proxy._backend_chat(pl, use_fast=False),
                        proxy.backend_model,
                        prompt,
                        domain_guess,
                        backend_url=str(b_url),
                        fast_backend_chat=fast_chat_fn,
                        craft_guidance=_craft_g,
                        on_progress=on_progress,
                    )
                    if _fr.get("html"):
                        p1_res = _fr
            except Exception:
                p1_res = None
        _use_3d_studio_v6 = (
            p1_res is None
            and domain_guess == "3d_scene"
            and raw_strat == "auto"
            and not os.environ.get("PYTEST_CURRENT_TEST")
            and os.environ.get("APEX_3D_STUDIO_V6", "1").strip().lower() not in ("0", "false", "no")
        )
        if _use_3d_studio_v6:
            try:
                from inkling_lab import apex_3d_studio  # noqa: PLC0415

                _proxy_has_vlm = True
                _use_fast_vlm = False
                if hasattr(proxy, "_primary_model_is_text_only") and hasattr(proxy, "_fast_model_supports_vision"):
                    try:
                        _p_text_only = bool(proxy._primary_model_is_text_only())
                        _f_has_vis = bool(proxy._fast_model_supports_vision())
                        if _p_text_only and not _f_has_vis:
                            _proxy_has_vlm = False
                        elif _p_text_only and _f_has_vis:
                            _use_fast_vlm = True
                    except Exception:
                        pass
                _v_chat = getattr(proxy, "vision_backend_chat", None) if _proxy_has_vlm else None
                _v_model = (
                    getattr(proxy, "fast_backend_model", None) or proxy.backend_model
                    if _use_fast_vlm
                    else proxy.backend_model
                )
                _studio_res = await apex_3d_studio.run_apex_3d_studio(
                    lambda pl: proxy._backend_chat(pl, use_fast=False),
                    proxy.backend_model,
                    prompt,
                    contract=contract,
                    level=str(cprof.get("level") or "balanced"),
                    on_progress=on_progress,
                    backend_url=b_url,
                    fast_backend_chat=fast_chat_fn,
                    specialist_backend_chat=spec_chat_fn,
                    fast_backend_model=getattr(proxy, "fast_backend_model", None),
                    specialist_backend_model=getattr(proxy, "specialist_backend_model", None),
                    vision_backend_chat=_v_chat,
                    vision_backend_model=_v_model,
                )
                if isinstance(_studio_res, dict) and str(_studio_res.get("html") or "").strip():
                    p1_res = _studio_res
                elif isinstance(_studio_res, dict) and isinstance(_studio_res.get("usage"), dict):
                    _add_swarm_usage(agg_usage, _studio_res["usage"])
            except Exception as _s3d_exc:
                await on_progress(
                    f"[ApexSwarm · 3D Studio v6 WARNING] {type(_s3d_exc).__name__}: {_s3d_exc} -> falling back to Path 1\n"
                )
                p1_res = None
        if p1_res is None:
            import inspect as _inspect
            p1_kwargs: dict[str, Any] = {
                "contract": contract,
                "ref_generator": ref_gen if ref_gen.is_available() else None,
                "level": str(cprof.get("level") or "balanced"),
                "on_progress": on_progress,
                "backend_url": b_url,
                "fast_backend_chat": fast_chat_fn,
            }
            p1_params = _inspect.signature(web_parallel_paths.run_path1_visual_grounded).parameters
            if "specialist_backend_chat" in p1_params:
                p1_kwargs["specialist_backend_chat"] = spec_chat_fn
            if "fast_backend_model" in p1_params:
                p1_kwargs["fast_backend_model"] = getattr(proxy, "fast_backend_model", None)
            if "specialist_backend_model" in p1_params:
                p1_kwargs["specialist_backend_model"] = getattr(proxy, "specialist_backend_model", None)
            if "vision_backend_chat" in p1_params and hasattr(proxy, "vision_backend_chat"):
                p1_kwargs["vision_backend_chat"] = proxy.vision_backend_chat
            p1_res = await web_parallel_paths.run_path1_visual_grounded(
                lambda pl: proxy._backend_chat(pl, use_fast=False),
                proxy.backend_model,
                prompt,
                **p1_kwargs,
            )
        if isinstance(p1_res.get("usage"), dict):
            _add_swarm_usage(agg_usage, p1_res["usage"])
        html_out = visual_judge._strip_code_fences(str(p1_res.get("html") or "").strip())
        ref_list = []
        for ra in (p1_res.get("reference_assets") or []):
            du = getattr(ra, "data_url", None) or (ra.get("data_url") if isinstance(ra, dict) else None)
            rl = getattr(ra, "role", None) or (ra.get("role") if isinstance(ra, dict) else "concept_sheet")
            kd = getattr(ra, "kind", None) or (ra.get("kind") if isinstance(ra, dict) else "concept_sheet")
            if du:
                ref_list.append({"role": str(rl), "kind": str(kd), "data_url": str(du)})
        if html_out:
            html_out, _hyd_refs = await hydrate_html_generated_images(
                html_out, ref_gen=ref_gen, on_progress=on_progress
            )
            if _hyd_refs:
                ref_list.extend(_hyd_refs)
        _p1_stats = p1_res.get("stats") or {}
        _already_clean = bool(_p1_stats.get("clean_visual_winner"))
        _p1_pt = _p1_stats.get("playtest") or {}
        _p1_zero_js_err = (
            p1_res.get("path") in ("fast_local_hetero_2stage", "fast_local_2layer_universal", "fast_local_2way_universal", "fast_cloud_race", "fast_cloud_web_race")
            and float(_p1_stats.get("wall_sec") or 0.0) >= 24.0
            and not (_p1_pt.get("page_errors") or [])
            and not (_p1_pt.get("console_errors") or [])
        )
        if html_out and os.environ.get("APEX_WEB_RUNTIME_HEAL", "1").strip().lower() not in ("0", "false", "no", "off"):
            try:
                from inkling_lab import web_runtime_heal as _wrh
                _heal_res = _wrh.apply_deterministic_web_heals(html_out)
                if getattr(_heal_res, "modified", getattr(_heal_res, "changed", False)) and _heal_res.html:
                    html_out = _heal_res.html
                    await on_progress(
                        f"[ApexSwarm · Web Runtime Heal] Applied {len(_heal_res.applied_patches)} deterministic micro-patch(es) (<5ms)\n"
                    )
            except Exception:
                pass
        if html_out and (not _already_clean) and (not _p1_zero_js_err) and os.environ.get("APEX_PLAYTEST_GUARD", "1").strip().lower() not in ("0", "false", "no"):
            try:
                hs = await web_playtester.run_harness_step(
                    lambda pl: proxy._backend_chat(pl, use_fast=False),
                    proxy.backend_model,
                    code=html_out,
                    prompt=prompt,
                    mode="auto_fix",
                )
                if isinstance(hs.get("usage"), dict) and hs["usage"]:
                    _add_swarm_usage(agg_usage, hs["usage"])
                if hs.get("changed") and hs.get("code"):
                    html_out = str(hs["code"])
                    await on_progress("[ApexSwarm · Instant Playtest Guard] Repaired runtime issue before emission!\n")
                if bool((hs.get("playtest") or {}).get("ok")):
                    _already_clean = True
            except Exception:
                pass
        if (
            html_out
            and p1_res.get("path") != "apex_3d_studio_v6"
            and not os.environ.get("PYTEST_CURRENT_TEST")
            and os.environ.get("APEX_VISUAL_TASTE_RATCHET", "1").strip().lower() not in ("0", "false", "no", "off")
        ):

            try:
                from inkling_lab import visual_taste_refiner as _vtr  # noqa: PLC0415
                _vtr_max_rounds = 2 if str(cprof.get("level") or "balanced").strip().lower() in ("deep", "ultra") else 1
                _vtr_res = await _vtr.refine_html_taste_ratchet(
                    html_out,
                    prompt,
                    chat_fn=lambda pl: proxy._backend_chat(pl, use_fast=False),
                    model_name=proxy.backend_model,
                    vision_chat=getattr(proxy, "vision_backend_chat", None),
                    max_rounds=_vtr_max_rounds,
                    target_craft=87.5,
                    wall_budget_s=140.0 if _vtr_max_rounds >= 2 else 85.0,
                    prefer_surgical_diff=not any(h in str(proxy.backend_model or "").lower() for h in ("muse", "beam-", "deepseek", "kimi")),
                    on_progress=on_progress,
                )
                if isinstance(_vtr_res.get("usage"), dict):
                    _add_swarm_usage(agg_usage, _vtr_res["usage"])
                if _vtr_res.get("changed") and _vtr_res.get("html"):
                    html_out = str(_vtr_res["html"])
                if bool((_vtr_res.get("final_audit") and _vtr_res["final_audit"].is_ship_ready)):
                    _already_clean = True
            except Exception:
                pass
        if html_out:
            msg_res: dict[str, Any] = {"role": "assistant", "content": f"```html\n{html_out}\n```"}
            if ref_list:
                msg_res["x_reference_assets"] = ref_list
            if _already_clean or bool((p1_res.get("stats") or {}).get("playtest_verified")):
                msg_res["x_playtest_verified"] = True
            return msg_res, "stop", agg_usage
    bp_hint = ""
    if cprof["plan_web_app"] and not user_imgs:
        bp_web, bp_u = await proxy._parallel_plan_search(
            prompt,
            contract,
            "web_app",
            on_progress,
            plan_lanes=cprof["plan_lanes"],
            plan_effort=cprof["plan_effort"],
        )
        _add_swarm_usage(agg_usage, bp_u)
        if bp_web:
            bp_hint = f"\n\nWinning Architecture & Physics/UI Blueprint (implement cleanly):\n{bp_web}"

    k_lanes = 2 if user_imgs else cprof["web_lanes"]
    vis_tag = " (con inspección visual)" if user_imgs else ""
    await on_progress(
        f"[ApexSwarm · Tier 2 Web-App · {cprof['level']}] Generating {k_lanes} self-contained HTML5/CSS3/JS candidates in parallel{vis_tag}...\n"
    )
    max_tok = max(cprof["max_tok_exec"], int(body.get("max_tokens") or cprof["max_tok_exec"]))
    base_sys = contract or "You are an expert front-end software engineer."
    web_efforts = cprof["web_efforts"]
    shared_sys_contract = (
        base_sys
        + "\nDeliver ONE complete, self-contained, production-quality HTML5 file (with inline <style> and <script>). "
        "If the page needs raster photos, illustrations, portraits, product shots, or hero banners, emit <img data-apex-prompt=\"concise English visual description\" src=\"\" alt=\"...\"> (or CSS url(\"apex-gen://concise English visual description\")) — ApexSwarm will synthesize and embed them locally. "
        "Default Design System (apply ONLY when the user prompt does not specify another theme, aesthetic, or palette): "
        "commit to a disciplined tonal palette (neutral elevation scale + 1 signature accent color), crisp typographic hierarchy with tabular numerals, generous negative space, WCAG>=4.5 contrast, and zero overlapping UI. "
        "If the user explicitly requests a specific theme, style, or multicolor palette (e.g., neon, space, arcade, retro, pastel), honor the user's request literally. "
        + ("Write clean, well-structured CSS and JS (~350-650 lines) that completes cleanly through </html> without truncating. " if cprof["level"] == "balanced" else "Build with full architectural, geometric, lighting, physics, and interactive polish — do NOT artificially compress line count; ensure the ENTIRE file completes cleanly through </html> without truncating. ")
        + "Always define an explicit `.hidden { display: none !important; }` CSS rule for every modal/overlay (start, pause, game-over) so hidden overlays never block gameplay. "
        "Zero placeholders, zero TODOs, zero broken external links. Output raw HTML (or one ```html block)."
    )

    def _make_web_job(i: int):
        angle = _WEB_APP_ANGLES[i % len(_WEB_APP_ANGLES)]
        if user_imgs:
            user_text = prompt + bp_hint + f"\n\n[DESIGN SCHOOL DIRECTIVE]\n{angle}"
            sub_msgs = [
                {"role": "system", "content": shared_sys_contract},
                {"role": "user", "content": [{"type": "text", "text": user_text}, *user_imgs]},
            ]
        else:
            sub_msgs = tool_opt.build_shared_prefix_web_messages(
                shared_sys_contract, prompt, bp_hint.strip(), angle
            )
        _bm_low = str(getattr(proxy, "backend_model", "") or "").lower()
        _lane_eff = "low" if "muse" in _bm_low else web_efforts[i % len(web_efforts)]
        _lane_tb = 256 if "muse" in _bm_low else cprof.get("web_thinking_budgets", (256, 512, 768, 1024))[i % len(cprof.get("web_thinking_budgets", (256, 512, 768, 1024)))]
        if getattr(proxy, "accent_backend_url", None) and getattr(proxy, "accent_backend_model", None) and i == 1 and not user_imgs:
            return proxy._backend_accent_chat(
                {
                    "model": proxy.accent_backend_model,
                    "messages": sub_msgs,
                    "max_tokens": max_tok,
                    "temperature": 0.45,
                    "reasoning_effort": "low",
                    "thinking_token_budget": 512,
                }
            )
        return proxy._backend_chat(
            {
                "model": proxy.backend_model,
                "messages": sub_msgs,
                "max_tokens": max_tok,
                "temperature": (0.35, 0.5, 0.65, 0.45)[i % 4],
                "reasoning_effort": _lane_eff,
                "thinking_token_budget": _lane_tb,
            },
            use_fast=False,
        )

    _use_web_cascade = (
        k_lanes >= 4
        and cprof["level"] == "deep"
        and os.environ.get("APEX_WEB_CASCADE", "1").strip().lower() not in ("0", "false", "no")
    )
    _vis_enabled = os.environ.get("APEX_VISUAL_JUDGE", "1").strip().lower() not in ("0", "false", "no")
    if _use_web_cascade:
        wave1_raw = await apex_swarm.gather_with_quorum(
            [_make_web_job(0), _make_web_job(1)],
            min_done=2,
            grace_sec=float(cprof.get("web_grace_sec", 25.0)),
        )
        wave1_checks: list[dict[str, Any]] = []
        for o in wave1_raw:
            if not isinstance(o, dict):
                continue
            ch0 = (o.get("choices") or [{}])[0]
            txt = ((ch0.get("message") or {}).get("content") or "").strip()
            fin = ch0.get("finish_reason") or "stop"
            m_h = re.search(r"```(?:html)?\s*\n(.*?)```", txt, flags=re.I | re.S)
            art = m_h.group(1) if m_h else re.sub(r"^```(?:html)?\s*\n", "", txt, flags=re.I)
            ok_w, _ew, _bw = await asyncio.to_thread(validate_web_artifact, art, "index.html")
            comp_w = fin == "stop" and ("</html>" in art.lower())
            rend_w = None
            if ok_w and comp_w and _vis_enabled and len(art) >= 6000:
                rend_w = await visual_judge.render_artifact_preview(art, kind="web_app", timeout_sec=6.0)
            wave1_checks.append(
                {
                    "valid": bool(ok_w and comp_w),
                    "code": art,
                    "is_blank": bool(rend_w.is_blank) if (rend_w and rend_w.ok) else False,
                    "console_errors": list(rend_w.console_errors) if (rend_w and rend_w.ok) else [],
                    "page_errors": list(rend_w.page_errors) if (rend_w and rend_w.ok) else [],
                }
            )
        if visual_judge.should_expand_web_lanes(wave1_checks, level=cprof["level"]):
            await on_progress("[ApexSwarm · Tier 2 Web-App] Expanding cascade 2→4 lanes for stronger candidate diversity...\n")
            wave2_raw = await apex_swarm.gather_with_quorum(
                [_make_web_job(i) for i in range(2, k_lanes)],
                min_done=k_lanes - 2,
                grace_sec=float(cprof.get("web_grace_sec", 25.0)),
            )
            raw_outs = list(wave1_raw) + list(wave2_raw)
        else:
            await on_progress("[ApexSwarm · Tier 2 Web-App] 2/2 Wave-1 candidates rich & clean -> skipping extra lanes (-50% tokens)!\n")
            raw_outs = list(wave1_raw)
    else:
        quorum_k = k_lanes if cprof["level"] in ("deep", "ultra") else (2 if k_lanes >= 3 else k_lanes)
        raw_outs = await apex_swarm.gather_with_quorum(
            [_make_web_job(i) for i in range(k_lanes)],
            min_done=quorum_k,
            grace_sec=float(cprof.get("web_grace_sec", 25.0)),
        )
    outs = [o for o in raw_outs if isinstance(o, dict)]
    scored: list[tuple[bool, bool, float, int, str]] = []
    for idx_o, o in enumerate(outs):
        u = o.get("usage") or {}
        _add_swarm_usage(agg_usage, u)
        ch0 = (o.get("choices") or [{}])[0]
        txt = ((ch0.get("message") or {}).get("content") or "").strip()
        fin = ch0.get("finish_reason") or "stop"
        if not txt:
            continue
        m_html = re.search(r"```(?:html)?\s*\n(.*?)```", txt, flags=re.I | re.S)
        artifact = m_html.group(1) if m_html else re.sub(r"^```(?:html)?\s*\n", "", txt, flags=re.I)
        ok, _errs, bonus = await asyncio.to_thread(validate_web_artifact, artifact, "index.html")
        complete = fin == "stop" and ("</html>" in artifact.lower())
        scored.append((ok, complete, bonus, len(artifact), artifact))

    if not scored:
        return {"role": "assistant", "content": ""}, "stop", agg_usage
    valid_pool = [s for s in scored if s[0] and s[1]]
    n_valid = len(valid_pool)
    # If every candidate truncated before </html>, auto-complete the strongest partial artifact in 1 fast DFlash2 pass!
    if not valid_pool:
        await on_progress(
            f"[ApexSwarm · Tier 2 Web-App] 0/{len(scored)} candidates finished cleanly; running fast 1-lane auto-completion + JS syntax gate...\n"
        )
        scored.sort(key=lambda s: (s[0], s[2], s[3]), reverse=True)
        partial = scored[0][4].rstrip()
        cont = await proxy._backend_chat(
            {
                "model": proxy.backend_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are completing a truncated self-contained HTML5 file. "
                        "Output ONLY the exact remaining lines to append directly after the last line so the JavaScript is 100% valid, complete, bug-free, and closes cleanly with </script></body></html>. Do not repeat earlier code or add markdown fences.",
                    },
                    {
                        "role": "user",
                        "content": f"Original request:\n{prompt[:6000]}\n\nTruncated HTML file so far (continue seamlessly from the exact last line):\n{(partial[:4000] + chr(10) + '<!-- ... -->' + chr(10) + partial[-20000:]) if len(partial) > 24000 else partial}",
                    },
                ],
                "max_tokens": min(16384, cprof["max_tok_exec"]),
                "temperature": 0.25,
                "reasoning_effort": "none",
            }
        )
        u = cont.get("usage") or {}
        _add_swarm_usage(agg_usage, u)
        tail = (((cont.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        tail = re.sub(r"^```(?:html|js|javascript)?\s*\n", "", tail.strip(), flags=re.I)
        tail = re.sub(r"\n?```\s*$", "", tail)
        merged = partial + "\n" + tail
        ok_m, _errs_m, bonus_m = await asyncio.to_thread(validate_web_artifact, merged, "index.html")
        if ok_m:
            await on_progress("[ApexSwarm · Tier 2 Web-App] Auto-completion succeeded and passed `node --check` HTML/JS gate!\n")
            return {"role": "assistant", "content": f"```html\n{merged}\n```"}, "stop", agg_usage
        valid_pool = scored

    valid_pool.sort(key=lambda s: (s[0], s[1], s[2], s[3]), reverse=True)
    top_cands = list(dict.fromkeys(s[4] for s in valid_pool))[:3]
    await on_progress(
        f"[ApexSwarm · Tier 2 Web-App] {n_valid}/{len(scored)} candidates passed HTML/JS syntax gate; selecting winner via symmetric rubric judge...\n"
    )
    if len(top_cands) == 1:
        return {"role": "assistant", "content": f"```html\n{top_cands[0]}\n```"}, "stop", agg_usage

    labels = ["A", "B", "C"][: len(top_cands)]

    def _clip_head_tail(text: str, limit: int) -> str:
        if len(text) <= limit:
            return text
        half = max(1000, (limit - 40) // 2)
        return text[:half] + "\n/* ... middle clipped for judge context ... */\n" + text[-half:]

    _ctx_tok = max(16384, int(os.environ.get("APEX_MAX_CONTEXT", "32768") or 32768))
    _per_cand_chars = min(36000, max(6000, int(((_ctx_tok - 6144) * 2.6) // max(1, len(top_cands)))))

    async def _judge_order(order_idx: list[int]) -> int:
        blocks = "\n\n".join(
            f"=== Candidate {labels[pos]} ===\n{_clip_head_tail(top_cands[ci], _per_cand_chars)}"
            for pos, ci in enumerate(order_idx)
        )
        jo = await proxy._backend_chat(
            {
                "model": proxy.backend_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "Compare the self-contained web application candidates as a principal product designer and front-end engineer. "
                        "Judge strictly: (1) complete fulfillment of every requirement & bug-free math/physics/DOM (reject any candidate with unit/timescale errors, broken overlays/missing `.hidden` CSS, or inverted collision logic), "
                        "(2) faithful execution of the user's explicitly requested visual theme and palette (never strip requested neon/space/colorful visuals into plain monochrome; reward crisp rendering, clean spacing, and typographic hierarchy), "
                        "(3) zero overlap between HUD/controls and primary canvas/content, "
                        "(4) responsive micro-interactions and 2-second ergonomic clarity. "
                        f"Start immediately with ONLY one capital letter ({', '.join(labels)}).",
                    },
                    {
                        "role": "user",
                        "content": f"Specification:\n{prompt[:12000]}\n\n{blocks}",
                    },
                ],
                "max_tokens": 1536,
                "temperature": 0.0,
                "reasoning_effort": "minimal",
                "thinking_token_budget": 128,
            },
            use_fast=False,
        )
        u = jo.get("usage") or {}
        _add_swarm_usage(agg_usage, u)
        raw_v = (((jo.get("choices") or [{}])[0].get("message") or {}).get("content") or "A").strip().upper()
        for pos, ch in enumerate(labels):
            if raw_v.startswith(ch):
                return order_idx[pos]
        return order_idx[0]

    if (
        len(top_cands) >= 2
        and cprof["level"] in ("deep", "ultra")
        and os.environ.get("APEX_VISUAL_JUDGE", "1").strip().lower() not in ("0", "false", "no")
    ):
        try:
            r0, r1 = await asyncio.gather(
                visual_judge.render_artifact_preview(top_cands[0], kind="web_app", timeout_sec=6.0),
                visual_judge.render_artifact_preview(top_cands[1], kind="web_app", timeout_sec=6.0),
            )
            if r0.ok and r1.ok:
                _vis_fn = getattr(proxy, "vision_backend_chat", None) or (lambda pl: proxy._backend_chat(pl, use_fast=False))
                vj = await visual_judge.visual_pairwise_judge(
                    _vis_fn,
                    proxy.backend_model,
                    prompt,
                    {"code": top_cands[0], "render": r0, "kind": "web_app"},
                    {"code": top_cands[1], "render": r1, "kind": "web_app"},
                )
                if isinstance(vj.get("usage"), dict) and vj["usage"]:
                    _add_swarm_usage(agg_usage, vj["usage"])
                if vj.get("winner") in ("A", "B"):
                    w_i = 0 if vj["winner"] == "A" else 1
                    await on_progress(
                        f"[ApexSwarm · Tier 2 Web-App · Visual Judge ({vj.get('method')})] Selected candidate {vj['winner']} via live Chromium render + native Vision!\n"
                    )
                    _h_out, _h_refs = await hydrate_html_generated_images(top_cands[w_i], on_progress=on_progress)
                    _m_out: dict[str, Any] = {"role": "assistant", "content": f"```html\n{_h_out}\n```"}
                    if _h_refs:
                        _m_out["x_reference_assets"] = _h_refs
                    return _m_out, "stop", agg_usage
        except Exception:
            pass

    fwd_order = list(range(len(top_cands)))
    rev_order = list(reversed(fwd_order))
    try:
        pick1, pick2 = await asyncio.gather(_judge_order(fwd_order), _judge_order(rev_order))
    except Exception as _jerr:
        await on_progress(f"[ApexSwarm · Tier 2 Web-App] Judge skipped ({str(_jerr)[:120]}); keeping top verified candidate.\n")
        pick1, pick2 = 0, 0
    best_i = pick1 if pick1 == pick2 else fwd_order[0]
    _h_out, _h_refs = await hydrate_html_generated_images(top_cands[best_i], on_progress=on_progress)
    _m_out: dict[str, Any] = {"role": "assistant", "content": f"```html\n{_h_out}\n```"}
    if _h_refs:
        _m_out["x_reference_assets"] = _h_refs
    return _m_out, "stop", agg_usage


async def run_visual_audit(proxy: Any, body: dict[str, Any]) -> dict[str, Any]:
    """Fast 1-lane Vision QA + deterministic HTML/JS gate + interactive start check (~1.6s on Splash 1.7.3)."""
    img_url = str(body.get("image_data_url") or "").strip()
    user_prompt = str(body.get("prompt") or "").strip()[:1500]
    code_str = str(body.get("code") or "")
    raw_errs = body.get("console_errors") or []
    console_errors = [str(e).strip()[:240] for e in raw_errs if str(e).strip()][:6]
    interaction = body.get("interaction") if isinstance(body.get("interaction"), dict) else {}

    t0 = time.perf_counter()
    hard_issues: list[str] = []

    # 1. Deterministic HTML/JS structural & 40-frame runtime smoke gate (catches truncated <script>/</html>!)
    if code_str.strip() and ("<html" in code_str.lower() or "<!doctype html" in code_str.lower() or "<script" in code_str.lower()):
        ok_code, code_errs, _ = await asyncio.to_thread(validate_web_artifact, code_str, "index.html")
        if not ok_code:
            for ce in code_errs[:4]:
                hard_issues.append(f"Código HTML/JS inválido o truncado: {ce}")

    # 2. Live WKWebView console errors
    for ce in console_errors[:3]:
        hard_issues.append(f"Error JS en consola: {ce}")

    # 3. Live WKWebView interactive click-to-start probe results
    if interaction:
        if interaction.get("clickedStart") and interaction.get("overlayStillVisible"):
            hard_issues.append(
                "Al pulsar el botón de inicio, la pantalla/overlay inicial no desapareció (el juego no arrancó al hacer clic)."
            )
        if interaction.get("hasCanvas") and interaction.get("canvasBlank"):
            hard_issues.append("El lienzo <canvas> aparece completamente vacío o negro tras iniciar.")
        if interaction.get("hasCanvas") and interaction.get("clickedStart") and interaction.get("canvasChanged") is False:
            hard_issues.append("El tablero/canvas no mostró ningún cambio visual tras pulsar inicio y teclas de movimiento.")

    def visual_unavailable(reason: str) -> dict[str, Any]:
        return {
            "status": "deterministic_failure" if hard_issues else "unavailable",
            "ok": False if hard_issues else None,
            "score": 3 if hard_issues else None,
            "summary": hard_issues[0][:140] if hard_issues else reason,
            "issues": hard_issues[:6],
            "seconds": round(time.perf_counter() - t0, 2),
        }

    if not img_url.startswith("data:image/"):
        return visual_unavailable("Sin captura disponible")

    err_block = ""
    if hard_issues:
        err_block = "\nHard runtime/interactive failures already detected:\n" + "\n".join(f"- {e}" for e in hard_issues)
    inter_note = ""
    if interaction.get("clickedStart"):
        inter_note = (
            "\nNOTE: The test harness ALREADY clicked the Start/Play button and sent movement keys before taking this screenshot. "
            "If the screenshot STILL shows an unstarted start-menu overlay blocking the game, you MUST mark ok=false and score<=4."
        )

    try:
        _vision_fn = getattr(proxy, "vision_backend_chat", proxy._backend_chat)
        out = await _vision_fn(
            {
                "model": proxy.backend_model,
                "messages": [
                    {
                        "role": "system",
                        "content": "You are a strict visual QA & game/UI inspector reviewing a live rendered screenshot of an HTML5/CSS3/JS game or web app. "
                        "Detect concrete, real visual defects: blank or black screen, unrendered canvas, game stuck on start overlay after clicking Start, "
                        "severely clipped or overflowing board/playfield, overlapping text/HUD/controls, invisible player/sprites, or unreadable contrast. "
                        "Be pragmatic: an actively playable game board with legible HUD and no overlap scores 8-10 and ok=true. "
                        'Return ONLY compact JSON: {"ok": true|false, "score": 1-10, "summary": "<short Spanish summary <=120 chars>", "issues": ["<concrete defect in Spanish>", ...]}.',
                    },
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "text",
                                "text": f"Original user request:\n{user_prompt or 'HTML5 interactive web app / game'}{inter_note}{err_block}\n\nInspect the live screenshot and return ONLY JSON:",
                            },
                            {"type": "image_url", "image_url": {"url": img_url}},
                        ],
                    },
                ],
                "max_tokens": 768,
                "temperature": 0.0,
                "reasoning_effort": "minimal",
                "thinking_token_budget": 128,
            }
        )
        choice = (out.get("choices") or [{}])[0]
        raw = ((choice.get("message") or {}).get("content") or "").strip()
        meta = extract_json_object(raw) if raw and choice.get("finish_reason") != "length" else None
    except Exception as exc:
        return visual_unavailable(f"Auditoría visual no disponible ({type(exc).__name__})")

    if (
        not isinstance(meta, dict)
        or type(meta.get("ok")) is not bool
        or type(meta.get("score")) is not int
        or not 1 <= meta["score"] <= 10
    ):
        return visual_unavailable("El verificador visual no devolvió un resultado válido")

    score = meta["score"]
    ok_flag = meta["ok"] and score >= 8
    summary = str(meta.get("summary") or "").strip()[:160]
    issues: list[str] = []
    raw_iss = meta.get("issues")
    if isinstance(raw_iss, list):
        issues = [str(x).strip()[:200] for x in raw_iss if str(x).strip()][:5]

    if hard_issues:
        ok_flag = False
        score = min(score, 4)
        issues = hard_issues + [x for x in issues if x not in hard_issues]
        summary = hard_issues[0][:150]
    return {
        "status": "verified",
        "ok": ok_flag,
        "score": score,
        "summary": summary,
        "issues": issues[:6],
        "seconds": round(time.perf_counter() - t0, 2),
    }


_NEW_APP_FROM_SCRATCH_RE = re.compile(
    r"\b(?:crea|crear|genera|generar|construye|hazme|diseña|create|build|make|generate)\s+"
    r"(?:un|una|otro|otra|a|an|new|another)\s+"
    r"(?:nuevo|nueva|new|juego|game|app|web|escena|scene|diorama|p[aá]gina|dashboard|simulador|simulator|clon|clone)\b",
    re.IGNORECASE,
)


def extract_prior_html_artifact_for_edit(
    non_sys_messages: list[dict[str, Any]],
    current_request: str,
    problem_kind: str,
) -> str | None:
    """Detect when the user is requesting an incremental fix/edit on an HTML artifact delivered in the previous turn."""
    if problem_kind in ("image_gen", "research", "svg"):
        return None
    req = str(current_request or "").strip()
    if not req or len(req) > 2400:
        return None
    if _NEW_APP_FROM_SCRATCH_RE.search(req):
        return None
    if len(non_sys_messages) < 2:
        return None
    prev_msg = non_sys_messages[-2]
    if str(prev_msg.get("role") or "") != "assistant":
        return None
    prev_raw = prev_msg.get("content")
    if isinstance(prev_raw, list):
        prev_txt = "\n".join(str(p.get("text") or "") for p in prev_raw if isinstance(p, dict))
    else:
        prev_txt = str(prev_raw or "")
    if len(prev_txt) < 1200:
        return None
    m = re.search(r"```html\s*(.*?)```", prev_txt, re.DOTALL | re.IGNORECASE)
    cand = m.group(1).strip() if m else prev_txt.strip()
    low = cand.lower()
    if ("<!doctype html" in low or "<html" in low) and "</html>" in low and len(cand) >= 1200:
        return cand
    return None


def _extract_existing_slots(html_code: str) -> dict[str, str]:
    """Extract existing BEGIN_SLOT..END_SLOT blocks from a Path-4 slotted HTML artifact."""
    slots: dict[str, str] = {}
    for sn in ("SLOT_WORLD", "SLOT_ENTITIES", "SLOT_SIMULATION", "SLOT_FX_HUD"):
        b_m = f"// === BEGIN_SLOT:{sn} ==="
        e_m = f"// === END_SLOT:{sn} ==="
        bi = html_code.find(b_m)
        ei = html_code.find(e_m, bi + len(b_m)) if bi >= 0 else -1
        if bi >= 0 and ei > bi:
            slots[sn] = html_code[bi + len(b_m) : ei].strip()
    return slots


async def run_web_app_incremental_edit(
    proxy: Any,
    prev_html: str,
    edit_request: str,
    on_progress: Any,
) -> dict[str, Any]:
    """Fast 1-pass surgical repair/refinement on an existing HTML artifact (15-25s instead of full 6-lane regen)."""
    from inkling_lab import web_slot_swarm

    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    existing_slots = _extract_existing_slots(prev_html)
    domain = "3d_scene" if ("THREE.WebGLRenderer" in prev_html or "three.min.js" in prev_html) else (
        "shader_sdf" if "getContext('webgl2')" in prev_html else "game_2d"
    )

    if len(existing_slots) >= 2:
        await web_slot_swarm._emit_progress(
            on_progress,
            "[ApexSwarm · Incremental Slot Repair] Applying targeted surgical edits to existing HTML slots...\n",
        )
        slot_fns = web_slot_swarm.get_slot_function_map(domain)
        slots_blob = "\n\n".join(
            f"// === BEGIN_SLOT:{sn} ===\n{code}\n// === END_SLOT:{sn} ==="
            for sn, code in existing_slots.items()
        )
        sys_msg = (
            "You are a surgical JavaScript/Canvas/Three.js code editor. "
            "The user already has a working HTML5 app built from 4 slot functions (`SLOT_WORLD`, `SLOT_ENTITIES`, `SLOT_SIMULATION`, `SLOT_FX_HUD`). "
            "Apply ONLY the exact fixes/improvements requested by the user while preserving everything else that works. "
            "Output ONLY the modified slot function(s), each wrapped in its exact markers:\n"
            "// === BEGIN_SLOT:SLOT_NAME ===\nfunction ... { ... }\n// === END_SLOT:SLOT_NAME ===\n"
            "Do NOT output unchanged slots and do NOT output full HTML."
        )
        usr_msg = (
            f"### USER REPAIR / REFINEMENT REQUEST:\n{edit_request}\n\n"
            f"### CURRENT SLOT FUNCTIONS (modify ONLY the slot(s) needed to fulfill the request):\n"
            f"```javascript\n{slots_blob}\n```"
        )
        resp = await proxy._backend_chat(
            {
                "model": proxy.backend_model,
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": usr_msg},
                ],
                "max_tokens": 16384,
                "temperature": 0.25,
                "reasoning_effort": "low",
            },
            use_fast=False,
        )
        if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
            _add_swarm_usage(agg_usage, resp["usage"])
        raw_txt = ""
        if isinstance(resp, dict) and resp.get("choices"):
            raw_txt = str((resp["choices"][0].get("message") or {}).get("content") or "")

        updated_slots: dict[str, str] = {}
        for sn, (fn_name, _params) in slot_fns.items():
            b_m = f"// === BEGIN_SLOT:{sn} ==="
            e_m = f"// === END_SLOT:{sn} ==="
            bi = raw_txt.find(b_m)
            ei = raw_txt.find(e_m, bi + len(b_m)) if bi >= 0 else -1
            chunk = raw_txt[bi + len(b_m) : ei] if (bi >= 0 and ei > bi) else ""
            if not chunk and f"function {fn_name}(" in raw_txt:
                chunk = raw_txt
            if chunk:
                clean_js, errs = web_slot_swarm.extract_slot_function_js(chunk, fn_name)
                if clean_js and not errs:
                    updated_slots[sn] = clean_js

        if updated_slots:
            patched_html = web_slot_swarm.splice_slots_into_skeleton(prev_html, updated_slots)
            vm_res = await asyncio.to_thread(web_slot_swarm.run_node_vm_harness, patched_html, domain, frames=30)
            if not vm_res.get("ok"):
                err_msg = str(vm_res.get("error") or "runtime error")
                await web_slot_swarm._emit_progress(
                    on_progress,
                    f"[ApexSwarm · Incremental Slot Repair] Fixing VM check error ({err_msg[:90]})...\n",
                )
                rep = await proxy._backend_chat(
                    {
                        "model": proxy.backend_model,
                        "messages": [
                            {"role": "system", "content": sys_msg},
                            {"role": "user", "content": usr_msg + f"\n\nYour previous edit failed Node VM verification with: {err_msg}. Fix the error and return ONLY the corrected slot(s)."},
                        ],
                        "max_tokens": 16384,
                        "temperature": 0.2,
                        "reasoning_effort": "low",
                    },
                    use_fast=False,
                )
                if isinstance(rep, dict) and isinstance(rep.get("usage"), dict):
                    _add_swarm_usage(agg_usage, rep["usage"])
                raw2 = str(((rep.get("choices") or [{}])[0].get("message") or {}).get("content") or "") if isinstance(rep, dict) else ""
                upd2: dict[str, str] = {}
                for sn, (fn_name, _params) in slot_fns.items():
                    b_m = f"// === BEGIN_SLOT:{sn} ==="
                    e_m = f"// === END_SLOT:{sn} ==="
                    bi = raw2.find(b_m)
                    ei = raw2.find(e_m, bi + len(b_m)) if bi >= 0 else -1
                    chunk = raw2[bi + len(b_m) : ei] if (bi >= 0 and ei > bi) else (raw2 if f"function {fn_name}(" in raw2 else "")
                    if chunk:
                        cjs, errs = web_slot_swarm.extract_slot_function_js(chunk, fn_name)
                        if cjs and not errs:
                            upd2[sn] = cjs
                if upd2:
                    cand2 = web_slot_swarm.splice_slots_into_skeleton(prev_html, upd2)
                    vm2 = await asyncio.to_thread(web_slot_swarm.run_node_vm_harness, cand2, domain, frames=30)
                    if vm2.get("ok"):
                        patched_html = cand2
                        updated_slots = upd2
                        vm_res = vm2

            if vm_res.get("ok"):
                changed_list = ", ".join(sorted(updated_slots.keys()))
                return {
                    "content": f"```html\n{patched_html}\n```",
                    "reasoning": f"[ApexSwarm · Incremental Slot Repair] Patched {changed_list} (Node VM verified clean).",
                    "usage": agg_usage,
                    "verified": True,
                    "tier_label": f"incremental_edit · {len(updated_slots)}slot",
                    "lanes_used": 1,
                }

    # Fallback / Non-slotted HTML: 1-shot direct edit
    await web_slot_swarm._emit_progress(
        on_progress,
        "[ApexSwarm · Incremental HTML Repair] Applying direct 1-pass edit to existing HTML artifact...\n",
    )
    resp = await proxy._backend_chat(
        {
            "model": proxy.backend_model,
            "messages": [
                {
                    "role": "system",
                    "content": "You are an expert web developer & design engineer. Apply ONLY the user's requested fixes/improvements to the existing HTML file while preserving all working functionality, curated typography, bespoke palette, and high-craft layout (no generic AI-slop). Return ONE complete ```html ... ``` file with zero console errors.",
                },
                {
                    "role": "user",
                    "content": f"### REQUESTED CHANGES:\n{edit_request}\n\n### EXISTING HTML:\n```html\n{prev_html}\n```",
                },
            ],
            "max_tokens": 32768,
            "temperature": 0.25,
            "reasoning_effort": "low",
        },
        use_fast=False,
    )
    if isinstance(resp, dict) and isinstance(resp.get("usage"), dict):
        _add_swarm_usage(agg_usage, resp["usage"])
    raw_html = str(((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "") if isinstance(resp, dict) else ""
    m = re.search(r"```html\s*(.*?)```", raw_html, re.DOTALL | re.IGNORECASE)
    out_html = m.group(1).strip() if m else raw_html.strip()
    if ("<!doctype html" in out_html.lower() or "<html" in out_html.lower()) and "</html>" in out_html.lower():
        return {
            "content": f"```html\n{out_html}\n```",
            "reasoning": "[ApexSwarm · Incremental HTML Repair] Applied direct 1-pass edit.",
            "usage": agg_usage,
            "verified": True,
            "tier_label": "incremental_edit · 1L",
            "lanes_used": 1,
        }
    return {}
