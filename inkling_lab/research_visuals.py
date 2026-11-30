"""Parallel Specialist Visual-Asset Swarm for Deep Research HTML5 Reports.

Generates bespoke, publication-grade visual assets concurrently with Phase 2
analysis (`0.0s` added wall time):
  1. SVG Schematic / Architecture Diagram Specialist (`{{VISUAL_DIAGRAM}}`)
  2. SVG Data-Viz / Timeline Chart Specialist (`{{VISUAL_CHART}}`)
  3. Optional Local Editorial Hero Illustration (`{{VISUAL_HERO}}` via cached `mflux` FLUX.2-klein)

All visuals inherit the active Art Director palette & native editorial typography,
and are deterministically injected into the final HTML5 dossier via safe slot
placeholders (zero base64 or SVG corruption during HTML typesetting).
"""

from __future__ import annotations

import asyncio
import html
import json
import os
import re
from typing import Any


def _palette_from_art_dir(art_dir: dict[str, Any] | None) -> dict[str, str]:
    pal = (art_dir or {}).get("palette") if isinstance(art_dir, dict) else None
    if isinstance(pal, dict) and pal.get("bg") and pal.get("ink"):
        return {
            "bg": str(pal.get("bg") or "#F7F5F0"),
            "surface": str(pal.get("surface") or "#FFFFFF"),
            "ink": str(pal.get("ink") or "#1A1A1A"),
            "accent": str(pal.get("accent") or "#990F3D"),
            "accent2": str(pal.get("accent2") or "#0D7680"),
        }
    return {
        "bg": "#F7F5F0",
        "surface": "#FFFFFF",
        "ink": "#1A1A1A",
        "accent": "#990F3D",
        "accent2": "#0D7680",
    }


def _extract_svg_fragment(raw: str) -> str:
    txt = (raw or "").strip()
    m = re.search(r"<svg\b[^>]*>.*?</svg>", txt, flags=re.S | re.I)
    if not m:
        return ""
    svg = m.group(0).strip()
    if len(svg) < 120 or "<script" in svg.lower():
        return ""
    # Ensure responsive width inside HTML editorial figures
    if "style=" not in svg[:180].lower():
        svg = re.sub(r"<svg\b", '<svg style="width:100%;height:auto;display:block;"', svg, count=1, flags=re.I)
    return svg


async def plan_visual_assets(
    prompt: str,
    web_block: str,
    art_dir: dict[str, Any] | None,
    proxy: Any,
) -> dict[str, dict[str, str]]:
    """Ask a fast visual editor which bespoke visuals (diagram, chart, hero_image) elevate this report."""
    if proxy is None or not hasattr(proxy, "_backend_chat"):
        return {}
    if os.environ.get("PYTEST_CURRENT_TEST") or os.environ.get("APEX_RESEARCH_VISUALS", "1").strip().lower() in ("0", "false", "no", "off"):
        return {}

    sys_msg = (
        "You are the Visual Editor of an executive intelligence publication (Financial Times / The Economist / Nature). "
        "Given the research topic and live sources, plan 2-3 high-value visual elements that genuinely clarify complex "
        "mechanisms, quantitative data/timelines, and editorial framing.\n"
        "Return ONLY valid JSON with optional keys:\n"
        '- "diagram": {"title": "...", "caption": "...", "brief": "exact nodes, arrows, and conceptual flow to draw in an editorial SVG schematic"}\n'
        '- "chart": {"title": "...", "caption": "...", "brief": "exact real numbers, dates, or comparison categories strictly from the provided sources (NEVER invent fake statistics) to plot in a clean SVG chart or timeline"}\n'
        '- "hero_image": {"title": "...", "caption": "...", "image_prompt": "concise English editorial illustration prompt (abstract geometric/editorial print/architectural photography style, NO text, NO letters, NO watermarks) matching the article palette"}\n'
        "Match title and caption language to the user's request. Return ONLY JSON."
    )
    try:
        out = await proxy._backend_chat(
            {
                "model": getattr(proxy, "backend_model", ""),
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {
                        "role": "user",
                        "content": (
                            f"User request: {prompt[:1200]}\n"
                            f"Art direction: {json.dumps(art_dir or {}, ensure_ascii=False)[:400]}\n"
                            f"Live sources excerpt:\n{(web_block or '')[:4500]}"
                        ),
                    },
                ],
                "max_tokens": 1100,
                "temperature": 0.35,
                "reasoning_effort": "none",
            },
            use_fast=bool(getattr(proxy, "is_hybrid", False)),
        )
        raw = (((out.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        m = re.search(r"\{.*\}", raw, re.S)
        data = json.loads(m.group(0)) if m else None
        out_plan: dict[str, dict[str, str]] = {}
        if isinstance(data, dict):
            for k in ("diagram", "chart", "hero_image"):
                v = data.get(k)
                if isinstance(v, dict):
                    brief = str(v.get("brief") or v.get("description") or v.get("image_prompt") or v.get("prompt") or "").strip()
                    if brief:
                        norm_v = {str(sk): str(sv).strip() for sk, sv in v.items() if sv}
                        if k == "hero_image":
                            norm_v.setdefault("image_prompt", brief)
                        else:
                            norm_v.setdefault("brief", brief)
                        out_plan[k] = norm_v
        if out_plan:
            return out_plan
    except Exception:
        pass
    # Guaranteed fallback plan (schematic diagram + comparative data/timeline chart)
    short_topic = re.sub(r"\s+", " ", (prompt or "").strip())[:180]
    return {
        "diagram": {
            "title": "Esquema técnico y flujo causal",
            "caption": "Arquitectura conceptual, mecanismos clave y cadena de impacto.",
            "brief": f"Clean editorial architecture and causal flow schematic illustrating the core technical mechanisms and mitigation path for: {short_topic}",
        },
        "chart": {
            "title": "Cronología y matriz comparativa de impacto",
            "caption": "Hitos verificados y comparación de vectores de riesgo e impacto.",
            "brief": f"Clean editorial timeline and structured comparative bar/matrix chart grounded strictly in the verified facts and dates for: {short_topic}",
        },
    }


async def _generate_svg_specialist(
    kind: str,
    spec: dict[str, str],
    web_block: str,
    art_dir: dict[str, Any] | None,
    proxy: Any,
) -> dict[str, str] | None:
    """Dedicated SVG Diagram or Data-Viz Chart Specialist Agent."""
    pal = _palette_from_art_dir(art_dir)
    is_chart = kind == "chart"
    vb = "0 0 880 350" if is_chart else "0 0 880 380"
    role_desc = (
        "Data-Visualization SVG Specialist (Financial Times / Economist / Tufte quality)"
        if is_chart
        else "Editorial Technical Diagram & Architecture SVG Specialist (Stripe Press / Nature quality)"
    )
    sys_msg = (
        f"You are a {role_desc}. Output ONLY a single self-contained, crisp, publication-grade `<svg viewBox=\"{vb}\" xmlns=\"http://www.w3.org/2000/svg\">...</svg>`.\n"
        "STRICT VISUAL CRAFT RULES:\n"
        f"- Exact Palette: canvas/surface `{pal['surface']}` (or `{pal['bg']}`), primary ink `{pal['ink']}`, primary accent `{pal['accent']}`, secondary accent `{pal['accent2']}`, subtle hairline dividers at 18% ink opacity.\n"
        "- Typography: use crisp native fonts (`\"Avenir Next\", -apple-system, sans-serif` and `\"SF Mono\", ui-monospace, monospace` for numbers/labels). NEVER clip or overlap text; keep comfortable padding (at least 24px margin inside viewBox) and generous spacing between boxes/labels.\n"
        "- No external images, no `<script>`, no dark-navy AI slop, no emojis.\n"
        + (
            "- Ground EVERY plotted number, year, and label STRICTLY in the provided brief & live sources (if exact series are sparse, build a crisp proportional timeline, risk matrix, or resource-reduction comparison chart using verified figures only)."
            if is_chart
            else "- Build a clean multi-stage flow, layered architecture, or causal comparison diagram using crisp rounded/sharp geometric boxes, directional `<marker>` arrows, clear stage badges, and concise 2-5 word labels."
        )
        + "\nOutput ONLY the raw `<svg>...</svg>` element with zero markdown fences or commentary."
    )
    user_msg = (
        f"Title: {spec.get('title', '')}\n"
        f"Caption: {spec.get('caption', '')}\n"
        f"Visual Brief: {spec.get('brief', '')}\n"
        + (f"\nVerified Live Sources (for exact figures/dates):\n{web_block[:3500]}" if is_chart and web_block else "")
    )
    try:
        out = await proxy._backend_chat(
            {
                "model": getattr(proxy, "backend_model", ""),
                "messages": [
                    {"role": "system", "content": sys_msg},
                    {"role": "user", "content": user_msg},
                ],
                "max_tokens": 2600,
                "temperature": 0.25,
                "reasoning_effort": "none",
            },
            use_fast=bool(getattr(proxy, "is_hybrid", False)),
        )
        raw = (((out.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        svg = _extract_svg_fragment(raw)
        if not svg:
            return None
        return {
            "kind": kind,
            "slot": "{{VISUAL_CHART}}" if is_chart else "{{VISUAL_DIAGRAM}}",
            "title": spec.get("title", ""),
            "caption": spec.get("caption", ""),
            "markup": svg,
        }
    except Exception:
        return None


async def _generate_editorial_hero_image(
    spec: dict[str, str],
    art_dir: dict[str, Any] | None,
) -> dict[str, str] | None:
    """Optional local editorial illustration via cached mflux (`FLUX.2-klein`) — never stalls on cold downloads."""
    if os.environ.get("APEX_RESEARCH_HERO_IMAGE", "1").strip().lower() in ("0", "false", "no", "off"):
        return None
    img_prompt = (spec.get("image_prompt") or "").strip()
    if not img_prompt:
        return None
    try:
        from inkling_lab import visual_ref_gen  # noqa: PLC0415
        rg = visual_ref_gen.VisualRefGenerator()
        if not rg.is_available():
            return None
        # Only generate if model weights are ALREADY cached locally (zero surprise 10 GB stall!)
        if not getattr(rg.resolved_model, "from_local_cache", False):
            return None
        pal = _palette_from_art_dir(art_dir)
        styled_prompt = (
            f"Editorial magazine header illustration, {img_prompt}, "
            f"cohesive refined color palette inspired by {pal['bg']}, {pal['ink']}, {pal['accent']}, {pal['accent2']}, "
            "clean composition, museum print quality, zero text, zero letters, zero watermark"
        )
        asset = await asyncio.wait_for(
            rg.generate_image(styled_prompt, width=768, height=448, steps=4, release_after=True),
            timeout=45.0,
        )
        if asset is None or not getattr(asset, "data_b64", ""):
            return None
        import base64  # noqa: PLC0415
        png_bytes = base64.b64decode(asset.data_b64)
        mime, jpg_b64, w, h = visual_ref_gen.encode_png_to_jpeg_b64(png_bytes, quality=84)
        data_url = f"data:{mime};base64,{jpg_b64}"
        alt = html.escape(spec.get("title") or "Editorial illustration")
        img_tag = (
            f'<img src="{data_url}" alt="{alt}" width="{w or 768}" height="{h or 448}" '
            'style="width:100%;height:auto;display:block;border-radius:4px;object-fit:cover;" />'
        )
        return {
            "kind": "hero_image",
            "slot": "{{VISUAL_HERO}}",
            "title": spec.get("title", ""),
            "caption": spec.get("caption", ""),
            "markup": img_tag,
        }
    except Exception:
        return None


async def build_research_visuals(
    prompt: str,
    web_block: str,
    art_dir: dict[str, Any] | None,
    proxy: Any,
    on_progress=None,
) -> dict[str, dict[str, str]]:
    """Plan and generate bespoke SVG diagram, SVG data chart, and optional local hero illustration in parallel."""
    plan = await plan_visual_assets(prompt, web_block, art_dir, proxy)
    if not plan:
        return {}

    if callable(on_progress):
        names = ", ".join(plan.keys())
        r = on_progress(f"[ApexSwarm · Visual Specialists] Generating bespoke visual assets in parallel ({names})...\n")
        if asyncio.iscoroutine(r):
            await r

    tasks = []
    if "diagram" in plan:
        tasks.append(_generate_svg_specialist("diagram", plan["diagram"], web_block, art_dir, proxy))
    if "chart" in plan:
        tasks.append(_generate_svg_specialist("chart", plan["chart"], web_block, art_dir, proxy))
    if "hero_image" in plan:
        tasks.append(_generate_editorial_hero_image(plan["hero_image"], art_dir))

    results = await asyncio.gather(*tasks, return_exceptions=True)
    rendered: dict[str, dict[str, str]] = {}
    for res in results:
        if isinstance(res, dict) and res.get("slot") and res.get("markup"):
            rendered[res["slot"]] = res

    if rendered and callable(on_progress):
        r2 = on_progress(f"[ApexSwarm · Visual Specialists] Ready: {', '.join(v['kind'] for v in rendered.values())}.\n")
        if asyncio.iscoroutine(r2):
            await r2
    return rendered


def format_visual_slot_instructions(rendered: dict[str, dict[str, str]]) -> str:
    """Describe available `{{VISUAL_*}}` placeholders for Phase 3 HTML5 typesetting."""
    if not rendered:
        return ""
    lines = [
        "[BESPOKE VISUAL ASSETS READY FOR SLOT INJECTION]",
        "Specialist visual agents have ALREADY generated bespoke, high-craft visuals matching your palette.",
        "Embed each exact placeholder token below on its own line inside the appropriate `<section>` of the HTML5 report "
        "(they will be replaced automatically with complete `<figure>` elements — do NOT redraw or modify the tokens):",
    ]
    for slot, item in rendered.items():
        lines.append(f"- `{slot}` ({item['kind']}): **{item.get('title', '')}** — {item.get('caption', '')}")
    lines.append("Reference these figures explicitly in your analytical prose (e.g. 'Como se observa en el esquema...' / 'Según el gráfico...').")
    return "\n".join(lines)


def _wrap_figure(item: dict[str, str]) -> str:
    title = html.escape(item.get("title") or "")
    caption = html.escape(item.get("caption") or "")
    label_parts = []
    if title:
        label_parts.append(f"<strong>{title}</strong>")
    if caption:
        label_parts.append(caption)
    figcap = (
        f'<figcaption style="margin-top:0.65rem;font-size:0.84rem;opacity:0.78;line-height:1.45;">'
        + (" — ".join(label_parts))
        + "</figcaption>"
        if label_parts
        else ""
    )
    return (
        '\n<figure class="apex-visual-figure" '
        'style="margin:1.75rem 0;padding:1rem;border:1px solid rgba(128,128,128,0.22);border-radius:6px;background:rgba(128,128,128,0.03);">\n'
        f"{item['markup']}\n"
        f"{figcap}\n"
        "</figure>\n"
    )


def inject_visual_slots(html_text: str, rendered: dict[str, dict[str, str]]) -> str:
    """Deterministically substitute `{{VISUAL_*}}` placeholders with generated `<figure>` blocks."""
    if not html_text or not rendered:
        return html_text
    out = html_text
    unplaced: list[str] = []
    for slot, item in rendered.items():
        fig = _wrap_figure(item)
        if slot in out:
            out = out.replace(slot, fig)
        else:
            unplaced.append(fig)

    if unplaced:
        extra_block = "\n".join(unplaced)
        if "</main>" in out:
            out = out.replace("</main>", f"\n{extra_block}\n</main>", 1)
        elif "</body>" in out:
            out = out.replace("</body>", f"\n{extra_block}\n</body>", 1)
        else:
            out = out + "\n" + extra_block
    return out
