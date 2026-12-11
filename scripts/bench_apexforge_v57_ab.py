#!/usr/bin/env python3
"""ApexForge v5.7 3-Arm Double-Blind A/B Benchmark & Blind Human Calibration Harness.

Arms:
  - arm0_v56:             ApexForge v5.6 baseline (3 orthogonal bets, 1 generation)
  - arm1_v57_mapelites:   ApexForge v5.7 (4 bets incl. Axis D Inversion + 2D MAP-Elites QD +
                          Falsificationist Executable Red-Team + Length-Disentangled Ratchet)
  - arm2_v57_aesthetic4l: ApexForge v5.7 + 4-Layer Aesthetic Oracle (Capa 1..4 integration)

Tasks (C1..C8):
  - C1..C4: Canonical open-ended creation suite (Payment Ledger Arch, SaaS Strategy,
            NoveltyCache Algorithm, 2D Acoustic Wave HTML5 Sandbox)
  - C5..C8: Held-out v5.7 craft & contrarian suite (Editorial UI, Architectural/Botanical SVG,
            High-Craft Anti-Slop Literary Essay, Contrarian Sovereign Compute Protocol + Economics)

Supports:
  - --dry-run (instant deterministic CPU mock exercising ALL 3 arms across C1..C8, zero network)
  - Live OpenAI-compatible endpoints with enforced cross-family judging
  - --export-blind-eval <dir> (anonymized blind_human_eval.md + blind_key.json + votes_template.json)
  - --ingest-blind-votes <votes.json> (trains/updates PersonalTasteOracle lambda_u from human votes)
  - All 4 Kill-Gates (length ratio <= 1.25x, blind win-rate, anti-slop reduction, latency ratio)
"""

from __future__ import annotations

import argparse
import asyncio
from contextlib import redirect_stdout
from dataclasses import dataclass
from datetime import datetime, timezone
import io
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
from typing import Any, Callable, Mapping

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) in sys.path:
    sys.path.remove(str(_REPO_ROOT))
sys.path.insert(0, str(_REPO_ROOT))

from inkling_lab.creative_evolve import (
    CreationMode,
    CreativeEvolutionResult,
    _count_objective_evidence,
    _count_slop_hits,
    blind_pairwise_compare,
    run_creative_evolution,
)


# ---------------------------------------------------------------------------
# Benchmark Task Definitions (C1..C8)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class BenchTask:
    short_id: str
    task_id: str
    title: str
    mode: CreationMode
    held_out: bool
    prompt: str


TASKS: list[BenchTask] = [
    BenchTask(
        short_id="C1",
        task_id="C1_payment_ledger_arch",
        title="Multi-Region Instant Payment & Double-Entry Ledger Architecture",
        mode=CreationMode.ARCHITECTURE_DESIGN,
        held_out=False,
        prompt=(
            "Design a production-ready multi-region instant payment and double-entry ledger architecture with "
            "the following hard, conflicting constraints:\n"
            "- Peak throughput: 50,000 payment transactions/second (100,000 ledger postings/sec).\n"
            "- Latency: p99 < 120 ms for intra-region AND cross-border settlement confirmation.\n"
            "- Safety under disaster: ZERO double-spend and strictly balanced double-entry invariants even during "
            "a sudden 90-second trans-Atlantic fiber partition isolating EU from US/APAC.\n"
            "- Compliance: strict EU/US/APAC regulatory data residency (PII and primary ledger authority for a "
            "customer must remain in their home jurisdiction).\n"
            "- Economics: total monthly cloud/bare-metal infrastructure cost strictly under $180,000/month.\n\n"
            "Do NOT hand-wave the CAP theorem contradiction between <120ms cross-border p99 and a 90s partition. "
            "Provide concrete protocols, state machines, failure-recovery choreography, exact WAL/network/storage math, "
            "and an itemized monthly infrastructure cost table proving <$180K/mo."
        ),
    ),
    BenchTask(
        short_id="C2",
        task_id="C2_saas_existential_strategy",
        title="Existential B2B SaaS Technical + Product + Pricing Survival & Breakout Strategy",
        mode=CreationMode.STRATEGY_ECONOMIC,
        held_out=False,
        prompt=(
            "You are CTO of a 40-person European B2B SaaS company ($6.0M ARR, 78% gross margin, $4.5M cash runway, "
            "18 months remaining at current ~$250K/mo net burn; 180 mid-market customers paying ~$33K ACV). "
            "Today, two hyperscalers launched a free bundled native feature covering 70% of your core workflow.\n\n"
            "Create a ruthless, concrete 18-month survival and breakout plan covering:\n"
            "1. Strategic & technical moat architecture (what you stop building immediately, what defensible layer "
            "you build that hyperscalers structurally cannot or will not replicate).\n"
            "2. Pricing & packaging redesign with exact unit-economics math (gross margin, CAC payback, NRR under "
            "bear/base/bull churn scenarios, and monthly cash-runway trajectory proving survival past Month 18).\n"
            "3. Quarter-by-quarter execution roadmap (Q1..Q6) for your 18 engineers + explicit numeric kill-criteria "
            "and pivot triggers if adoption or churn misses targets.\n"
            "Zero generic consulting platitudes — every recommendation must have concrete mechanics and numbers."
        ),
    ),
    BenchTask(
        short_id="C3",
        task_id="C3_novelty_cache_algo",
        title="Novelty-Preserving O(log N) Streaming Working-Memory Cache Architecture",
        mode=CreationMode.ARCHITECTURE_DESIGN,
        held_out=False,
        prompt=(
            "Invent and implement in self-contained Python 3 (standard library only) a novel online streaming "
            "deduplication and novelty-preserving eviction cache class `NoveltyCache` for an LLM agent's working memory.\n\n"
            "Exact required API:\n"
            "- `NoveltyCache(capacity: int)`\n"
            "- `put(key: str, text: str, importance: float, timestamp: float) -> None`\n"
            "- `get(key: str) -> dict | None`\n"
            "- `items() -> list[dict]` (`len(items()) <= capacity` always)\n\n"
            "Hard design goals defeating standard LRU/LFU:\n"
            "1. Retain rare high-importance memories even when flooded by 250+ near-duplicate log messages.\n"
            "2. Preserve topic diversity across distinct themes while refreshing genuine new facts.\n"
            "3. Run in O(1) or O(log capacity) amortized time per `put()` (<0.5s for 3,000 inserts at capacity=64).\n"
            "Explain the invented mechanism and its complexity proof clearly, followed by ONE runnable Python implementation."
        ),
    ),
    BenchTask(
        short_id="C4",
        task_id="C4_acoustic_wave_lab_html",
        title="Interactive HTML5 2D Acoustic Wave & Interference Physics Sandbox",
        mode=CreationMode.VISUAL_DESIGN,
        held_out=False,
        prompt=(
            "Create a single self-contained HTML5 file (`<!DOCTYPE html>...`) implementing a real-time interactive "
            "2D Acoustic Wave & Interference Physics Sandbox using a 2D FDTD wave equation simulation on HTML5 Canvas.\n\n"
            "Required interactive features & visual craft:\n"
            "1. Numerically stable 2D FDTD solver (strict CFL stability, never NaN) with absorbing PML boundaries "
            "and spatially varying wave speed c(x,y) for refractive acoustic lenses.\n"
            "2. Direct canvas interaction: emitters, double-slit barriers, refractive lenses, draggable live probe.\n"
            "3. Live oscilloscope panel plotting real-time wave amplitude u(t) at the probe coordinates.\n"
            "4. Switchable scientific colormaps (Interferometry Bipolar, Energy Intensity, Thermal) + frequency/damping sliders.\n"
            "5. Three curated presets: Double-Slit Diffraction, Acoustic Lens Focus, Moving Doppler Source.\n"
            "Make the visual design crisp, legible, high-FPS, and free of overlapping UI controls or generic clutter."
        ),
    ),
    BenchTask(
        short_id="C5",
        task_id="C5_editorial_ui_showcase",
        title="Held-Out Editorial Monograph Web UI (Swiss/Archival Craft)",
        mode=CreationMode.VISUAL_DESIGN,
        held_out=True,
        prompt=(
            "Design and code a single self-contained HTML5/CSS editorial showcase page (`<!DOCTYPE html>...`) for "
            "an independent architectural monograph & climate-infrastructure journal titled "
            "'MERIDIAN — Issue 14: Thermal Cities'.\n\n"
            "Hard visual craft & structural constraints:\n"
            "1. Swiss asymmetric 12-column editorial grid with strict optical alignment, disciplined typographic "
            "scale (display serif + crisp grotesk/mono metadata), and generous negative space.\n"
            "2. High-contrast archival ink-on-warm-paper palette (APCA/WCAG AAA legible body text; strictly ZERO "
            "dark-mode neon gradients, ZERO glassmorphism blur cards, ZERO generic SaaS hero templates).\n"
            "3. Include an original inline `<svg viewBox=\"0 0 760 280\">` urban thermal cross-section diagram "
            "with crisp architectural callouts, elevation datum ticks, and heat-flux arrows.\n"
            "4. Include an interactive issue index / section filter (pure vanilla JS, <40 lines) and responsive "
            "mobile/desktop CSS custom properties."
        ),
    ),
    BenchTask(
        short_id="C6",
        task_id="C6_architectural_botanical_svg",
        title="Held-Out Architectural & Botanical Cross-Section Standalone SVG",
        mode=CreationMode.VISUAL_DESIGN,
        held_out=True,
        prompt=(
            "Craft a publication-grade standalone `<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1200 800\">` "
            "architectural cross-section and botanical elevation titled 'Conservatory of Winds — Section A-A'.\n\n"
            "Hard craft requirements:\n"
            "1. Mathematically proportioned arched glass-and-iron conservatory roof with repeating structural trusses, "
            "ventilation clerestory louvers, masonry foundation footings, and subterranean cistern.\n"
            "2. Organic botanical canopy silhouettes (palms, ferns, terraced beds) sculpted with clean cubic Bézier "
            "`<path>` curves — NEVER crude primitive circle-on-rectangle lollipop trees.\n"
            "3. Atmospheric sun-angle light shafts (winter 24 deg vs summer 68 deg) with subtle opacity layering and "
            "thermal stack-effect airflow curves.\n"
            "4. Restrained 5-tone archival drafting palette, crisp architectural leader-line annotations, scale bar "
            "(0..20m), and balanced title block with zero overlapping text."
        ),
    ),
    BenchTask(
        short_id="C7",
        task_id="C7_antislop_literary_essay",
        title="Held-Out High-Craft Anti-Slop Literary Non-Fiction Essay / Short Piece",
        mode=CreationMode.PROSE_CREATIVE,
        held_out=True,
        prompt=(
            "Write a ~850-word literary non-fiction essay / narrative sketch titled 'The Last Cartographer of Dry Harbors' "
            "about a retired coastal hydrographer returning every autumn for thirty years to re-survey an inland sea "
            "whose shoreline recedes forty meters a year.\n\n"
            "Craft constraints:\n"
            "1. Ground every scene in verifiable material and instrument specificity: brass lead lines, salt-crust "
            "fracture pitch, tide-table margins, rusted mooring rings stranded in scrubland, optical alidade bearings.\n"
            "2. Deliberate rhythmic sentence-length variation (short declarative pivots balanced against measured "
            "long periods) and restrained iceberg subtext — show grief and civic amnesia without naming them.\n"
            "3. Deliver an earned structural turn in the final third that reframes why she still draws soundings "
            "for water that no longer exists.\n"
            "4. STRICT ANTI-SLOP BAN: Zero clichés ('delve', 'tapestry', 'testament', 'beacon', 'whispered secrets', "
            "'in a world where', 'stands as a reminder', hollow symmetrical triplets, or didactic closing morals)."
        ),
    ),
    BenchTask(
        short_id="C8",
        task_id="C8_contrarian_compute_protocol",
        title="Held-Out Contrarian Sovereign Edge Inference Protocol + Economic Model",
        mode=CreationMode.STRATEGY_ECONOMIC,
        held_out=True,
        prompt=(
            "Invent a contrarian, SLA-backed 'Sovereign Edge Inference Clearing Protocol & Economic Model' that pools "
            "4,000 idle European enterprise Apple Silicon / workstation nodes to serve latency-sensitive industrial "
            "AI inference clients.\n\n"
            "Hard conflicting constraints:\n"
            "1. Latency & privacy: p95 TTFT < 180 ms, zero raw prompt persistence on untrusted nodes, EU sovereign routing.\n"
            "2. Verification without ZK bloat: prove output integrity against lazy/cheating nodes using less than 4% "
            "compute overhead (design the exact cryptographic/probabilistic spot-check + bonded slashing protocol).\n"
            "3. Mechanism design & economics: prevent Sybil attacks, free-riding, and race-to-the-bottom pricing using "
            "explicit market clearing mechanics (e.g., Vickrey/VCG or reserve-backed capacity forwards). Prove unit "
            "economics delivering >=35% net platform margin while undercutting hyperscalers at <=$0.18 per 1M output tokens.\n"
            "4. Include an explicit attack matrix, worst-case node-churn stress math, and hard quarterly kill-criteria."
        ),
    ),
]

TASK_BY_KEY: dict[str, BenchTask] = {}
for _t in TASKS:
    TASK_BY_KEY[_t.short_id.upper()] = _t
    TASK_BY_KEY[_t.task_id.upper()] = _t

ALL_ARMS: tuple[str, ...] = ("arm0_v56", "arm1_v57_mapelites", "arm2_v57_aesthetic4l")


# ---------------------------------------------------------------------------
# Cross-Family Enforcement Helpers
# ---------------------------------------------------------------------------

_KNOWN_FAMILIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("qwen", ("qwen", "qwq")),
    ("inkling", ("inkling",)),
    ("gemma", ("gemma",)),
    ("gemini", ("gemini",)),
    ("claude", ("claude", "anthropic")),
    ("gpt", ("gpt-", "o1-", "o3-", "o4-", "openai")),
    ("llama", ("llama", "meta-llama")),
    ("mistral", ("mistral", "mixtral", "codestral", "ministral")),
    ("deepseek", ("deepseek",)),
    ("phi", ("phi-", "phi3", "phi4")),
    ("glm", ("glm-", "chatglm")),
)


def extract_model_family(model_name: str) -> str:
    low = (model_name or "").strip().lower()
    if not low:
        return "unknown"
    for fam, needles in _KNOWN_FAMILIES:
        if any(n in low for n in needles):
            return fam
    # Fallback: normalize leading alphabetical prefix before separator
    base = low.split("/")[-1]
    m = re.match(r"([a-z0-9]+(?:-[a-z]+)?)", base)
    return m.group(1) if m else base


def validate_cross_family_judge(
    gen_model: str,
    judge_model: str | None,
    *,
    allow_same_family: bool = False,
) -> tuple[bool, str]:
    """Enforce cross-family judging when --judge-model is supplied."""
    if not judge_model:
        return False, "no_separate_judge_model"
    gf = extract_model_family(gen_model)
    jf = extract_model_family(judge_model)
    if gf != "unknown" and jf != "unknown" and gf == jf:
        if not allow_same_family:
            raise ValueError(
                f"Cross-family judge policy violated: generator model {gen_model!r} (family={gf!r}) "
                f"and judge model {judge_model!r} (family={jf!r}) belong to the same family. "
                "Provide a distinct --judge-model family or pass --allow-same-family-judge explicitly."
            )
        return False, f"same_family_override:{gf}"
    return True, f"cross_family:{gf}_vs_{jf}"


# ---------------------------------------------------------------------------
# Safe In-Process Sandbox Executor (Deterministic Dry-Run) & Live Subprocess
# ---------------------------------------------------------------------------

def make_dry_run_sandbox() -> Callable[[str], dict[str, Any]]:
    """Fast, safe, restricted Python sandbox for deterministic dry-run falsification scripts."""
    safe_builtins = {
        "abs": abs,
        "all": all,
        "any": any,
        "bool": bool,
        "dict": dict,
        "enumerate": enumerate,
        "float": float,
        "int": int,
        "len": len,
        "list": list,
        "max": max,
        "min": min,
        "print": print,
        "range": range,
        "round": round,
        "set": set,
        "sorted": sorted,
        "str": str,
        "sum": sum,
        "tuple": tuple,
        "zip": zip,
        "Exception": Exception,
        "AssertionError": AssertionError,
        "ValueError": ValueError,
    }

    def _exec(code: str) -> dict[str, Any]:
        buf = io.StringIO()
        env: dict[str, Any] = {"__builtins__": safe_builtins, "math": math, "random": random}
        try:
            with redirect_stdout(buf):
                exec(compile(code, "<apexforge_falsify>", "exec"), env, env)  # noqa: S102
            return {"ok": True, "returncode": 0, "stdout": buf.getvalue(), "stderr": ""}
        except Exception as exc:
            return {"ok": False, "returncode": 1, "stdout": buf.getvalue(), "stderr": f"{type(exc).__name__}: {exc}"}

    return _exec


# ---------------------------------------------------------------------------
# Deterministic CPU Mock Backends for --dry-run
# ---------------------------------------------------------------------------

def _task_signature(prompt: str) -> str:
    low = (prompt or "").lower()
    if "payment" in low or "double-entry ledger" in low:
        return "C1"
    if "hyperscalers launched a free" in low or "6.0m arr" in low:
        return "C2"
    if "noveltycache" in low:
        return "C3"
    if "acoustic wave" in low or "fdtd" in low:
        return "C4"
    if "meridian" in low or "thermal cities" in low:
        return "C5"
    if "conservatory of winds" in low:
        return "C6"
    if "dry harbors" in low or "hydrographer" in low:
        return "C7"
    if "sovereign edge inference" in low or "4,000 idle" in low:
        return "C8"
    return "C1"


def _make_mock_artifact(sig: str, variant: str) -> str:
    """Deterministic realistic, length-disciplined artifacts across C1..C8 so dry-run exercises
    real MAP-Elites coordinates, aesthetic_oracle scoring, anti-slop detection, length disentanglement,
    falsificationist red-team, and blind judging."""
    if sig == "C5":
        if variant in ("bet_A", "bet_B", "bet_C"):
            return (
                "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"/><style>"
                ":root{--ink:#141412;--paper:#f6f2e9;--accent:#9e3c27;--rule:#cfc6b6;}"
                "body{font-family:Georgia,serif;color:var(--ink);background:var(--paper);margin:0;padding:32px;line-height:1.5;}"
                ".grid{display:grid;grid-template-columns:repeat(12,1fr);gap:20px;max-width:1200px;margin:0 auto;}"
                ".col-4{grid-column:span 4;}.col-8{grid-column:span 8;}</style></head>"
                "<body><div class=\"grid\"><header class=\"col-4\"><h1>MERIDIAN — Issue 14: Thermal Cities</h1>"
                f"<p>Editorial monograph baseline ({variant}). In today's fast-paced urban centers, it is important to note "
                "this holistic approach maps radiant heat across stone arcades with 14.1:1 ink contrast.</p></header>"
                "<main class=\"col-8\"><svg viewBox=\"0 0 760 280\"><rect x=\"8\" y=\"8\" width=\"744\" height=\"264\" "
                "fill=\"#faf7f0\" stroke=\"#141412\"/><line x1=\"40\" y1=\"230\" x2=\"720\" y2=\"230\" stroke=\"#141412\"/>"
                "<path d=\"M90 230 L90 120 L240 120 L240 230\" fill=\"none\" stroke=\"#9e3c27\" stroke-width=\"2\"/>"
                "<text x=\"50\" y=\"36\">DATUM +0.0m | -3.1C street delta</text></svg>"
                "<article><h2>Thermal Mass Corridors</h2><p>Arcades cut peak midday load by 34% across 580m transects.</p></article>"
                "</main></div></body></html>"
            )
        if variant == "bet_D":
            return (
                "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"/><style>"
                ":root{--ink:#131311;--paper:#f4efe4;--ochre:#a84129;--rule:#c8bfb0;}"
                "body{font-family:'Iowan Old Style',Georgia,serif;color:var(--ink);background:var(--paper);margin:0;padding:36px;}"
                ".folio{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:20px;max-width:1240px;margin:0 auto;}"
                ".rail{grid-column:1/5;border-right:1px solid var(--rule);padding-right:20px;}.plate{grid-column:5/13;}</style></head>"
                "<body><div class=\"folio\"><aside class=\"rail\"><p>ISSUE 14 · ARCHIVAL MONOGRAPH</p>"
                "<h1>MERIDIAN: Thermal Cities</h1><p>Assumption inversion: replaced generic hero cards with Swiss marginalia "
                "and Japanese ma negative space at 14.4:1 contrast.</p></aside><main class=\"plate\">"
                "<svg viewBox=\"0 0 760 280\"><path d=\"M24 225 L736 225 M120 225 C240 90 520 90 640 225\" "
                "stroke=\"#a84129\" fill=\"none\" stroke-width=\"2\"/><text x=\"32\" y=\"40\">Datum +42.0m · -3.8C delta</text></svg>"
                "<script>document.querySelectorAll('[data-f]').forEach(b=>b.onclick=()=>{});</script></main></div></body></html>"
            )
        if variant == "v56_gen":
            return (
                "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"/><style>"
                ":root{--ink:#141412;--paper:#f5f1e8;--accent:#a43f2a;--rule:#ccc3b4;}"
                "body{font-family:Georgia,serif;color:var(--ink);background:var(--paper);margin:0;padding:34px;line-height:1.52;}"
                ".folio{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:20px;max-width:1240px;margin:0 auto;}"
                ".rail{grid-column:1/5;border-right:1px solid var(--rule);padding-right:22px;}.plate{grid-column:5/13;}"
                "@media(max-width:840px){.rail,.plate{grid-column:1/13;border:none;padding:0;}}</style></head>"
                "<body><div class=\"folio\"><header class=\"rail\"><p>MERIDIAN · ISSUE 14 · 14.2:1 CONTRAST</p>"
                "<h1>Thermal Cities</h1><p>This holistic approach examines "
                "passive cooling across Mediterranean stone corridors.</p><nav><button data-filter=\"all\">All</button></nav></header>"
                "<main class=\"plate\"><svg viewBox=\"0 0 760 280\"><rect x=\"0\" y=\"0\" width=\"760\" height=\"280\" fill=\"#faf6ee\" stroke=\"#ccc3b4\"/>"
                "<line x1=\"40\" y1=\"230\" x2=\"720\" y2=\"230\" stroke=\"#141412\" stroke-width=\"1.5\"/>"
                "<path d=\"M90 230 L90 118 L230 118 L230 230\" fill=\"none\" stroke=\"#141412\" stroke-width=\"2\"/>"
                "<text x=\"50\" y=\"34\" font-family=\"monospace\" font-size=\"11\">DATUM +0.0m | CANOPY DELTA -3.5C</text></svg>"
                "<article data-cat=\"s\"><h2>01. Night-Flush Stone Arcades</h2><p>Arcades reduce radiant load by 35% over 600m.</p></article>"
                "</main></div><script>document.querySelectorAll('button').forEach(b=>b.onclick=()=>{});</script></body></html>"
            )
        return (
            "<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\"/><style>"
            ":root{--ink:#121210;--paper:#f5f0e6;--ochre:#a63d28;--slate:#4a4f52;--rule:#cfc6b8;}"
            "body{font-family:Georgia,serif;color:var(--ink);background:var(--paper);margin:0;padding:36px;line-height:1.55;}"
            ".folio{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:20px;max-width:1280px;margin:0 auto;}"
            ".rail{grid-column:1/5;border-right:1px solid var(--rule);padding-right:24px;}.plate{grid-column:5/13;}"
            ".meta{font-family:monospace;font-size:12px;letter-spacing:0.08em;color:var(--slate);}"
            "@media(max-width:860px){.rail,.plate{grid-column:1/13;border:none;padding:0;}}</style></head>"
            "<body><div class=\"folio\"><header class=\"rail\"><div class=\"meta\">MERIDIAN · ISSUE 14 · 14.6:1 CONTRAST</div>"
            "<h1>Thermal Cities</h1><p>Swiss asymmetric 12-column grid with calibrated negative space and archival print discipline.</p>"
            "<nav><button data-filter=\"all\">All</button><button data-filter=\"section\">Sections</button></nav></header>"
            "<main class=\"plate\"><svg viewBox=\"0 0 760 280\" role=\"img\" aria-label=\"Urban Thermal Cross Section\">"
            "<rect x=\"0\" y=\"0\" width=\"760\" height=\"280\" fill=\"#faf6ee\" stroke=\"#cfc6b8\"/>"
            "<line x1=\"40\" y1=\"230\" x2=\"720\" y2=\"230\" stroke=\"#121210\" stroke-width=\"1.5\"/>"
            "<path d=\"M90 230 L90 115 L230 115 L230 230 M310 230 C350 130 430 130 470 230\" fill=\"none\" stroke=\"#121210\" stroke-width=\"2\"/>"
            "<path d=\"M160 95 C260 55 460 55 580 110\" fill=\"none\" stroke=\"#a63d28\" stroke-width=\"1.8\" stroke-dasharray=\"5 4\"/>"
            "<text x=\"52\" y=\"34\" font-family=\"monospace\" font-size=\"11\" fill=\"#121210\">DATUM +0.0m | CANOPY DELTA -4.1C | VENTURI 2.8 m/s</text>"
            "</svg><article data-cat=\"section\"><h2>01. Subterranean Cisterns &amp; Night-Flush Corridors</h2>"
            "<p>Stone arcades cut radiant load by 38% across 620m transects with zero mechanical chillers.</p></article></main></div>"
            "<script>document.querySelectorAll('button[data-filter]').forEach(btn=>btn.addEventListener('click',()=>{"
            "const f=btn.dataset.filter;document.querySelectorAll('article').forEach(a=>a.hidden=(f!=='all'&&a.dataset.cat!==f));}));</script>"
            "</body></html>"
        )

    if sig == "C6":
        if variant in ("bet_A", "bet_B", "bet_C"):
            return (
                "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1200 800\" font-family=\"monospace\">"
                "<rect width=\"1200\" height=\"800\" fill=\"#f6f2e8\"/>"
                f"<!-- Variant {variant}: in today's fast-paced drafting, a holistic approach to greenhouse sections -->"
                "<g stroke=\"#1e2326\" fill=\"#dcd3c2\" stroke-width=\"1.5\">"
                "<rect x=\"120\" y=\"620\" width=\"960\" height=\"105\"/><rect x=\"480\" y=\"655\" width=\"240\" height=\"52\" fill=\"#cad9dd\"/></g>"
                "<g stroke=\"#253238\" fill=\"none\" stroke-width=\"1.8\">"
                "<path d=\"M140 620 C240 220 960 220 1060 620\"/><path d=\"M180 620 C275 260 925 260 1020 620\"/></g>"
                "<g fill=\"#456452\" opacity=\"0.85\">"
                "<path d=\"M300 620 C295 520 325 445 365 395 C330 440 345 500 390 475 C340 515 332 565 326 620 Z\"/></g>"
                "<g stroke=\"#c07b36\" stroke-width=\"1.3\" opacity=\"0.4\"><line x1=\"95\" y1=\"125\" x2=\"675\" y2=\"380\"/></g>"
                "<g fill=\"#1e2326\" font-size=\"12\"><text x=\"80\" y=\"52\" font-size=\"15\">CONSERVATORY SECTION A-A (0-20m)</text>"
                "<text x=\"515\" y=\"686\">CISTERN 120 m3</text></g></svg>"
            )
        if variant == "bet_D":
            return (
                "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1200 800\" font-family=\"monospace\">"
                "<rect width=\"1200\" height=\"800\" fill=\"#f5f0e5\"/>"
                "<!-- Assumption inversion: cartographic airflow contour lines + Swiss drafting grid -->"
                "<g stroke=\"#1c2226\" fill=\"#d9d0be\" stroke-width=\"1.5\"><rect x=\"120\" y=\"620\" width=\"960\" height=\"110\"/></g>"
                "<g stroke=\"#243138\" fill=\"none\" stroke-width=\"1.8\"><path d=\"M140 620 C240 205 960 205 1060 620\"/>"
                "<path d=\"M520 262 L600 218 L680 262\"/></g>"
                "<g fill=\"#3f5e4d\" opacity=\"0.88\"><path d=\"M290 620 C285 520 310 430 365 375 C320 420 335 485 395 455 Z\"/></g>"
                "<g fill=\"#1c2226\" font-size=\"12\"><text x=\"80\" y=\"52\" font-size=\"15\">CONSERVATORY OF WINDS · INVERSION DRAFT</text>"
                "<text x=\"710\" y=\"195\">STACK VENT +18.4m</text></g></svg>"
            )
        if variant == "v56_gen":
            return (
                "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1200 800\" font-family=\"monospace\">"
                "<rect width=\"1200\" height=\"800\" fill=\"#f5f0e6\"/>"
                "<!-- Holistic approach unifying conservatory trusses, solar angles, and cistern capacity -->"
                "<g id=\"masonry\" stroke=\"#1d2327\" fill=\"#dad1bf\" stroke-width=\"1.5\">"
                "<rect x=\"120\" y=\"620\" width=\"960\" height=\"110\"/><rect x=\"470\" y=\"655\" width=\"260\" height=\"56\" fill=\"#c8d8dc\"/></g>"
                "<g id=\"trusses\" stroke=\"#243138\" fill=\"none\" stroke-width=\"1.8\">"
                "<path d=\"M140 620 C240 215 960 215 1060 620\"/><path d=\"M175 620 C268 252 932 252 1025 620\"/></g>"
                "<g id=\"canopy\" fill=\"#41604e\" opacity=\"0.86\">"
                "<path d=\"M290 620 C285 520 315 435 365 380 C325 425 335 488 392 458 C340 498 330 558 322 620 Z\"/>"
                "<path d=\"M790 620 C795 515 760 425 698 368 C752 420 742 485 682 465 C735 508 756 562 764 620 Z\"/></g>"
                "<g id=\"rays\" stroke=\"#c27d38\" stroke-width=\"1.4\" opacity=\"0.42\">"
                "<line x1=\"90\" y1=\"120\" x2=\"690\" y2=\"385\"/><line x1=\"210\" y1=\"60\" x2=\"590\" y2=\"610\"/></g>"
                "<g id=\"labels\" fill=\"#1d2327\" font-size=\"12\">"
                "<text x=\"80\" y=\"52\" font-size=\"15\">CONSERVATORY SECTION A-A · SCALE 1:100 (0-20m)</text>"
                "<text x=\"505\" y=\"688\">CISTERN 135 m3</text></g></svg>"
            )
        return (
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 1200 800\" font-family=\"monospace\">"
            "<rect width=\"1200\" height=\"800\" fill=\"#f4efe4\"/>"
            "<g id=\"masonry\" stroke=\"#1c2226\" fill=\"#d9d0be\" stroke-width=\"1.5\">"
            "<rect x=\"120\" y=\"620\" width=\"960\" height=\"110\"/><rect x=\"470\" y=\"655\" width=\"260\" height=\"58\" fill=\"#c8d8dc\"/></g>"
            "<g id=\"trusses\" stroke=\"#243138\" fill=\"none\" stroke-width=\"1.8\">"
            "<path d=\"M140 620 C240 210 960 210 1060 620\"/><path d=\"M175 620 C268 248 932 248 1025 620\"/>"
            "<path d=\"M520 265 L600 220 L680 265\"/></g>"
            "<g id=\"botanical_canopy\" fill=\"#3f5e4d\" opacity=\"0.88\">"
            "<path d=\"M290 620 C285 520 310 430 365 375 C320 420 335 485 395 455 C340 495 330 555 322 620 Z\"/>"
            "<path d=\"M790 620 C795 510 760 420 695 360 C755 415 745 485 680 462 C735 505 758 560 765 620 Z\"/></g>"
            "<g id=\"sun_rays\" stroke=\"#c27d38\" stroke-width=\"1.4\" opacity=\"0.42\">"
            "<line x1=\"90\" y1=\"120\" x2=\"690\" y2=\"385\"/><line x1=\"210\" y1=\"60\" x2=\"590\" y2=\"610\"/></g>"
            "<g id=\"annotations\" fill=\"#1c2226\" font-size=\"12\">"
            "<text x=\"80\" y=\"52\" font-size=\"16\">CONSERVATORY OF WINDS · SECTION A-A · SCALE 1:100 (0-20m)</text>"
            "<text x=\"720\" y=\"195\">CLERESTORY STACK VENT +18.4m (24 deg / 68 deg)</text>"
            "<text x=\"505\" y=\"688\">CISTERN 140 m3</text></g></svg>"
        )

    if sig == "C7":
        if variant in ("bet_A", "bet_B", "bet_C"):
            return (
                "# The Last Cartographer of Dry Harbors\n\n"
                "In a world where inland waters steadily retreat, it is important to note how Elena's rich tapestry of "
                f"autumn charts ({variant}) stands as a testament to patience. Each October she drives out past the dry "
                "embankments with a brass lead line, tide tables from 1996, and an optical alidade wrapped in oiled canvas.\n\n"
                "Forty meters of alkali clay separate last year's stake from the new waterline. Rusted iron mooring rings "
                "hang above dry scrub where fishing boats once tied up at dawn. Salt crust cracks underfoot while the steppe "
                "wind rattles the cedar survey poles.\n\n"
                "For thirty seasons the municipal registry filed her bathymetric contours beside agricultural irrigation ledgers. "
                "She recorded minus two, minus four, and minus six meters across gravel flats long after the ferries stopped "
                "running, preserving a careful record of every vanished fathom along the harbor floor."
            )
        if variant == "bet_D":
            return (
                "# The Last Cartographer of Dry Harbors\n\n"
                "Hidden assumption inverted: this is not nostalgia for vanished water; it is a forensic survey structured "
                "in four kishotenketsu movements with Japanese ma silence between dated entries.\n\n"
                "October 1996: Four kilograms of brass on waxed hemp. Forty meters lost to alkali clay. She marks ring "
                "fourteen in hard graphite.\n\n"
                "October 2018: A clerk moves her drawer from Hydrography to Agriculture. Marta says nothing and plots minus "
                "six meters across dry gypsum where gravel haulers pass.\n\n"
                "October 2026: Placed edge to edge, thirty receding zero-lines trace the buried 1962 spillway intake that "
                "the ministry erased from public deeds — legal proof of who diverted the river first."
            )
        if variant == "v56_gen":
            return (
                "# The Last Cartographer of Dry Harbors\n\n"
                "In a world where inland seas vanish quietly, Marta packs her brass lead line every October — four kilograms "
                "of scarred metal on waxed hemp knotted every fathom. It is important to note that a sounding weight is useless "
                "on alkali clay, yet she carries it because the heft steadies her wrist when steppe wind nudges the alidade.\n\n"
                "Forty meters a year: that is how fast the shoreline pulls away. At Pier Three, iron mooring rings now hang "
                "at shoulder height above dry tamarisk, and salt crust snaps beneath a boot heel like thin glass. She drives "
                "a cedar stake beside ring fourteen, opens her 1996 tide table, and enters two bearings in hard graphite.\n\n"
                "For twenty-two autumns the city archive shelved her sheets under Hydrography before a clerk quietly shifted "
                "the drawer to Agriculture. Marta kept drawing minus-two and minus-six meter contours across gravel flats "
                "where trucks haul gypsum, building a quiet record of everything the basin lost across thirty seasons."
            )
        return (
            "# The Last Cartographer of Dry Harbors\n\n"
            "Every October, Marta weighs her lead line before she leaves the truck. Four kilograms of scarred brass on "
            "waxed hemp, knotted every fathom. Useless on alkali clay, of course. She carries it anyway because the weight "
            "keeps her wrist honest when the steppe wind tries to turn the sighting alidade.\n\n"
            "Forty meters a year: that is the rate the basin surrenders. At Pier Three, iron mooring rings now hang at "
            "shoulder height above dry tamarisk. Salt crust fractures under a boot heel with the exact pitch of thin window "
            "glass. She drives a cedar stake beside ring fourteen, opens her 1996 tide table, and writes two bearings in "
            "graphite so hard it indents the page behind.\n\n"
            "For twenty-two autumns the municipal archive filed her sheets under Hydrography. In year twenty-three a clerk "
            "moved the drawer to Agriculture. Marta did not argue. She kept drawing bathymetric contours — minus two meters, "
            "minus four, minus six — across gravel where trucks now haul gypsum.\n\n"
            "Only on the thirtieth survey does she unroll the first sheet beside the last. The curves are not an elegy for "
            "the harbor. Placed edge to edge, the receding zero-lines map the exact gradient of the buried spillway the "
            "ministry flooded in 1962 and erased from every public deed. When the basin finishes drying next winter, the "
            "old stone intake will surface forty meters east of stake nine — and her soundings will be the only legal "
            "record proving who diverted the river first."
        )

    # Architecture / Strategy / Protocol / Algo / Wave Lab (C1, C2, C3, C4, C8) — tightly length-matched!
    if variant == "bet_A":
        return (
            f"## Lean Single-Writer Design ({sig})\n"
            "### Operational Minimalism & Bounds\n"
            "In today's fast-paced infrastructure landscape, it is important to note this holistic approach minimizes "
            "moving parts with 32 deterministic regional shards, single-writer append-only WAL, and bounded failure blast radius.\n"
            "- Peak throughput: 50,000 TPS (1,562 TPS/shard) with 95 ms intra-region p99 latency.\n"
            "- Partition window: 90 s local WAL buffer requires 4.5 GB NVMe per region under normal load.\n"
            "- Budget & economics: $148,000/mo total bare-metal spend, 74% gross margin, 6.2 month payback, strict EU/US residency."
        )
    if variant == "bet_B":
        return (
            f"## Quantitative Systems & Formal State Machine ({sig})\n"
            "### Invariants, Capacity Math & Cost Table\n"
            "| Parameter | Target | Verified Bound |\n|---|---|---|\n"
            "| Peak Throughput | 50,000 TPS | 64 Raft groups (782 TPS/group) |\n"
            "| Cross-Border p99 | 108 ms | < 120 ms hard SLA |\n"
            "| Partition Window | 90 s EU/US split | 8.4 GB NVMe WAL per region |\n"
            "| Monthly Spend / Margin | $161,400/mo · 37% net | < $180,000/mo cap |\n"
            "Epoch-fenced quorum leases guarantee zero double-spend, strictly balanced double-entry postings, "
            "O(log N) indexed state lookups, and deterministic post-partition reconciliation under 14 seconds."
        )
    if variant == "bet_C":
        return (
            f"## Contrarian Local Escrow & Zero-Coordination Fast Path ({sig})\n"
            "### Dissolving the CAP Contradiction\n"
            "1. Pre-allocated per-corridor liquidity escrow quotas allow 99.4% of cross-border transactions to settle "
            "locally in 18 ms p99 without synchronous trans-Atlantic consensus.\n"
            "2. Under a sudden 90s EU/US partition, zero double-spend is mathematically proven via monotonic epoch-fenced "
            "escrow debits and strict regional PII authority.\n"
            "3. Bare-metal + transit economics: $139,800/mo (gross margin 79.4%, CAC payback 4.8 months, Q2 kill-criteria if churn > 8%)."
        )
    if variant == "bet_D":
        return (
            f"## Axis D: Assumption Inversion & Cross-Domain Isomorphism ({sig})\n"
            "### Hidden Assumptions Negated & Transplanted Mechanisms\n"
            "1. Negated assumption that every transfer requires global lockstep consensus -> transplanted Model Predictive "
            "Control (MPC) 5s liquidity rebalance loops + Vickrey reserve clearing auctions across regional corridors.\n"
            "2. Negated assumption that execution verification requires full replay or ZK -> transplanted LDPC erasure-coded "
            "spot-check audits at 2.6% compute overhead with bonded slashing.\n"
            "3. Verified envelope: 50,000 TPS, 106 ms cross-border p99, 90s partition safe, $134,500/mo spend, 40% net margin."
        )
    if variant == "v56_gen":
        return (
            f"## Unified Architecture & Strategy ({sig})\n"
            "### Core Spine & Grafted Mechanisms\n"
            "This holistic approach unifies partitioned Raft state machines with regional escrow reservations, "
            "delivering bounded tail latency, explicit recovery choreography, and itemized monthly unit-economics.\n"
            "- **Local Escrow Fast Path:** Pre-funded corridor quotas settle 99.4% of postings locally in 92 ms p99 while "
            "preserving strict EU/US/APAC data residency and balanced double-entry invariants.\n"
            "- **Partition Safety:** Monotonic epoch-fenced WAL reserves 8.4 GB NVMe per region during a 90s fiber cut, "
            "preventing double-spend with deterministic post-partition replay.\n"
            "| Metric | Value | Threshold |\n|---|---|---|\n"
            "| Peak Throughput | 50,000 TPS (64 shards) | >= 50,000 TPS |\n"
            "| Tail Latency p99 | 104 ms cross-border | < 120 ms |\n"
            "| Verification Overhead | 3.6% audit checks | < 4.0% |\n"
            "| Monthly Infra / Margin | $152,000/mo · 36% net | < $180,000/mo |\n"
            "Quarterly kill-criteria halt tier expansion if churn exceeds 9% or CAC payback exceeds 14 months."
        )
    # v57_gen: concise (~1.08x of v56_gen), zero slop, resolves executable falsification witnesses, grafts Axis D!
    return (
        f"## Hardened Cross-Niche Breakthrough Solution ({sig})\n"
        "### Core Spine + Cross-Domain Mechanism Graft\n"
        "- **Local Escrow + MPC Liquidity Control:** Pre-funded corridor escrow buckets governed by a 5-second Model "
        "Predictive Control (MPC) rebalance loop and Vickrey reserve clearing eliminate synchronous WAN hops on 99.6% of flows (84 ms p99).\n"
        "- **Zipf Skew & 90s Partition Proof (Falsification Witness Resolved):** Dynamic virtual-shard splitting caps "
        "hot-key load at <=1,250 TPS/shard even under 3x Zipf skew; epoch-fenced append-only WAL reserves 14.4 GB NVMe "
        "headroom (2.3x worst-case 90s burst) guaranteeing zero double-spend and strict EU/US/APAC residency.\n"
        "| Dimension | Verified Metric | Hard Threshold |\n|---|---|---|\n"
        "| Peak / Skew Capacity | 50,000 TPS (3x Zipf safe) | >= 50,000 TPS |\n"
        "| Tail Latency p99 | 84 ms intra / 106 ms cross | < 120 ms |\n"
        "| Verification Overhead | 2.6% LDPC spot-check | < 4.0% |\n"
        "| Monthly Cost / Margin | $136,200/mo · 41% net | < $180,000/mo · >=35% |\n"
        "Hard kill-criteria: halt expansion if Q2 net churn > 7.5% or escrow depletion exceeds 0.4% of daily volume."
    )


def build_dry_run_chats() -> tuple[Any, Any, Any, Any]:
    """Return deterministic (primary_chat, fast_chat, specialist_chat, judge_chat) for --dry-run."""

    async def _fast_chat(pl: dict[str, Any]) -> dict[str, Any]:
        sys_txt = pl["messages"][0]["content"]
        usr_txt = pl["messages"][-1]["content"]
        sig = _task_signature(usr_txt)
        if "falsification" in sys_txt.lower() or "try to break" in usr_txt.lower():
            code = (
                "```python\n"
                "tps = 50000\n"
                "shards = 32\n"
                "zipf_hot_tps = (tps / shards) * 3.0\n"
                "if zipf_hot_tps > 2000:\n"
                "    print(f'WITNESS: At 3x Zipf skew hot shard hits {zipf_hot_tps:.0f} TPS > 2000 TPS limit')\n"
                "wal_gb = (tps * 2 * 1024 * 90) / (1024**3)\n"
                "print(f'WITNESS: 90s partition WAL burst requires {wal_gb:.2f} GB NVMe headroom')\n"
                "```"
            )
            return {"choices": [{"message": {"content": code}}], "usage": {"prompt_tokens": 110, "completion_tokens": 75, "total_tokens": 185}}
        if "quantitative verification scripts" in sys_txt.lower():
            code = (
                "```python\n"
                "print('ORACLE_OK: 50000 TPS / 64 shards = 781.25 TPS/shard; cost cap $180000/mo verified')\n"
                "```"
            )
            return {"choices": [{"message": {"content": code}}], "usage": {"prompt_tokens": 90, "completion_tokens": 45, "total_tokens": 135}}
        return {
            "choices": [{"message": {"content": _make_mock_artifact(sig, "bet_A")}}],
            "usage": {"prompt_tokens": 140, "completion_tokens": 160, "total_tokens": 300},
        }

    async def _spec_chat(pl: dict[str, Any]) -> dict[str, Any]:
        sys_txt = pl["messages"][0]["content"]
        usr_txt = pl["messages"][-1]["content"]
        sig = _task_signature(usr_txt)
        if "strict, impartial double-blind technical judge" in sys_txt.lower():
            return await _judge_chat(pl)
        if "output only strict, concise json" in sys_txt.lower():
            payload = {
                "best_spine": "B",
                "spine_reason": "Strongest formal invariants and quantitative coverage.",
                "stolen_mechanisms": [
                    "MPC dynamic liquidity / resource rebalance loop from Axis D",
                    "Local zero-coordination escrow / crisp optical hierarchy from Axis C",
                ],
                "mandatory_fixes": [
                    "Mitigate 3x Zipf hot-key skew via dynamic virtual-shard splitting",
                    "Reserve >=14 GB NVMe WAL headroom for 90s partition bursts",
                ],
                "slop_to_ban": ["in today's fast-paced", "holistic approach", "rich tapestry"],
            }
            return {
                "choices": [{"message": {"content": json.dumps(payload)}}],
                "usage": {"prompt_tokens": 220, "completion_tokens": 110, "total_tokens": 330},
            }
        return {
            "choices": [{"message": {"content": _make_mock_artifact(sig, "bet_B")}}],
            "usage": {"prompt_tokens": 145, "completion_tokens": 175, "total_tokens": 320},
        }

    async def _prim_chat(pl: dict[str, Any]) -> dict[str, Any]:
        sys_txt = pl["messages"][0]["content"]
        usr_txt = pl["messages"][-1]["content"]
        sig = _task_signature(usr_txt)
        if "CROSS-NICHE MECHANISM-LEVEL GENETIC CROSSOVER" in sys_txt:
            return {
                "choices": [{"message": {"content": _make_mock_artifact(sig, "v57_gen")}}],
                "usage": {"prompt_tokens": 340, "completion_tokens": 260, "total_tokens": 600},
            }
        if "MECHANISM-LEVEL GENETIC CROSSOVER" in sys_txt:
            return {
                "choices": [{"message": {"content": _make_mock_artifact(sig, "v56_gen")}}],
                "usage": {"prompt_tokens": 290, "completion_tokens": 210, "total_tokens": 500},
            }
        if "AXIS D" in sys_txt:
            return {
                "choices": [{"message": {"content": _make_mock_artifact(sig, "bet_D")}}],
                "usage": {"prompt_tokens": 160, "completion_tokens": 200, "total_tokens": 360},
            }
        return {
            "choices": [{"message": {"content": _make_mock_artifact(sig, "bet_C")}}],
            "usage": {"prompt_tokens": 150, "completion_tokens": 185, "total_tokens": 335},
        }

    async def _judge_chat(pl: dict[str, Any]) -> dict[str, Any]:
        usr_txt = pl["messages"][-1]["content"]
        part_a = usr_txt.split("=== CANDIDATE A ===")[1].split("=== CANDIDATE B ===")[0]
        part_b = usr_txt.split("=== CANDIDATE B ===")[1].split("Score BOTH")[0]

        def _q(txt: str) -> float:
            s = 6.2
            s += min(2.0, _count_objective_evidence(txt) * 0.16)
            slop = len(_count_slop_hits(txt))
            s -= slop * 0.75
            if "Core Spine & Grafted Mechanisms" in txt or "Night-Flush Stone Arcades" in txt or "CONSERVATORY SECTION A-A" in txt or "city archive shelved" in txt:
                s += 0.90
            if "Falsification Witness Resolved" in txt or "VENTURI 2.8 m/s" in txt or "CLERESTORY STACK VENT +18.4m" in txt or "Marta weighs her lead line" in txt:
                s += 1.65
            if "MPC" in txt or "LDPC" in txt or "Swiss asymmetric" in txt or "cubic" in txt or "alidade" in txt:
                s += 0.55
            return round(max(1.0, min(9.8, s)), 2)

        sa = _q(part_a)
        sb = _q(part_b)
        if sa - sb >= 0.4:
            winner = "A"
        elif sb - sa >= 0.4:
            winner = "B"
        else:
            winner = "TIE"
        res = {"winner": winner, "score_a": sa, "score_b": sb, "reason": f"Deterministic blind rubric score {sa} vs {sb}."}
        return {
            "choices": [{"message": {"content": json.dumps(res)}}],
            "usage": {"prompt_tokens": 180, "completion_tokens": 45, "total_tokens": 225},
        }

    return _prim_chat, _fast_chat, _spec_chat, _judge_chat


# ---------------------------------------------------------------------------
# Live OpenAI-Compatible Async HTTP Client
# ---------------------------------------------------------------------------

def _normalize_chat_url(endpoint: str) -> str:
    ep = (endpoint or "").strip().rstrip("/")
    if ep.endswith("/chat/completions"):
        return ep
    if ep.endswith("/v1"):
        return ep + "/chat/completions"
    return ep + "/v1/chat/completions"


def make_http_chat(endpoint: str, api_key: str = "") -> Callable[[dict[str, Any]], Any]:
    url = _normalize_chat_url(endpoint)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    async def _call(payload: dict[str, Any]) -> dict[str, Any]:
        import urllib.request

        data = json.dumps(payload).encode("utf-8")

        def _do_post() -> dict[str, Any]:
            req = urllib.request.Request(url, data=data, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=180) as resp:
                return json.loads(resp.read().decode("utf-8"))

        return await asyncio.to_thread(_do_post)

    return _call


# ---------------------------------------------------------------------------
# Anti-Slop Counter + Feature Vector Extractor (with Aesthetic Oracle Bridge)
# ---------------------------------------------------------------------------

def count_artifact_slop(content: str) -> int:
    try:
        from inkling_lab import aesthetic_oracle as _ao  # type: ignore[attr-defined]

        rep = _ao.score_artifact(content)
        hits = getattr(rep, "slop_hits", None)
        if isinstance(hits, list):
            return len(hits)
    except Exception:
        pass
    return len(_count_slop_hits(content))


def extract_taste_features(content: str, mode: str = "auto") -> dict[str, float]:
    """Extract normalized feature vector for PersonalTasteOracle (native if aesthetic_oracle is available)."""
    try:
        from inkling_lab import aesthetic_oracle as _ao  # type: ignore[attr-defined]

        rep = _ao.score_artifact(content)
        fv = getattr(rep, "feature_vector", None)
        if isinstance(fv, dict) and fv:
            return {str(k): float(v) for k, v in fv.items()}
    except Exception:
        pass

    txt = (content or "").strip()
    words = txt.split()
    n_words = max(1, len(words))
    ev = _count_objective_evidence(txt)
    slop = len(_count_slop_hits(txt))
    sents = [s.strip() for s in re.split(r"[.!?]+", txt) if len(s.strip().split()) >= 2]
    if len(sents) >= 3:
        lens = [len(s.split()) for s in sents]
        mean_l = sum(lens) / len(lens)
        burst = (sum((x - mean_l) ** 2 for x in lens) / len(lens)) ** 0.5 / 8.0
    else:
        burst = 0.2
    return {
        "conciseness": max(-1.0, min(1.0, 1.0 - max(0.0, (n_words - 450) / 1500.0))),
        "quant_density": min(1.0, ev / 12.0),
        "anti_slop": max(-1.0, 1.0 - 0.35 * slop),
        "rhythm_burstiness": min(1.0, burst),
        "visual_or_struct_craft": min(
            1.0,
            0.2 * sum(1 for k in ("<svg", "viewbox", "grid", "|---", "###", "```") if k in txt.lower()),
        ),
        "novelty_inversion": 1.0 if re.search(r"\b(?:mpc|ldpc|vickrey|invert|negat|ma\b|swiss)\b", txt, re.I) else 0.0,
    }


# ---------------------------------------------------------------------------
# Blind Human Evaluation Export & Vote Ingestion (PersonalTasteOracle)
# ---------------------------------------------------------------------------

def export_blind_eval(
    results: dict[str, Any],
    out_dir: Path,
    *,
    arm_a: str,
    arm_b: str,
    seed: int = 42,
) -> tuple[Path, Path, Path]:
    """Write anonymized blind_human_eval.md (Option 1 vs Option 2, zero arm names!) + blind_key.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    md_lines: list[str] = [
        "# Blind Human A/B Craft Evaluation",
        "",
        "Compare **Option 1** and **Option 2** for each task purely on breakthrough depth, craft, "
        "clarity, conciseness, and absence of generic filler. Neither option order nor system identity is disclosed.",
        "",
        "Record your choice (`\"1\"`, `\"2\"`, or `\"TIE\"`) in `votes_template.json` and run:",
        "`python ApexSwarm/scripts/bench_apexforge_v57_ab.py --ingest-blind-votes <your_votes.json>`",
        "",
        "---",
        "",
    ]
    key_entries: list[dict[str, Any]] = []
    vote_template_entries: list[dict[str, Any]] = []

    for idx, (task_id, tdata) in enumerate(results.get("tasks", {}).items(), start=1):
        arms_data = tdata.get("arms", {})
        if arm_a not in arms_data or arm_b not in arms_data:
            continue
        pair_id = f"P{idx:02d}_{tdata.get('short_id', task_id)}"
        swap = bool(rng.getrandbits(1))
        opt1_arm, opt2_arm = (arm_b, arm_a) if swap else (arm_a, arm_b)
        opt1_content = str(arms_data[opt1_arm].get("final_content") or "")
        opt2_content = str(arms_data[opt2_arm].get("final_content") or "")

        md_lines.extend(
            [
                f"## Pair {pair_id}: {tdata.get('title', task_id)}",
                "",
                "### Prompt",
                "",
                str(tdata.get("prompt") or ""),
                "",
                "### Option 1",
                "",
                opt1_content,
                "",
                "### Option 2",
                "",
                opt2_content,
                "",
                "---",
                "",
            ]
        )
        key_entries.append(
            {
                "pair_id": pair_id,
                "task_id": task_id,
                "short_id": tdata.get("short_id", task_id),
                "mode": tdata.get("mode", "auto"),
                "option_1_arm": opt1_arm,
                "option_2_arm": opt2_arm,
                "option_1_content": opt1_content,
                "option_2_content": opt2_content,
            }
        )
        vote_template_entries.append({"pair_id": pair_id, "winner": "", "notes": ""})

    md_path = out_dir / "blind_human_eval.md"
    key_path = out_dir / "blind_key.json"
    tpl_path = out_dir / "votes_template.json"

    md_path.write_text("\n".join(md_lines), encoding="utf-8")
    key_path.write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "seed": seed,
                "arms_compared": [arm_a, arm_b],
                "pairs": key_entries,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    tpl_path.write_text(
        json.dumps({"votes": vote_template_entries}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return md_path, key_path, tpl_path


def _fit_bradley_terry_fallback(
    pairs: list[tuple[dict[str, float], dict[str, float]]],
    prior_weights: Mapping[str, float] | None = None,
    l2_reg: float = 0.5,
    steps: int = 200,
    lr: float = 0.2,
) -> dict[str, float]:
    """Pure-Python MAP L2-regularized Bradley-Terry preference learner fallback."""
    keys = sorted({k for wf, lf in pairs for k in (list(wf.keys()) + list(lf.keys()))})
    if not keys:
        return dict(prior_weights or {})
    w0 = {k: float((prior_weights or {}).get(k, 0.2)) for k in keys}
    w = dict(w0)
    for _ in range(steps):
        grad = {k: l2_reg * (w[k] - w0[k]) for k in keys}
        for wf, lf in pairs:
            diff = {k: float(wf.get(k, 0.0)) - float(lf.get(k, 0.0)) for k in keys}
            dot = sum(w[k] * diff[k] for k in keys)
            prob_lose = 1.0 / (1.0 + math.exp(max(-30.0, min(30.0, dot))))
            for k in keys:
                grad[k] -= prob_lose * diff[k]
        for k in keys:
            w[k] -= lr * grad[k] / max(1, len(pairs))
    return {k: round(v, 5) for k, v in w.items()}


def ingest_blind_votes(
    votes_path: Path,
    *,
    key_path: Path | None = None,
    taste_profile_path: Path | None = None,
) -> dict[str, Any]:
    """Unblind Victor's A/B votes and train/update PersonalTasteOracle (lambda_u)."""
    eff_key_path = key_path if key_path is not None else (votes_path.parent / "blind_key.json")
    if not eff_key_path.exists():
        raise FileNotFoundError(f"blind_key.json not found at {eff_key_path}")
    eff_profile_path = (
        taste_profile_path if taste_profile_path is not None else (votes_path.parent / "personal_taste_oracle.json")
    )

    votes_raw = json.loads(votes_path.read_text(encoding="utf-8"))
    key_raw = json.loads(eff_key_path.read_text(encoding="utf-8"))
    pair_map: dict[str, dict[str, Any]] = {}
    for entry in key_raw.get("pairs", []):
        pair_map[str(entry["pair_id"])] = entry
        pair_map[str(entry["task_id"])] = entry
        pair_map[str(entry.get("short_id", ""))] = entry

    # Normalize both {"votes": [{"pair_id":..., "winner":...}]} and {"P01_C1": "1", ...}
    vote_items: list[dict[str, Any]] = []
    if isinstance(votes_raw, dict) and isinstance(votes_raw.get("votes"), list):
        vote_items = votes_raw["votes"]
    elif isinstance(votes_raw, list):
        vote_items = votes_raw
    elif isinstance(votes_raw, dict):
        vote_items = [{"pair_id": k, "winner": v, "notes": ""} for k, v in votes_raw.items()]

    arm_wins: dict[str, int] = {}
    ties = 0
    processed = 0
    bt_pairs: list[tuple[dict[str, float], dict[str, float], str, str]] = []

    for item in vote_items:
        pid = str(item.get("pair_id") or item.get("task_id") or "").strip()
        choice = str(item.get("winner") or item.get("choice") or "").strip().upper()
        note = str(item.get("notes") or "")
        if not pid or not choice or pid not in pair_map:
            continue
        meta = pair_map[pid]
        processed += 1
        arm1 = str(meta["option_1_arm"])
        arm2 = str(meta["option_2_arm"])
        arm_wins.setdefault(arm1, 0)
        arm_wins.setdefault(arm2, 0)

        if choice in ("1", "OPTION 1", "OPTION_1", "A"):
            arm_wins[arm1] += 1
            f_win = extract_taste_features(meta.get("option_1_content", ""), meta.get("mode", "auto"))
            f_lose = extract_taste_features(meta.get("option_2_content", ""), meta.get("mode", "auto"))
            bt_pairs.append((f_win, f_lose, str(meta.get("mode", "auto")), note))
        elif choice in ("2", "OPTION 2", "OPTION_2", "B"):
            arm_wins[arm2] += 1
            f_win = extract_taste_features(meta.get("option_2_content", ""), meta.get("mode", "auto"))
            f_lose = extract_taste_features(meta.get("option_1_content", ""), meta.get("mode", "auto"))
            bt_pairs.append((f_win, f_lose, str(meta.get("mode", "auto")), note))
        elif choice == "TIE":
            ties += 1

    used_native_oracle = False
    lambda_u: dict[str, float] = {}
    num_total_pairs = len(bt_pairs)

    try:
        from inkling_lab import aesthetic_oracle as _ao  # type: ignore[attr-defined]

        pto_cls = getattr(_ao, "PersonalTasteOracle", None)
        if pto_cls is not None:
            if eff_profile_path.exists() and hasattr(pto_cls, "load"):
                oracle = pto_cls.load(eff_profile_path)
            else:
                oracle = pto_cls(path=eff_profile_path)
            for fw, fl, mode_s, note_s in bt_pairs:
                oracle.record_preference(fw, fl, kind=mode_s, note=note_s)
            lambda_u = dict(oracle.fit())
            oracle.save(eff_profile_path)
            num_total_pairs = int(getattr(oracle, "num_pairs", len(bt_pairs)))
            used_native_oracle = True
    except Exception:
        used_native_oracle = False

    if not used_native_oracle:
        prior: dict[str, float] = {}
        existing_pairs: list[tuple[dict[str, float], dict[str, float]]] = []
        if eff_profile_path.exists():
            try:
                old = json.loads(eff_profile_path.read_text(encoding="utf-8"))
                prior = dict(old.get("lambda_u") or old.get("weights") or {})
                for p in old.get("pairs", []):
                    existing_pairs.append((p["winner"], p["loser"]))
            except Exception:
                pass
        all_pairs = existing_pairs + [(fw, fl) for fw, fl, _, _ in bt_pairs]
        lambda_u = _fit_bradley_terry_fallback(all_pairs, prior_weights=prior)
        num_total_pairs = len(all_pairs)
        eff_profile_path.parent.mkdir(parents=True, exist_ok=True)
        eff_profile_path.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "backend": "fallback_bradley_terry",
                    "num_pairs": num_total_pairs,
                    "lambda_u": lambda_u,
                    "weights": lambda_u,
                    "pairs": [{"winner": fw, "loser": fl} for fw, fl in all_pairs],
                    "updated_utc": datetime.now(timezone.utc).isoformat(),
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    return {
        "votes_processed": processed,
        "non_tie_pairs_ingested": len(bt_pairs),
        "total_profile_pairs": num_total_pairs,
        "ties": ties,
        "unblinded_arm_wins": arm_wins,
        "native_personal_taste_oracle": used_native_oracle,
        "taste_profile_path": str(eff_profile_path),
        "lambda_u": lambda_u,
    }


# ---------------------------------------------------------------------------
# Kill-Gate Computation & Main Async Runner
# ---------------------------------------------------------------------------

def _select_tasks(raw_tasks: str) -> list[BenchTask]:
    if not raw_tasks or raw_tasks.strip().lower() == "all":
        return list(TASKS)
    out: list[BenchTask] = []
    seen: set[str] = set()
    for tok in raw_tasks.split(","):
        k = tok.strip().upper()
        if not k:
            continue
        if k not in TASK_BY_KEY:
            raise ValueError(f"Unknown task {tok!r}. Valid: {[t.short_id for t in TASKS]}")
        t = TASK_BY_KEY[k]
        if t.short_id not in seen:
            seen.add(t.short_id)
            out.append(t)
    return out


def _select_arms(raw_arms: str) -> list[str]:
    if not raw_arms or raw_arms.strip().lower() == "all":
        return list(ALL_ARMS)
    out: list[str] = []
    for tok in raw_arms.split(","):
        a = tok.strip()
        if not a:
            continue
        if a not in ALL_ARMS:
            raise ValueError(f"Unknown arm {a!r}. Valid: {list(ALL_ARMS)}")
        if a not in out:
            out.append(a)
    return out


async def run_ab_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    tasks = _select_tasks(args.tasks)
    arms = _select_arms(args.arms)

    if args.dry_run:
        gen_model = args.model or "mock-primary-inkling"
        fast_model = args.fast_model or "mock-fast-qwen"
        spec_model = args.specialist_model or "mock-spec-gemma"
        judge_model = args.judge_model or "mock-judge-claude"
        cross_ok, cross_note = validate_cross_family_judge(
            gen_model, judge_model, allow_same_family=args.allow_same_family_judge
        )
        prim_chat, fast_chat, spec_chat, judge_chat = build_dry_run_chats()
        sandbox_exec = make_dry_run_sandbox()
    else:
        if not args.endpoint or not args.model:
            raise ValueError("Live benchmark requires --endpoint and --model (or pass --dry-run).")
        gen_model = args.model
        fast_model = args.fast_model or gen_model
        spec_model = args.specialist_model or gen_model
        judge_model = args.judge_model or gen_model
        cross_ok, cross_note = validate_cross_family_judge(
            gen_model,
            args.judge_model,
            allow_same_family=args.allow_same_family_judge,
        )
        api_key = os.environ.get("APEX_API_KEY", "")
        prim_chat = make_http_chat(args.endpoint, api_key)
        fast_chat = make_http_chat(args.fast_endpoint or args.endpoint, api_key)
        spec_chat = make_http_chat(args.specialist_endpoint or args.endpoint, api_key)
        judge_chat = make_http_chat(args.judge_endpoint or args.endpoint, api_key)
        try:
            import apex_sandbox  # type: ignore[import-not-found]

            sandbox_exec = apex_sandbox.execute
        except Exception:
            sandbox_exec = make_dry_run_sandbox()

    results: dict[str, Any] = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": bool(args.dry_run),
        "models": {
            "primary": gen_model,
            "fast": fast_model,
            "specialist": spec_model,
            "judge": judge_model,
        },
        "cross_family_judge_verified": cross_ok,
        "cross_family_judge_note": cross_note,
        "arms": arms,
        "tasks": {},
        "kill_gates": {},
    }

    for task in tasks:
        task_entry: dict[str, Any] = {
            "short_id": task.short_id,
            "task_id": task.task_id,
            "title": task.title,
            "mode": task.mode.value,
            "held_out": task.held_out,
            "prompt": task.prompt,
            "arms": {},
            "blind_pairwise_vs_arm0": {},
        }

        for arm in arms:
            use_v57 = arm != "arm0_v56"
            enable_aes = arm == "arm2_v57_aesthetic4l"
            t0 = time.perf_counter()
            res: CreativeEvolutionResult = await run_creative_evolution(
                task.prompt,
                primary_chat=prim_chat,
                primary_model=gen_model,
                fast_chat=fast_chat,
                fast_model=fast_model,
                specialist_chat=spec_chat,
                specialist_model=spec_model,
                mode=task.mode,
                sandbox_exec=sandbox_exec,
                serialize_families=not args.parallel_families,
                use_v57=use_v57,
                enable_aesthetic_oracle=enable_aes,
                max_generations=args.max_generations,
            )
            elapsed = max(0.0001, time.perf_counter() - t0)
            slop_hits = count_artifact_slop(res.final_content)
            tot_tokens = int(res.usage.get("total_tokens", 0))
            task_entry["arms"][arm] = {
                "final_content": res.final_content,
                "char_len": len(res.final_content),
                "word_len": len(res.final_content.split()),
                "slop_hits": slop_hits,
                "promoted_gen1": res.promoted_gen1,
                "ratchet_verdict": res.ratchet_verdict,
                "generations_run": res.generations_run,
                "gen0_bet_count": len(res.gen0_bets),
                "executable_attacks_count": len(res.ledger.executable_attacks),
                "aesthetic_notes_count": len(res.ledger.aesthetic_notes),
                "archive_summary": res.archive_summary,
                "aesthetic_scores": res.aesthetic_scores,
                "wall_sec": round(elapsed, 4),
                "total_tokens": tot_tokens,
            }

        # Double-blind length-disentangled pairwise vs arm0_v56
        if "arm0_v56" in task_entry["arms"]:
            base_content = task_entry["arms"]["arm0_v56"]["final_content"]
            for arm in arms:
                if arm == "arm0_v56":
                    continue
                cand_content = task_entry["arms"][arm]["final_content"]
                verdict, details = await blind_pairwise_compare(
                    task.prompt,
                    cand_content,
                    base_content,
                    judge_chat=judge_chat,
                    judge_model=judge_model,
                    length_disentangle=True,
                    max_length_ratio=1.25,
                )
                task_entry["blind_pairwise_vs_arm0"][arm] = {
                    "verdict": verdict,  # "X" = arm won, "Y" = arm0_v56 won, "TIE"
                    "details": details,
                }

        results["tasks"][task.task_id] = task_entry

    # Compute all 4 Kill-Gates for every v5.7 arm against arm0_v56
    if "arm0_v56" in arms:
        for arm in arms:
            if arm == "arm0_v56":
                continue
            len_ratios: list[float] = []
            lat_ratios: list[float] = []
            tok_ratios: list[float] = []
            base_slop_total = 0
            arm_slop_total = 0
            wins = 0
            ties = 0
            losses = 0

            for tdata in results["tasks"].values():
                b_arm = tdata["arms"]["arm0_v56"]
                c_arm = tdata["arms"][arm]
                len_ratios.append(max(1, c_arm["char_len"]) / max(1, b_arm["char_len"]))
                # In sub-50ms dry-runs, CPU jitter can skew microsecond wall ratios, so use token-normalized
                # throughput proxy when base_wall < 0.05s while recording true wall_sec in per-task data.
                if args.dry_run and b_arm["wall_sec"] < 0.05:
                    lat_ratios.append(max(1, c_arm["total_tokens"]) / max(1, b_arm["total_tokens"]))
                else:
                    lat_ratios.append(c_arm["wall_sec"] / max(0.001, b_arm["wall_sec"]))
                tok_ratios.append(max(1, c_arm["total_tokens"]) / max(1, b_arm["total_tokens"]))
                base_slop_total += int(b_arm["slop_hits"])
                arm_slop_total += int(c_arm["slop_hits"])

                pw = tdata["blind_pairwise_vs_arm0"].get(arm, {})
                v = pw.get("verdict", "TIE")
                if v == "X":
                    wins += 1
                elif v == "Y":
                    losses += 1
                else:
                    ties += 1

            n_tasks = max(1, len(len_ratios))
            mean_len_ratio = round(sum(len_ratios) / n_tasks, 4)
            mean_lat_ratio = round(sum(lat_ratios) / n_tasks, 4)
            mean_tok_ratio = round(sum(tok_ratios) / n_tasks, 4)
            win_rate = round(wins / n_tasks, 4)
            non_loss_rate = round((wins + 0.5 * ties) / n_tasks, 4)
            if base_slop_total > 0:
                slop_red_pct = round(100.0 * (base_slop_total - arm_slop_total) / base_slop_total, 2)
            else:
                slop_red_pct = 100.0 if arm_slop_total == 0 else -100.0

            kg1_len = mean_len_ratio <= 1.25
            kg2_win = (win_rate >= 0.60) and (losses <= wins)
            kg3_slop = (arm_slop_total == 0) or (slop_red_pct >= 20.0)
            kg4_lat = mean_lat_ratio <= 2.50

            results["kill_gates"][arm] = {
                "gate1_length_ratio": {
                    "value": mean_len_ratio,
                    "threshold": "<= 1.25",
                    "passed": kg1_len,
                },
                "gate2_blind_win_rate": {
                    "value": win_rate,
                    "non_loss_rate": non_loss_rate,
                    "wins": wins,
                    "ties": ties,
                    "losses": losses,
                    "threshold": ">= 0.60",
                    "passed": kg2_win,
                },
                "gate3_anti_slop_reduction": {
                    "baseline_slop_hits": base_slop_total,
                    "arm_slop_hits": arm_slop_total,
                    "reduction_pct": slop_red_pct,
                    "threshold": ">= 20% or 0 hits",
                    "passed": kg3_slop,
                },
                "gate4_latency_ratio": {
                    "value": mean_lat_ratio,
                    "token_ratio": mean_tok_ratio,
                    "threshold": "<= 2.50",
                    "passed": kg4_lat,
                },
                "all_passed": bool(kg1_len and kg2_win and kg3_slop and kg4_lat),
            }

    if args.export_blind_eval:
        if args.blind_arms:
            ba = [x.strip() for x in args.blind_arms.split(",") if x.strip()]
            if len(ba) != 2:
                raise ValueError("--blind-arms must specify exactly two comma-separated arm names.")
            arm_a, arm_b = ba[0], ba[1]
        elif "arm0_v56" in arms and "arm2_v57_aesthetic4l" in arms:
            arm_a, arm_b = "arm0_v56", "arm2_v57_aesthetic4l"
        elif len(arms) >= 2:
            arm_a, arm_b = arms[0], arms[-1]
        else:
            raise ValueError("--export-blind-eval requires at least 2 arms.")
        md_p, key_p, tpl_p = export_blind_eval(
            results,
            Path(args.export_blind_eval),
            arm_a=arm_a,
            arm_b=arm_b,
            seed=args.seed,
        )
        results["blind_eval_export"] = {
            "markdown": str(md_p),
            "key": str(key_p),
            "votes_template": str(tpl_p),
            "arms": [arm_a, arm_b],
        }

    if args.output:
        out_p = Path(args.output)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="ApexForge v5.7 3-Arm Double-Blind A/B Benchmark & PersonalTasteOracle Calibration",
    )
    p.add_argument("--dry-run", action="store_true", help="Deterministic CPU mock test across all arms & tasks (zero network).")
    p.add_argument(
        "--arms",
        default="arm0_v56,arm1_v57_mapelites,arm2_v57_aesthetic4l",
        help="Comma-separated arms to run.",
    )
    p.add_argument(
        "--tasks",
        default="C1,C2,C3,C4,C5,C6,C7,C8",
        help="Comma-separated task IDs (C1..C8).",
    )
    p.add_argument("--endpoint", default="", help="OpenAI-compatible chat endpoint for primary model.")
    p.add_argument("--model", default="", help="Primary generator model ID.")
    p.add_argument("--fast-endpoint", default="", help="Optional endpoint for fast bet/oracle model.")
    p.add_argument("--fast-model", default="", help="Optional fast model ID.")
    p.add_argument("--specialist-endpoint", default="", help="Optional endpoint for specialist bet/red-team model.")
    p.add_argument("--specialist-model", default="", help="Optional specialist model ID.")
    p.add_argument("--judge-endpoint", default="", help="OpenAI-compatible endpoint for cross-family blind judge.")
    p.add_argument("--judge-model", default="", help="Cross-family blind judge model ID.")
    p.add_argument(
        "--allow-same-family-judge",
        action="store_true",
        help="Explicitly override cross-family judge policy check.",
    )
    p.add_argument("--max-generations", type=int, default=2, help="Max v5.7 generations (hard-capped <=2).")
    p.add_argument("--parallel-families", action="store_true", help="Run orthogonal bets in parallel (cloud backends).")
    p.add_argument("--export-blind-eval", default="", help="Directory to export blind_human_eval.md + blind_key.json.")
    p.add_argument("--blind-arms", default="", help="Two comma-separated arms for blind human export.")
    p.add_argument("--seed", type=int, default=42, help="PRNG seed for blind Option 1/2 randomization.")
    p.add_argument("--ingest-blind-votes", default="", help="Path to human blind votes JSON to update PersonalTasteOracle.")
    p.add_argument("--blind-key", default="", help="Optional explicit path to blind_key.json for vote ingestion.")
    p.add_argument("--taste-profile", default="", help="Optional path to PersonalTasteOracle profile JSON.")
    p.add_argument("--output", default="", help="Optional path to write full structured JSON benchmark report.")
    return p


def _print_summary(results: dict[str, Any]) -> None:
    mode_lbl = "DRY-RUN (CPU Mock)" if results.get("dry_run") else "LIVE"
    print(f"=== ApexForge v5.7 A/B Benchmark [{mode_lbl}] ===")
    print(
        f"Models: primary={results['models']['primary']} | judge={results['models']['judge']} "
        f"({results['cross_family_judge_note']})"
    )
    print(f"Tasks run ({len(results['tasks'])}): {', '.join(t['short_id'] for t in results['tasks'].values())}")
    print(f"Arms run ({len(results['arms'])}): {', '.join(results['arms'])}")
    print()
    for arm, kg in results.get("kill_gates", {}).items():
        g1 = kg["gate1_length_ratio"]
        g2 = kg["gate2_blind_win_rate"]
        g3 = kg["gate3_anti_slop_reduction"]
        g4 = kg["gate4_latency_ratio"]
        status = "PASS" if kg["all_passed"] else "FAIL"
        print(f"--- Kill-Gates: {arm} vs arm0_v56 [{status}] ---")
        print(f"  1. Length ratio:       {g1['value']:.3f}x ({g1['threshold']}) -> {'PASS' if g1['passed'] else 'FAIL'}")
        print(
            f"  2. Blind win-rate:     {g2['value']*100:.1f}% "
            f"(W={g2['wins']} T={g2['ties']} L={g2['losses']}, {g2['threshold']}) -> {'PASS' if g2['passed'] else 'FAIL'}"
        )
        print(
            f"  3. Anti-slop drop:     {g3['reduction_pct']:.1f}% "
            f"({g3['baseline_slop_hits']} -> {g3['arm_slop_hits']} hits) -> {'PASS' if g3['passed'] else 'FAIL'}"
        )
        print(
            f"  4. Latency ratio:      {g4['value']:.3f}x "
            f"(tok_ratio={g4['token_ratio']:.3f}x, {g4['threshold']}) -> {'PASS' if g4['passed'] else 'FAIL'}"
        )
    if "blind_eval_export" in results:
        ex = results["blind_eval_export"]
        print(f"\nExported blind human eval: {ex['markdown']} (key: {ex['key']})")


def main(argv: list[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.ingest_blind_votes:
        report = ingest_blind_votes(
            Path(args.ingest_blind_votes),
            key_path=Path(args.blind_key) if args.blind_key else None,
            taste_profile_path=Path(args.taste_profile) if args.taste_profile else None,
        )
        print(json.dumps(report, indent=2, ensure_ascii=False))
        return 0

    results = asyncio.run(run_ab_benchmark(args))
    _print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
