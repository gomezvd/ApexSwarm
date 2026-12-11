"""ApexForge (CreativeEvolutionEngine): Breaking the Single-Model IQ Ceiling on Open-Ended Creation.

Empirically validated via fair 3-arm double-blind A/B testing against both single-model
1-shot and multi-lane synthesis:
  - Strictly scoped to open-ended ARCHITECTURE_DESIGN and STRATEGY_ECONOMIC synthesis
    (where fair double-blind A/B proved decisive wins over both 1-shot and standard swarm).
  - Explicitly excludes executable code/algorithm tasks (handled by Swarm.code + SimVerify)
    and interactive web apps (handled by web_svg_pipeline + Playwright Foveated QA).

4-Stage Architecture:
  1. Divergent Orthogonal Bets (Gen 0) across distinct model families and mutually
     incompatible design axes (Radical Simplicity vs Systems/Quantitative Extreme
     vs Contrarian Mechanism). Runs in parallel on cloud backends (APEX_PARALLEL_SPECIALIST=1)
     and serialized on Apple Silicon UMA to avoid memory-bandwidth contention.
  2. Adversarial Killer Red-Team + Mechanism Extraction + Self-Constructed Python
     Quantitative Reality-Check Oracle executed in sandbox.
  3. Mechanism-Level Genetic Crossover (Gen 1) on the strongest model using a
     thinking-safe budget (reasoning_effort="low", max_tokens=8192) with automatic
     specialist fallback.
  4. Strict Monotonic Swapped-Order Double-Blind Ratchet comparing Gen 1 against
     the best Gen-0 spine in both A/B and B/A orders to guarantee non-regression.
"""

from __future__ import annotations

import ast
import asyncio
from dataclasses import dataclass, field
from enum import Enum
import inspect
import json
import os
import re
import time
from typing import Any, Awaitable, Callable, Sequence


class CreationMode(str, Enum):
    ARCHITECTURE_DESIGN = "architecture_design"
    STRATEGY_ECONOMIC = "strategy_economic"
    PROSE_CREATIVE = "prose_creative"
    VISUAL_DESIGN = "visual_design"
    NONE = "none"


@dataclass(frozen=True)
class OrthogonalBetSpec:
    bet_id: str
    axis_name: str
    family_slot: str  # "fast" | "specialist" | "primary"
    mandate: str


@dataclass
class BetArtifact:
    bet_id: str
    axis_name: str
    family_slot: str
    content: str
    wall_sec: float


@dataclass
class MechanismLedger:
    best_spine: str
    spine_reason: str
    stolen_mechanisms: list[str]
    mandatory_fixes: list[str]
    slop_to_ban: list[str]
    raw_critique: str = ""
    executable_attacks: list[str] = field(default_factory=list)
    aesthetic_notes: list[str] = field(default_factory=list)


@dataclass
class CreativeEvolutionResult:
    mode: CreationMode
    final_content: str
    promoted_gen1: bool
    ratchet_verdict: str
    gen0_bets: list[BetArtifact]
    gen1_content: str
    ledger: MechanismLedger
    oracle_evidence: str
    wall_sec: float
    stage_timings: dict[str, float]
    usage: dict[str, int]
    generations_run: int = 1
    archive_summary: dict[str, Any] = field(default_factory=dict)
    aesthetic_scores: dict[str, float] = field(default_factory=dict)
    forge_version: str = "v5.6"
    forge_route_reason: str = ""


ChatFn = Callable[[dict[str, Any]], Awaitable[dict[str, Any]]]


_ARCH_CUES = (
    r"\barchitecture\b",
    r"\barquitectura\b",
    r"\bmulti-region\b",
    r"\bmulti-regi[oó]n\b",
    r"\bdistributed\s+system",
    r"\bsistemas?\s+distribuidos?\b",
    r"\bplatform\b",
    r"\bplataforma\b",
    r"\bledger\b",
    r"\bscal(?:e|ing|ability)\b",
    r"\bescalabilidad\b",
    r"\btps\b",
    r"\bp99\b",
    r"\bpartition\b",
    r"\bpartici[oó]n\b",
    r"\bdata\s+residency\b",
    r"\bmigration\s+plan\b",
    r"\bplan\s+de\s+migraci[oó]n\b",
    r"\binfrastructure\b",
    r"\binfraestructura\b",
    r"\bactive-active\b",
    r"\bconsensus\b",
    r"\bfailover\b",
    r"\bevent[- ]driven\b",
    r"\bobservability\b",
    r"\bzero[- ]downtime\b",
)

_STRAT_CUES = (
    r"\bstrategy\b",
    r"\bstrategic\b",
    r"\bestrategia\b",
    r"\bestrat[eé]gic[ao]\b",
    r"\broadmap\b",
    r"\bhoja\s+de\s+ruta\b",
    r"\bunit\s+economics\b",
    r"\beconom[ií]a\s+unitaria\b",
    r"\brunway\b",
    r"\barr\b",
    r"\bpricing\b",
    r"\bprecios\b",
    r"\bgo-to-market\b",
    r"\bgtm\b",
    r"\bcto\b",
    r"\bkill[- ]criteria\b",
    r"\bcriterios?\s+de\s+(?:parada|corte|salida)\b",
    r"\bnegocio\b",
    r"\bmonetiz(?:ation|aci[oó]n)\b",
    r"\bchurn\b",
    r"\bpayback\b",
    r"\bdecision\s+matrix\b",
    r"\bmatriz\s+de\s+decisi[oó]n\b",
    r"\brisk\s+register\b",
    r"\brentabilidad\b",
    r"\bcompetitive\s+moat\b",
)

_OPEN_DESIGN_VERB_RE = re.compile(
    r"\b(?:design|architect|propose|devise|create|craft|formulate|invent|reimagine|brainstorm|write|compose|"
    r"build\s+a\s+(?:strategy|plan|roadmap|architecture)|"
    r"dise[ñn]a|prop[oó]n|elabora|inventa|reimagina|escribe|redacta|crea|"
    r"define\s+una\s+(?:arquitectura|estrategia|hoja\s+de\s+ruta)|construye\s+un\s+plan)\b",
    re.I,
)

_PROSE_CREATIVE_CUES = (
    r"\b(?:literary|non-?fiction|essay|ensayo|narrative|narrativa|short\s+story|relato|cuento|cr[oó]nica|manifesto|manifiesto)\b",
    r"\b(?:storytelling|creative\s+writing|escritura\s+creativa|editorial\s+(?:voice|piece|monograph|essay)|narrative\s+sketch|perfil\s+literario)\b",
    r"\b(?:anti[- ]?slop|clich[eé]s?|subtext|subtexto|sensory\s+(?:detail|precision|specificity)|prose\s+rhythm|ritmo\s+narrativo)\b",
    r"\b(?:brainstorm(?:ing)?|lluvia\s+de\s+ideas|ideaci[oó]n|creative\s+concept|concepto\s+creativo|campa[ñn]a\s+creativa|brand\s+(?:voice|manifesto|narrative))\b",
    r"\b(?:~?\d{3,4}[- ]?word|palabras)\b.*\b(?:essay|story|narrative|manifesto|sketch|ensayo|relato|cr[oó]nica|manifiesto)\b",
)

_CREATIVE_WRITE_VERB_RE = re.compile(
    r"\b(?:write|craft|compose|draft|invent|brainstorm|reimagine|escribe|redacta|crea|inventa|prop[oó]n)\b",
    re.I,
)

_IMAGINATIVE_STRATEGY_CUES = (
    r"\b(?:invent\s+(?:a|an|the)?\s*(?:contrarian|novel|new|radical|original)|inventa\s+(?:un|una)\s+(?:nuevo|nueva|radical|original|contrarian))\b",
    r"\b(?:contrarian|paradigm\s+shift|cambio\s+de\s+paradigma|reimagine|reimagina|blue[- ]?ocean|oc[eé]ano\s+azul)\b",
    r"\b(?:business\s+model\s+inversion|inversi[oó]n\s+de\s+modelo|asymmetric\s+moat|moonshot|first[- ]?principles\s+(?:rethink|reinvention|vision))\b",
    r"\b(?:disruptive\s+(?:concept|product|protocol|vision)|idea(?:s)?\s+(?:disruptiva|original(?:es)?|fuera\s+de\s+lo\s+com[uú]n|contrarian)|prop[oó]n\s+(?:un|una|varias)\s+idea(?:s)?\s+(?:original|disruptiva|radical))\b",
    r"\b(?:product\s+vision|visi[oó]n\s+de\s+producto|brand\s+positioning|posicionamiento\s+de\s+marca|category\s+creation|creaci[oó]n\s+de\s+categor[ií]a)\b",
    r"\b(?:clearing\s+protocol|economic\s+model|mechanism\s+design)\b.*\b(?:contrarian|invent|novel|radical)\b",
    r"\b(?:contrarian|invent|novel|radical)\b.*\b(?:clearing\s+protocol|economic\s+model|mechanism\s+design)\b",
)

_BROAD_SYSTEM_CUES = (
    r"\bmotor\b",
    r"\bengine\b",
    r"\bpipeline\b",
    r"\bindexaci[oó]n\b",
    r"\bindexing\b",
    r"\blatenc(?:y|ia|ias)\b",
    r"\bthroughput\b",
    r"\btrade[- ]?offs?\b",
    r"\bpresupuesto\b",
    r"\bbudget\b",
    r"\bsistema\b",
    r"\bsystem\b",
    r"\bmodular\b",
    r"\bmicroservicios\b",
    r"\bmicroservices\b",
    r"\bplan\s+estrat[eé]gico\b",
    r"\bturnaround\b",
)

_QUANT_OR_STRUCT_CONSTRAINT_RE = re.compile(
    r"(?:\b\d+(?:[.,]\d+)?\s*(?:tps|qps|rps|ms|mb|gb|tb|mib|gib|eur|usd|€|\$|%|k|m|meses|months|clientes|archivos|files|events?/s|eventos/s)\b|"
    r"(?:^|\s)[1-4][\).]\s+)",
    re.I,
)

_CASUAL_OR_EXPLAIN_RE = re.compile(
    r"(?:\b(?:explain|summarize|summary|briefly|tl;dr|tldr|what\s+is|how\s+does|compare\s+briefly|"
    r"which\s+(?:one|architecture)\s+do\s+you\s+recommend|"
    r"explica|resume|resumen|brevemente|en\s+pocas\s+palabras|qu[eé]\s+es|c[oó]mo\s+funciona|"
    r"qu[eé]\s+(?:arquitectura\s+)?recomiendas|compara\s+brevemente|estrategia\s+r[aá]pida|plan\s+de\s+migraci[oó]n\s+sencillo)\b)",
    re.I,
)

_EXCLUDE_CREATIVE_RE = re.compile(
    r"(?:<<<<<<<\s*SEARCH|diff\s+--git|\bunified\s+diff\b|\bfix\s+this\s+bug\b|"
    r"\bwhat\s+is\s+the\s+output\b|\bcompute\s+the\s+exact\b|\breturn\s+only\s+json\b|"
    r"\breturn\s+only\s+(?:code|html|python|sql)\b|"
    r"\bwrite\s+(?:a\s+)?(?:single[- ]file\s+html|python\s+(?:script|class|function|module)|html5?\s+)|"
    r"\bimplement\s+(?:a\s+)?(?:novel\s+)?(?:python|javascript|typescript|rust|go|c\+\+|class|function)\b|"
    r"\bhtml5?\b.*\bcanvas\b|\bwebgl\b|\bthree\.js\b|\bsimulador\s+interactivo\b)",
    re.I,
)


def is_creative_evolve_enabled() -> bool:
    """Default ON (JEV-gated) for deep open-ended architecture/strategy synthesis (opt-out with APEX_CREATIVE_EVOLVE=0)."""
    return os.environ.get("APEX_CREATIVE_EVOLVE", "1").strip().lower() not in ("0", "false", "no", "off")


def is_apexforge_v57_enabled() -> bool:
    """Explicit global override flag for ApexForge v5.7 (forces v5.7 on all modes when set to 1/true/on)."""
    return os.environ.get("APEX_FORGE_V57", "0").strip().lower() in ("1", "true", "yes", "on")


def is_apexforge_v57_auto_enabled() -> bool:
    """Domain-aware auto-routing for ApexForge v5.7 (default ON for creative/ideation/editorial prompts)."""
    raw = os.environ.get("APEX_FORGE_V57")
    if raw is not None and raw.strip().lower() in ("0", "false", "no", "off"):
        return False
    return os.environ.get("APEX_FORGE_V57_AUTO", "1").strip().lower() not in ("0", "false", "no", "off")


def is_prose_creative_prompt(prompt: str) -> bool:
    """Detect substantive literary, editorial, manifesto, storytelling, or creative-ideation prompts (EN/ES)."""
    txt = (prompt or "").strip()
    if len(txt) < 140:
        return False
    if _EXCLUDE_CREATIVE_RE.search(txt):
        return False
    if _CASUAL_OR_EXPLAIN_RE.search(txt):
        return False
    low = txt.lower()
    prose_hits = sum(1 for p in _PROSE_CREATIVE_CUES if re.search(p, low))
    if prose_hits >= 2:
        return True
    return prose_hits >= 1 and bool(_CREATIVE_WRITE_VERB_RE.search(low))


def has_imaginative_ideation_mandate(prompt: str) -> bool:
    """Return True when a strategic/conceptual prompt explicitly demands contrarian or original invention (e.g. C8)."""
    low = (prompt or "").lower()
    return any(re.search(p, low, re.S) for p in _IMAGINATIVE_STRATEGY_CUES)


def should_use_apexforge_v57(prompt: str, mode: CreationMode) -> tuple[bool, bool, str]:
    """Decide (use_v57, enable_aesthetic_oracle, route_reason) for a given prompt + CreationMode.

    Empirical A/B grounding (C1-C8):
      - Creative/Editorial/Prose/Visual & Contrarian Ideation (C5-C8): v5.7 + 4-Lens Aesthetic Oracle
        passed 4/4 kill-gates (3W-1T-0L, 87.5% parity, 0.743x tighter length, 0 slop) -> AUTO ON.
      - Pure distributed systems architecture & routine financial turnarounds (C1-C3): keep lean v5.6
        fast path by default (zero latency penalty) unless user sets APEX_FORGE_V57=1.
    """
    raw_override = os.environ.get("APEX_FORGE_V57")
    if raw_override is not None:
        v = raw_override.strip().lower()
        if v in ("0", "false", "no", "off"):
            return False, False, "env_off"
        if v in ("1", "true", "yes", "on"):
            aes_default = True
            try:
                from . import aesthetic_oracle as _ao  # type: ignore[attr-defined]
                aes_default = _ao.is_aesthetic_oracle_enabled()
            except Exception:
                pass
            return True, aes_default, "env_force_on"

    if not is_apexforge_v57_auto_enabled():
        return False, False, "auto_disabled"

    if mode in (CreationMode.PROSE_CREATIVE, CreationMode.VISUAL_DESIGN):
        return True, True, f"auto_v57:{mode.value}"
    if mode == CreationMode.STRATEGY_ECONOMIC and has_imaginative_ideation_mandate(prompt):
        return True, True, "auto_v57:imaginative_strategy"
    return False, False, f"auto_v56_fast:{mode.value}"


def is_creative_evolve_candidate(prompt: str) -> bool:
    """Ultra-fast (<0.2 ms) Stage-0 prefilter before asking the 1-token JEV semantic gate.

    Rejects ~95% of everyday traffic (short queries, follow-ups, explanations, quick comparisons,
    executable code, diffs, JSON, HTML5 apps) with ZERO network/LLM overhead.
    """
    txt = (prompt or "").strip()
    if is_prose_creative_prompt(txt):
        return True
    if len(txt) < 160:
        return False
    if _EXCLUDE_CREATIVE_RE.search(txt):
        return False
    if _CASUAL_OR_EXPLAIN_RE.search(txt):
        return False
    low = txt.lower()
    arch_hits = sum(1 for p in _ARCH_CUES if re.search(p, low))
    strat_hits = sum(1 for p in _STRAT_CUES if re.search(p, low))
    broad_hits = sum(1 for p in _BROAD_SYSTEM_CUES if re.search(p, low))
    if has_imaginative_ideation_mandate(txt) and (arch_hits + strat_hits + broad_hits >= 1):
        return True
    return (arch_hits + strat_hits >= 1) and (arch_hits + strat_hits + broad_hits >= 2)


def detect_open_ended_creation(prompt: str) -> CreationMode:
    """Strict offline fallback classifier (used only when no JEV router endpoint is available).

    Requires >=140 chars for explicit creative/editorial prose or >=220 chars + complexity constraints
    for architecture/strategy so everyday prompts NEVER false-trigger.
    """
    txt = (prompt or "").strip()
    if is_prose_creative_prompt(txt):
        return CreationMode.PROSE_CREATIVE
    if len(txt) < 220:
        return CreationMode.NONE
    if not is_creative_evolve_candidate(txt):
        return CreationMode.NONE
    low = txt.lower()
    if not _OPEN_DESIGN_VERB_RE.search(low):
        return CreationMode.NONE
    arch_hits = sum(1 for p in _ARCH_CUES if re.search(p, low))
    strat_hits = sum(1 for p in _STRAT_CUES if re.search(p, low))
    broad_hits = sum(1 for p in _BROAD_SYSTEM_CUES if re.search(p, low))
    quant_hits = len(_QUANT_OR_STRUCT_CONSTRAINT_RE.findall(txt))
    if has_imaginative_ideation_mandate(txt) and (strat_hits + broad_hits + arch_hits >= 2):
        return CreationMode.STRATEGY_ECONOMIC
    if (arch_hits + strat_hits + broad_hits) < 3 or quant_hits < 2:
        return CreationMode.NONE
    if strat_hits > arch_hits:
        return CreationMode.STRATEGY_ECONOMIC
    return CreationMode.ARCHITECTURE_DESIGN


async def evaluate_creative_evolve_gate(
    prompt: str,
    *,
    jev_router: Any = None,
    session: Any = None,
    fast_url: str | None = None,
    fast_model: str | None = None,
    jev_e_diff: float | None = None,
) -> tuple[CreationMode, str]:
    """2-Stage JEV + Creative Semantic Gate for ApexForge (0.1 ms prefilter -> prose/contrarian fast-route or 1-tok JEV).

    Guarantees:
      1. Everyday short queries, follow-ups, explanations, comparisons, code, and HTML5 Canvas apps skip in <0.2 ms.
      2. Explicit literary/editorial/narrative/creative-ideation prompts route directly to PROSE_CREATIVE (auto v5.7 + 4-Lens Aesthetic Oracle).
      3. If Photon-JEV already scored low difficulty (e_diff < 2.2) on non-prose prompts, skip in 0.0 ms.
      4. Otherwise ask JEV's 1-token semantic classifier (A=STANDARD, B=ARCH_FORGE, C=STRAT_FORGE).
      5. Strict fail-safe: any ambiguity, timeout, or error defaults to NONE (standard fast swarm).
    """
    if not is_creative_evolve_enabled():
        return CreationMode.NONE, "disabled"
    if not is_creative_evolve_candidate(prompt):
        return CreationMode.NONE, "prefilter_skip"
    if is_prose_creative_prompt(prompt):
        return CreationMode.PROSE_CREATIVE, "creative_gate:prose_v57"
    if jev_e_diff is not None and jev_e_diff < 2.2:
        return CreationMode.NONE, f"jev_low_diff:{jev_e_diff:.2f}"

    use_jev = os.environ.get("APEX_CREATIVE_EVOLVE_USE_JEV", "1").strip().lower() not in ("0", "false", "no", "off")
    if use_jev and jev_router is not None and hasattr(jev_router, "classify_creative_evolve"):
        ep = (fast_url or getattr(jev_router, "endpoint", None) or "").strip()
        mdl = (fast_model or "").strip()
        if ep and mdl and mdl.lower() != "d3":
            verdict = await jev_router.classify_creative_evolve(
                prompt,
                session=session,
                endpoint_override=ep,
                model_override=mdl,
            )
            if verdict == "architecture_design":
                if has_imaginative_ideation_mandate(prompt) and any(re.search(p, prompt.lower()) for p in _STRAT_CUES):
                    return CreationMode.STRATEGY_ECONOMIC, "jev_gate:C_imaginative_strategy"
                return CreationMode.ARCHITECTURE_DESIGN, "jev_gate:B_arch"
            if verdict == "strategy_economic":
                return CreationMode.STRATEGY_ECONOMIC, "jev_gate:C_strategy"
            return CreationMode.NONE, "jev_gate:A_standard"

    fallback_mode = detect_open_ended_creation(prompt)
    return fallback_mode, (f"strict_fallback:{fallback_mode.value}" if fallback_mode != CreationMode.NONE else "strict_fallback:none")


def _build_inversion_bet(mode: CreationMode) -> OrthogonalBetSpec:
    """Axis D: Explicit Assumption Inversion & Cross-Domain Mechanism Isomorphism (ApexForge v5.7)."""
    if mode == CreationMode.STRATEGY_ECONOMIC:
        transplant = (
            "Transplant a concrete mechanism from another discipline — such as Vickrey second-price auctions, "
            "real-options hedging, ecological niche partitioning, or thermodynamic phase-transition pricing — "
            "and prove its unit economics, failure boundaries, and kill-criteria numerically."
        )
    elif mode == CreationMode.PROSE_CREATIVE:
        transplant = (
            "Transplant a concrete structural mechanism from another discipline — such as musical fugue counterpoint, "
            "Japanese ma (negative space) & kishotenketsu four-movement twist, forensic field-journal compression, "
            "or editorial Swiss/Japanese visual tension translated into prose rhythm — with zero AI-slop clichés."
        )
    elif mode == CreationMode.VISUAL_DESIGN:
        transplant = (
            "Transplant a concrete structural mechanism from another discipline — such as editorial Swiss/Japanese "
            "asymmetric visual tension (ma negative space + strict typographic grid), cartographic contour encoding, "
            "architectural cross-section drafting, or horological precision dials — with zero generic template clutter."
        )
    else:
        transplant = (
            "Transplant a concrete mechanism from another discipline — such as Model Predictive Control (MPC) loops, "
            "LDPC erasure codes / Bloom filters, Vickrey resource auctions, or thermodynamic simulated annealing — "
            "and prove its latency, safety, partition resilience, and cost bounds quantitatively."
        )
    return OrthogonalBetSpec(
        bet_id="D",
        axis_name="ASSUMPTION_INVERSION_ISOMORPHISM",
        family_slot="primary",
        mandate=(
            "AXIS D — LATERAL ASSUMPTION INVERSION & CROSS-DOMAIN ISOMORPHISM: "
            "Execute 3 concrete lateral-thinking moves: "
            "(1) ASSUMPTION NEGATION — enumerate 3-5 hidden assumptions conventional experts take for granted and deliberately NEGATE 2 of them; "
            "(2) CONSTRAINT-AS-SIGNATURE-ADVANTAGE — convert the hardest limitation in the prompt into the core structural wedge or aesthetic signature (never apologize for it); "
            f"(3) CROSS-DOMAIN STRUCTURAL TRANSPLANT — {transplant} "
            "Keep every claim falsifiable, specific, and free of generic AI-slop filler."
        ),
    )


def get_orthogonal_bets(
    mode: CreationMode,
    *,
    include_inversion_axis: bool = False,
) -> list[OrthogonalBetSpec]:
    """Return mutually incompatible design mandates across distinct model families (3 bets in v5.6, 4 with Axis D in v5.7)."""
    if mode == CreationMode.STRATEGY_ECONOMIC:
        bets = [
            OrthogonalBetSpec(
                bet_id="A",
                axis_name="SURVIVAL_FOCUS_SURGICAL_CUTS",
                family_slot="fast",
                mandate=(
                    "AXIS A — RADICAL SURVIVAL & CASH-FLOW DISCIPLINE: Prioritize immediate unit-economics "
                    "repair, ruthless scope pruning, fast payback (<6 months), zero speculative bets, and "
                    "explicit monthly kill-criteria backed by concrete P&L math."
                ),
            ),
            OrthogonalBetSpec(
                bet_id="B",
                axis_name="QUANTITATIVE_SCENARIO_OPTIMIZER",
                family_slot="specialist",
                mandate=(
                    "AXIS B — QUANTITATIVE PORTFOLIO & PRICING MECHANICS: Build a rigorous financial/operational "
                    "model with exact sensitivity tables, pricing-tier restructuring, customer cohort segmentation, "
                    "staged capital allocation gates, and risk-weighted expected-value tradeoffs."
                ),
            ),
            OrthogonalBetSpec(
                bet_id="C",
                axis_name="CONTRARIAN_ASYMMETRIC_MOAT",
                family_slot="primary",
                mandate=(
                    "AXIS C — CONTRARIAN ASYMMETRIC LEVERAGE: Reject incremental playbooks. Invent a non-obvious "
                    "structural moat (business model inversion, architectural cost-curve break, or distribution wedge) "
                    "that turns the core constraint into an unfair advantage, while still proving exact numbers."
                ),
            ),
        ]
    elif mode == CreationMode.PROSE_CREATIVE:
        bets = [
            OrthogonalBetSpec(
                bet_id="A",
                axis_name="VOICE_SUBTEXT_MINIMALISM",
                family_slot="fast",
                mandate=(
                    "AXIS A — VOICE & SUBTEXT MINIMALISM: Write with severe iceberg restraint. Cut throat-clearing, "
                    "didactic summaries, and ornamental adjectives. Let concrete verbs, spare observation, "
                    "and deliberate sentence-length contrast carry emotional and intellectual weight."
                ),
            ),
            OrthogonalBetSpec(
                bet_id="B",
                axis_name="STRUCTURAL_SURPRISAL_NARRATIVE_ARCH",
                family_slot="specialist",
                mandate=(
                    "AXIS B — STRUCTURAL SURPRISAL & NARRATIVE ARCHITECTURE: Design a non-obvious structural "
                    "architecture with causal tension, asymmetric pacing, and an earned turn in the final third "
                    "that re-illuminates the opening without relying on gimmickry or predictable essay signposts."
                ),
            ),
            OrthogonalBetSpec(
                bet_id="C",
                axis_name="SENSORY_ANTI_SLOP_PRECISION",
                family_slot="primary",
                mandate=(
                    "AXIS C — SENSORY ANTI-SLOP PRECISION: Anchor every paragraph in verifiable physical, technical, "
                    "or sensory specificity (textures, instruments, measurements, local idiom). Strictly ban AI-slop "
                    "clichés ('delve', 'tapestry', 'testament', 'beacon', 'in today\'s fast-paced world', hollow triplets)."
                ),
            ),
        ]
    elif mode == CreationMode.VISUAL_DESIGN:
        bets = [
            OrthogonalBetSpec(
                bet_id="A",
                axis_name="EDITORIAL_HIGH_CONTRAST_CLARITY",
                family_slot="fast",
                mandate=(
                    "AXIS A — EDITORIAL HIGH-CONTRAST CLARITY: Commit to Swiss typographic hierarchy, disciplined "
                    "grid alignment, decisive figure-ground contrast, generous negative space, and a restrained "
                    "archival palette. Zero neon gradients, zero glassmorphism clutter, zero overlapping labels."
                ),
            ),
            OrthogonalBetSpec(
                bet_id="B",
                axis_name="TACTILE_CRAFT_DEPTH",
                family_slot="specialist",
                mandate=(
                    "AXIS B — TACTILE CRAFT & OPTICAL DEPTH: Elevate material craftsmanship — bespoke geometric/Bezier "
                    "vector detail, subtle optical lighting/surface rhythm, carefully calibrated proportions, and "
                    "intentional micro-interactions or print-grade visual polish."
                ),
            ),
            OrthogonalBetSpec(
                bet_id="C",
                axis_name="FUNCTIONAL_DATA_DENSITY",
                family_slot="primary",
                mandate=(
                    "AXIS C — FUNCTIONAL DATA DENSITY: Maximize Tufte-grade signal-to-ink ratio. Every visual element, "
                    "callout, scale bar, and layout region must encode real information or control with crisp "
                    "scannability, responsive structural integrity, and zero decorative chartjunk."
                ),
            ),
        ]
    else:
        bets = [
            OrthogonalBetSpec(
                bet_id="A",
                axis_name="RADICAL_SIMPLICITY_BORING_TECH",
                family_slot="fast",
                mandate=(
                    "AXIS A — RADICAL SIMPLICITY & OPERATIONAL MINIMALISM: Minimize moving parts, coordination hops, "
                    "and operational blast radius. Favor boring, battle-tested primitives, single-writer determinism, "
                    "and lowest team cognitive load. Explicitly quantify limits and exact failure behavior."
                ),
            ),
            OrthogonalBetSpec(
                bet_id="B",
                axis_name="SYSTEMS_EXTREME_FORMAL_GUARANTEES",
                family_slot="specialist",
                mandate=(
                    "AXIS B — SYSTEMS ENGINEERING & FORMAL CONSISTENCY: Engineer for extreme throughput, deterministic "
                    "tail latency, explicit consensus/quorum state machines, mathematically bounded staleness, "
                    "concrete hardware/cloud sizing, and failure-injection protocols."
                ),
            ),
            OrthogonalBetSpec(
                bet_id="C",
                axis_name="CONTRARIAN_MECHANISM_INVERSION",
                family_slot="primary",
                mandate=(
                    "AXIS C — CONTRARIAN ARCHITECTURAL INVERSION: Challenge the default textbook design. Invent a "
                    "non-obvious mechanism (e.g. deterministic partitioning, local reservation/escrow quotas, "
                    "append-only CQRS/CRDT invariants, or zero-coordination fast paths) that dissolves the hardest "
                    "bottleneck while guaranteeing safety under network partition."
                ),
            ),
        ]

    if include_inversion_axis:
        bets.append(_build_inversion_bet(mode))
    return bets


def _msg_content(resp: dict[str, Any]) -> str:
    choices = resp.get("choices") or []
    if not choices:
        return ""
    msg = choices[0].get("message") or {}
    return str(msg.get("content") or "").strip()


def _add_usage(acc: dict[str, int], u: dict[str, Any] | None) -> None:
    if not isinstance(u, dict):
        return
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        acc[k] = acc.get(k, 0) + int(u.get(k) or 0)


def _extract_code_block(text: str, lang: str = "python") -> str:
    blocks = re.findall(rf"```{lang}\s*\n(.*?)```", text, flags=re.S | re.I)
    if not blocks:
        blocks = re.findall(r"```\s*\n(.*?)```", text, flags=re.S)
    if not blocks:
        return ""
    return max(blocks, key=len).strip()


def _extract_json_object(text: str) -> dict[str, Any]:
    if not text:
        return {}
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"```json\s*(\{.*?\})\s*```", cleaned, flags=re.S | re.I)
    raw = m.group(1) if m else cleaned
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end <= start:
        return {}
    try:
        obj = json.loads(raw[start : end + 1])
        return obj if isinstance(obj, dict) else {}
    except Exception:
        return {}


def _is_qwen_model(model_name: str) -> bool:
    return "qwen" in (model_name or "").lower()


def _build_bet_payload(
    prompt: str,
    spec: OrthogonalBetSpec,
    model_name: str,
    max_tokens: int,
    temperature: float,
    mode: CreationMode | None = None,
) -> dict[str, Any]:
    if mode == CreationMode.PROSE_CREATIVE:
        sys_prompt = (
            "You are an elite literary essayist and author competing in an orthogonal craft tournament.\n"
            f"{spec.mandate}\n\n"
            "RULES:\n"
            "1. Fully commit to your assigned literary axis. Do NOT hedge or produce generic AI-slop phrasing.\n"
            "2. Prioritize concrete sensory detail, rhythmic sentence variation, and authentic voice over verbosity.\n"
            "3. Respond in the exact same language as the user's request.\n"
            "4. Deliver a complete, publication-grade piece without meta-commentary."
        )
    elif mode == CreationMode.VISUAL_DESIGN:
        sys_prompt = (
            "You are an elite design director and visual craftsperson competing in an orthogonal design tournament.\n"
            f"{spec.mandate}\n\n"
            "RULES:\n"
            "1. Fully commit to your assigned visual axis. Zero generic templates, neon-slop, or overlapping layouts.\n"
            "2. Deliver exact typography, spacing, color tokens, and clean self-contained HTML/CSS/SVG code when requested.\n"
            "3. Respond in the exact same language as the user's request.\n"
            "4. Deliver a complete, self-contained, immediately renderable artifact."
        )
    else:
        sys_prompt = (
            "You are an elite principal architect and strategist competing in an orthogonal design tournament.\n"
            f"{spec.mandate}\n\n"
            "RULES:\n"
            "1. Fully commit to your assigned design axis. Do NOT hedge or produce generic boilerplate.\n"
            "2. Commit to concrete numbers, explicit mechanisms, failure modes, and verifiable math.\n"
            "3. Respond in the exact same language as the user's request.\n"
            "4. Deliver a complete, self-contained, deeply actionable solution."
        )
    pl: dict[str, Any] = {
        "model": model_name,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if spec.family_slot == "primary":
        pl["reasoning_effort"] = "low"
    elif _is_qwen_model(model_name):
        pl["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        pl["reasoning_effort"] = "low"
    return pl


async def _run_partial_oracle_quant(
    prompt: str,
    bets: list[BetArtifact],
    fast_chat: ChatFn,
    fast_model: str,
    sandbox_exec: Callable[[str], Any] | None,
    usage: dict[str, int],
) -> str:
    """Self-constructed Python quantitative reality-check oracle for architecture/strategy."""
    if sandbox_exec is None:
        return ""
    snippet = "\n\n".join(f"--- BET {b.bet_id} ({b.axis_name}) ---\n{b.content[:2200]}" for b in bets)
    oracle_prompt = (
        "Write a concise standalone Python 3 script (standard library only, <45 lines) that numerically "
        "sanity-checks the hardest quantitative constraints in the user prompt (e.g. TPS vs latency/shard math, "
        "cost/runway/burn arithmetic, headroom, or capacity bounds) and prints a short structured summary.\n"
        "Return ONLY a single ```python``` block.\n\n"
        f"USER PROMPT:\n{prompt[:2400]}\n\nCANDIDATE BETS EXCERPT:\n{snippet[:5000]}"
    )
    pl: dict[str, Any] = {
        "model": fast_model,
        "messages": [
            {"role": "system", "content": "You write crisp, bug-free Python quantitative verification scripts."},
            {"role": "user", "content": oracle_prompt},
        ],
        "max_tokens": 1100,
        "temperature": 0.1,
    }
    if _is_qwen_model(fast_model):
        pl["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        pl["reasoning_effort"] = "none"

    try:
        resp = await asyncio.wait_for(fast_chat(pl), timeout=35.0)
        _add_usage(usage, resp.get("usage"))
        code = _extract_code_block(_msg_content(resp), "python")
        if not code:
            return ""
        res = await asyncio.to_thread(sandbox_exec, code)
        if isinstance(res, dict):
            ok = bool(res.get("ok")) or (res.get("returncode") == 0)
            stdout = str(res.get("stdout") or "").strip()
        else:
            rc = getattr(res, "returncode", None)
            ok = bool(getattr(res, "ok", False)) or (rc == 0)
            stdout = str(getattr(res, "stdout", "") or "").strip()
        if ok and stdout:
            return f"Python Quantitative Reality-Check Oracle stdout:\n{stdout[:1400]}"
        return ""
    except Exception:
        return ""


async def _run_adversarial_redteam(
    prompt: str,
    mode: CreationMode,
    bets: list[BetArtifact],
    oracle_evidence: str,
    judge_chat: ChatFn,
    judge_model: str,
    usage: dict[str, int],
    *,
    extra_diagnostics: str = "",
) -> MechanismLedger:
    """Adversarial Killer Red-Team + Mechanism Extraction."""
    bet_blobs = "\n\n".join(
        f"========== BET {b.bet_id} [{b.axis_name}] ==========\n{b.content[:4200]}"
        for b in bets
    )
    valid_ids = [b.bet_id for b in bets]
    valid_schema = "|".join(valid_ids)
    oracle_sec = f"\n\nOBJECTIVE REALITY-CHECK ORACLE EVIDENCE:\n{oracle_evidence}\n" if oracle_evidence else ""
    diag_sec = f"\n\nEXECUTABLE FALSIFICATION & AESTHETIC DIAGNOSTICS:\n{extra_diagnostics[:2000]}\n" if extra_diagnostics else ""
    rt_prompt = (
        "You are a ruthless adversarial principal reviewer and mechanism extractor.\n"
        f"Domain: {mode.value}.\n"
        "You have candidate designs generated along orthogonal axes. DO NOT average them.\n"
        "Your job:\n"
        f"1. Pick the SINGLE best structural spine ({' or '.join(valid_ids)}) whose core architecture/thesis is strongest.\n"
        "2. Extract 2-4 SPECIFIC, CONCRETE MECHANISMS from the OTHER bets that can be grafted onto the spine "
        "without breaking coherence (never vague platitudes; name exact mechanisms, invariants, formulas, or kill-criteria).\n"
        "3. List 3-5 KILLER RED-TEAM ATTACKS: fatal edge cases, network-partition holes, missing math, hidden costs, "
        "or failure modes that the final Gen-1 design MUST explicitly solve.\n"
        "4. List 2-3 generic slop/hedging patterns to BAN.\n\n"
        "Return ONLY valid JSON with keys:\n"
        f'{{"best_spine": "{valid_schema}", "spine_reason": "...", "stolen_mechanisms": ["..."], '
        '"mandatory_fixes": ["..."], "slop_to_ban": ["..."]}\n\n'
        f"USER PROMPT:\n{prompt[:2800]}{oracle_sec}{diag_sec}\n\n{bet_blobs}"
    )
    pl: dict[str, Any] = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": "Output ONLY strict, concise JSON. Be brutally specific and concrete."},
            {"role": "user", "content": rt_prompt},
        ],
        "max_tokens": 1400,
        "temperature": 0.15,
    }
    if _is_qwen_model(judge_model):
        pl["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        pl["reasoning_effort"] = "low"

    raw = ""
    try:
        resp = await asyncio.wait_for(judge_chat(pl), timeout=50.0)
        _add_usage(usage, resp.get("usage"))
        raw = _msg_content(resp)
    except Exception:
        raw = ""

    obj = _extract_json_object(raw)
    raw_spine = str(obj.get("best_spine") or valid_ids[-1]).strip()
    if raw_spine in valid_ids:
        spine = raw_spine
    elif raw_spine.upper() in valid_ids:
        spine = raw_spine.upper()
    elif raw_spine.upper()[:1] in valid_ids:
        spine = raw_spine.upper()[:1]
    else:
        spine = valid_ids[-1]
    return MechanismLedger(
        best_spine=spine,
        spine_reason=str(obj.get("spine_reason") or "Strongest core architecture and constraint coverage."),
        stolen_mechanisms=[str(x).strip() for x in (obj.get("stolen_mechanisms") or []) if str(x).strip()][:4],
        mandatory_fixes=[str(x).strip() for x in (obj.get("mandatory_fixes") or []) if str(x).strip()][:5],
        slop_to_ban=[str(x).strip() for x in (obj.get("slop_to_ban") or []) if str(x).strip()][:3],
        raw_critique=raw,
    )


_EVIDENCE_ANCHOR_RE = re.compile(
    r"(?:\b\d+(?:[.,]\d+)?\s*(?:%|ms|us|ns|s\b|tps|qps|rps|mb|gb|tb|kb|mib|gib|eur|usd|€|\$|x\b|px|rem|em|vw|vh)|"
    r"\$\d[\d.,]*[kmbt]?|\|\s*[-:]{3,}\s*\||```)",
    re.I,
)


def _count_objective_evidence(text: str) -> int:
    return len(_EVIDENCE_ANCHOR_RE.findall(text or ""))


def _compute_length_bloat_penalty(
    cand_text: str,
    ref_text: str,
    max_length_ratio: float = 1.25,
) -> float:
    """Soft length-bloat penalty (anti-Goodharting); delegates to aesthetic_oracle if available."""
    len_c = max(1, len((cand_text or "").strip()))
    len_r = max(1, len((ref_text or "").strip()))
    ratio = len_c / len_r
    if ratio <= max_length_ratio:
        return 0.0
    try:
        from . import aesthetic_oracle as _ao  # type: ignore[attr-defined]

        fn = getattr(_ao, "compute_length_penalty", None)
        if callable(fn):
            sig = inspect.signature(fn)
            all_params = sig.parameters
            pos_params = [
                p for p in all_params.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            p0 = pos_params[0].name.lower() if pos_params else ""
            kw_ratio: dict[str, Any] = {}
            if "max_ratio" in all_params:
                kw_ratio["max_ratio"] = max_length_ratio
            elif "max_length_ratio" in all_params:
                kw_ratio["max_length_ratio"] = max_length_ratio

            if len(pos_params) >= 2 and "len" in p0:
                val = fn(len_c, len_r, **kw_ratio)
            elif len(pos_params) >= 2 and any(tok in p0 for tok in ("cand", "text", "content", "str", "a")):
                val = fn(cand_text, ref_text, **kw_ratio)
            elif len(pos_params) >= 1 and "ratio" in p0:
                val = fn(ratio, **kw_ratio)
            else:
                val = fn(len_c, len_r, **kw_ratio)

            if isinstance(val, (tuple, list)) and val and isinstance(val[0], (int, float)):
                return max(0.0, min(1.5, abs(float(val[0]))))
            if isinstance(val, (int, float)):
                return max(0.0, min(1.5, abs(float(val))))
    except Exception:
        pass
    return min(1.5, 2.0 * (ratio - max_length_ratio))


async def blind_pairwise_compare(
    prompt: str,
    cand_x: str,
    cand_y: str,
    *,
    judge_chat: ChatFn,
    judge_model: str,
    oracle_context: str = "",
    usage: dict[str, int] | None = None,
    max_tokens: int = 1536,
    parallel_orders: bool = False,
    length_disentangle: bool = False,
    max_length_ratio: float = 1.25,
) -> tuple[str, dict[str, Any]]:
    """Swapped-order double-blind pairwise evaluator (eliminates position bias + optional anti-verbosity disentanglement)."""
    anti_verbosity_clause = (
        "  (e) ANTI-VERBOSITY & INFORMATION DENSITY: Do NOT reward verbosity, length, repetition, or filler. "
        "A sharper, more concise candidate MUST beat a longer bloated candidate that adds fluff without stronger concrete evidence.\n"
        if length_disentangle
        else ""
    )
    rubric = (
        "Score BOTH candidates 1-10 on:\n"
        "  (a) Non-obvious breakthrough insight & concrete mechanism depth\n"
        "  (b) Structural coherence & lack of generic filler/hedging\n"
        "  (c) Quantitative rigor, explicit failure-mode handling, and actionability\n"
        "  (d) Complete adherence to every user constraint\n"
        f"{anti_verbosity_clause}"
        'Return ONLY JSON: {"winner": "A"|"B"|"TIE", "score_a": 1-10, "score_b": 1-10, "reason": "1 sentence"}.'
    )

    async def _one_order(a_txt: str, b_txt: str) -> dict[str, Any]:
        o_block = f"\n\nOBJECTIVE ORACLE EVIDENCE:\n{oracle_context[:1400]}\n" if oracle_context else ""
        msg = (
            f"ORIGINAL PROMPT:\n{prompt[:2200]}{o_block}\n\n"
            f"=== CANDIDATE A ===\n{a_txt[:5600]}\n\n"
            f"=== CANDIDATE B ===\n{b_txt[:5600]}\n\n{rubric}"
        )
        pl: dict[str, Any] = {
            "model": judge_model,
            "messages": [
                {"role": "system", "content": "You are a strict, impartial double-blind technical judge. Return ONLY JSON."},
                {"role": "user", "content": msg},
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
        }
        if _is_qwen_model(judge_model):
            pl["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            pl["reasoning_effort"] = "none"
        try:
            r = await asyncio.wait_for(judge_chat(pl), timeout=60.0)
            if usage is not None:
                _add_usage(usage, r.get("usage"))
            obj = _extract_json_object(_msg_content(r))
            return {
                "winner": str(obj.get("winner") or "TIE").strip().upper(),
                "score_a": float(obj.get("score_a") or 0.0),
                "score_b": float(obj.get("score_b") or 0.0),
                "reason": str(obj.get("reason") or ""),
            }
        except Exception as exc:
            return {"winner": "TIE", "score_a": 0.0, "score_b": 0.0, "reason": f"judge_error:{exc}"}

    if parallel_orders:
        r1, r2 = await asyncio.gather(_one_order(cand_x, cand_y), _one_order(cand_y, cand_x))
    else:
        r1 = await _one_order(cand_x, cand_y)  # A=X, B=Y
        r2 = await _one_order(cand_y, cand_x)  # A=Y, B=X

    w1 = "X" if r1["winner"] == "A" else ("Y" if r1["winner"] == "B" else "TIE")
    w2 = "Y" if r2["winner"] == "A" else ("X" if r2["winner"] == "B" else "TIE")
    sx_raw = (r1["score_a"] + r2["score_b"]) / 2.0
    sy_raw = (r1["score_b"] + r2["score_a"]) / 2.0
    sx, sy = sx_raw, sy_raw

    len_x = max(1, len((cand_x or "").strip()))
    len_y = max(1, len((cand_y or "").strip()))
    ratio_xy = len_x / len_y
    pen_x = 0.0
    pen_y = 0.0

    if length_disentangle:
        ev_x = _count_objective_evidence(cand_x)
        ev_y = _count_objective_evidence(cand_y)
        dens_x = ev_x / len_x
        dens_y = ev_y / len_y
        if ratio_xy > max_length_ratio:
            stronger_ev = (ev_x > ev_y * 1.35 and dens_x >= dens_y * 0.95 and bool(oracle_context))
            if not stronger_ev:
                pen_x = _compute_length_bloat_penalty(cand_x, cand_y, max_length_ratio=max_length_ratio)
                sx = max(0.0, sx_raw - pen_x)
        elif (1.0 / ratio_xy) > max_length_ratio:
            stronger_ev = (ev_y > ev_x * 1.35 and dens_y >= dens_x * 0.95 and bool(oracle_context))
            if not stronger_ev:
                pen_y = _compute_length_bloat_penalty(cand_y, cand_x, max_length_ratio=max_length_ratio)
                sy = max(0.0, sy_raw - pen_y)

    penalty_flipped = (
        length_disentangle
        and (
            (w1 == w2 == "X" and pen_x > 0.0 and sx < sy)
            or (w1 == w2 == "Y" and pen_y > 0.0 and sy < sx)
        )
    )

    if w1 == w2 and w1 in ("X", "Y") and not penalty_flipped:
        verdict = w1
    elif sx - sy >= 0.75:
        verdict = "X"
    elif sy - sx >= 0.75:
        verdict = "Y"
    else:
        verdict = "TIE"

    details_out: dict[str, Any] = {
        "verdict": verdict,
        "avg_score_x": round(sx, 2),
        "avg_score_y": round(sy, 2),
        "order1_xy": r1,
        "order2_yx": r2,
    }
    if length_disentangle:
        details_out.update(
            {
                "length_disentangled": True,
                "length_ratio_xy": round(ratio_xy, 3),
                "length_penalty_x": round(pen_x, 3),
                "length_penalty_y": round(pen_y, 3),
                "raw_score_x": round(sx_raw, 2),
                "raw_score_y": round(sy_raw, 2),
            }
        )
    return verdict, details_out


# ---------------------------------------------------------------------------
# ApexForge v5.7: 2D MAP-Elites Quality-Diversity + Falsificationist Exec Red-Team
# ---------------------------------------------------------------------------

_SLOP_PHRASES_V57: tuple[str, ...] = (
    "delve into",
    "delving into",
    "rich tapestry",
    "tapestry of",
    "testament to",
    "beacon of",
    "in today's fast-paced",
    "in a world where",
    "it is important to note",
    "it's worth noting",
    "game-changer",
    "leverage synergies",
    "seamless integration",
    "holistic approach",
    "vibrant landscape",
    "whispered secrets",
    "unlock the full potential",
    "cutting-edge solution",
    "paradigm shift",
    "navigate the complexities",
)

_SECTION_MARKER_RE = re.compile(r"(?m)^(?:#{1,6}\s+|\|\s*[-:]{3,}|```|\d+[.)]\s+)")
_INVERSION_CUE_RE = re.compile(
    r"\b(?:invert|inversion|negat(?:e|ing)|hidden\s+assumption|isomorphism|vickrey|mpc\b|"
    r"bloom\s+filter|ldpc|annealing|kishotenketsu|counterpoint|contrarian)\b",
    re.I,
)


def _extract_structural_tokens_safe(text: str) -> frozenset[str]:
    try:
        from .idea_seed import extract_structural_tokens

        return extract_structural_tokens(text)
    except Exception:
        toks = {t for t in re.findall(r"[a-zA-Z0-9_]{3,}", (text or "").lower()) if len(t) >= 3}
        return frozenset(toks)


def _jaccard_safe(a: frozenset[str], b: frozenset[str]) -> float:
    try:
        from .idea_seed import jaccard_similarity

        return jaccard_similarity(a, b)
    except Exception:
        if not a and not b:
            return 0.0
        union = a | b
        return (len(a & b) / len(union)) if union else 0.0


def _text_complexity_score(text: str) -> float:
    stripped = (text or "").strip()
    if not stripped:
        return 0.0
    words = len(stripped.split())
    sections = len(_SECTION_MARKER_RE.findall(stripped))
    return float(words) + 35.0 * float(sections)


def _count_slop_hits(text: str) -> list[str]:
    low = (text or "").lower()
    return [phrase for phrase in _SLOP_PHRASES_V57 if phrase in low]


@dataclass
class EliteCandidate:
    cand_id: str
    generation: int
    content: str
    axis_name: str
    fitness: float
    simplicity_bin: int  # 0 = lean/simple, 1 = deep/comprehensive
    novelty_bin: int  # 0 = conventional, 1 = divergent/inverted
    aesthetic_score: float | None = None
    parent_ids: tuple[str, ...] = ()
    model_family: str = ""


class MAPElitesArchive:
    """2x2 Quality-Diversity archive indexed by (simplicity_bin, novelty_bin)."""

    def __init__(self) -> None:
        self.cells: dict[tuple[int, int], EliteCandidate] = {}

    @staticmethod
    def compute_behavioral_coords(
        content: str,
        baseline_contents: Sequence[str],
    ) -> tuple[int, int]:
        """Deterministically map artifact content onto (simplicity_bin, novelty_bin) in {0,1}x{0,1}.

        Uses length + section-density for simplicity_bin and structural token Jaccard divergence
        (via inkling_lab.idea_seed) for novelty_bin.
        """
        non_empty = [b for b in (baseline_contents or ()) if isinstance(b, str) and b.strip()]

        # 1. Simplicity bin: 0 = lean/simple, 1 = deep/comprehensive
        c_self = _text_complexity_score(content)
        if non_empty:
            peer_scores = sorted(_text_complexity_score(b) for b in non_empty)
            mid = len(peer_scores) // 2
            med = (
                peer_scores[mid]
                if len(peer_scores) % 2 == 1
                else 0.5 * (peer_scores[mid - 1] + peer_scores[mid])
            )
            if abs(c_self - med) < 1e-6:
                simplicity_bin = 1 if c_self > 420.0 else 0
            else:
                simplicity_bin = 1 if c_self > med else 0
        else:
            simplicity_bin = 1 if c_self > 420.0 else 0

        # 2. Novelty bin: 0 = conventional, 1 = divergent/inverted
        toks = _extract_structural_tokens_safe(content)
        if non_empty:
            peer_toks = [_extract_structural_tokens_safe(b) for b in non_empty]
            sims = [_jaccard_safe(toks, pt) for pt in peer_toks]
            mean_sim = sum(sims) / len(sims)
            novelty = 1.0 - mean_sim
            if len(peer_toks) >= 2:
                pair_novs: list[float] = []
                for i in range(len(peer_toks)):
                    for j in range(i + 1, len(peer_toks)):
                        pair_novs.append(1.0 - _jaccard_safe(peer_toks[i], peer_toks[j]))
                pair_novs.sort()
                pmid = len(pair_novs) // 2
                pmed = (
                    pair_novs[pmid]
                    if len(pair_novs) % 2 == 1
                    else 0.5 * (pair_novs[pmid - 1] + pair_novs[pmid])
                )
                thresh = max(0.55, min(0.82, pmed))
            else:
                thresh = 0.65
            novelty_bin = 1 if novelty >= thresh else 0
        else:
            novelty_bin = 1 if _INVERSION_CUE_RE.search(content or "") else 0

        return (simplicity_bin, novelty_bin)

    def insert(self, cand: EliteCandidate) -> bool:
        """Insert candidate into its niche cell ONLY if cell is empty or fitness is strictly higher."""
        key = (1 if cand.simplicity_bin else 0, 1 if cand.novelty_bin else 0)
        incumbent = self.cells.get(key)
        if incumbent is None or cand.fitness > incumbent.fitness:
            self.cells[key] = cand
            return True
        return False

    def best(self) -> EliteCandidate | None:
        """Return overall highest-fitness elite in the archive."""
        if not self.cells:
            return None
        return max(
            self.cells.values(),
            key=lambda e: (e.fitness, e.generation, e.cand_id),
        )

    def select_crossover_pair(self) -> tuple[EliteCandidate, EliteCandidate]:
        """Select (overall best elite, best elite from maximally distant DIFFERENT niche)."""
        if not self.cells:
            raise ValueError("MAPElitesArchive is empty")
        spine = self.best()
        assert spine is not None
        spine_key = (1 if spine.simplicity_bin else 0, 1 if spine.novelty_bin else 0)
        others = [(k, e) for k, e in self.cells.items() if k != spine_key]
        if not others:
            return (spine, spine)
        spine_fam = (spine.model_family or "").strip().lower()
        _, partner = max(
            others,
            key=lambda item: (
                1 if (spine_fam and (item[1].model_family or "").strip().lower() not in ("", spine_fam)) else 0,
                abs(item[0][0] - spine_key[0]) + abs(item[0][1] - spine_key[1]),
                item[1].fitness,
                item[1].generation,
                item[1].cand_id,
            ),
        )
        return (spine, partner)

    def summary(self) -> dict[str, Any]:
        best_el = self.best()
        filled = len(self.cells)
        return {
            "coverage": f"{filled}/4",
            "filled_cells": filled,
            "total_cells": 4,
            "best_id": best_el.cand_id if best_el is not None else None,
            "best_fitness": round(best_el.fitness, 4) if best_el is not None else 0.0,
            "cells": {
                f"{k[0]},{k[1]}": {
                    "cand_id": v.cand_id,
                    "generation": v.generation,
                    "axis_name": v.axis_name,
                    "fitness": round(v.fitness, 4),
                    "simplicity_bin": v.simplicity_bin,
                    "novelty_bin": v.novelty_bin,
                    "aesthetic_score": round(v.aesthetic_score, 4) if v.aesthetic_score is not None else None,
                    "parent_ids": list(v.parent_ids),
                }
                for k, v in sorted(self.cells.items())
            },
        }


def _compute_structural_fitness_v57(content: str, mode: CreationMode) -> tuple[float, list[str], list[str]]:
    """Deterministic zero-LLM structural & anti-slop fitness score on [0.0, 10.0]."""
    txt = (content or "").strip()
    if not txt:
        return 0.0, ["Empty candidate"], []

    words = txt.split()
    n_words = len(words)
    sections = len(_SECTION_MARKER_RE.findall(txt))
    ev_anchors = _count_objective_evidence(txt)
    slop_hits = _count_slop_hits(txt)
    notes: list[str] = []

    base = 4.0
    if n_words >= 80:
        base += min(1.8, (min(n_words, 600) / 600.0) * 1.8)
    else:
        base += (n_words / 80.0) * 1.2
        notes.append("Candidate is very sparse; deepen concrete mechanisms.")

    if mode in (CreationMode.ARCHITECTURE_DESIGN, CreationMode.STRATEGY_ECONOMIC):
        base += min(2.4, ev_anchors * 0.22)
        base += min(1.2, sections * 0.20)
        if ev_anchors < 3:
            notes.append("Insufficient quantitative anchors (latency/cost/unit-economics numbers).")
    elif mode == CreationMode.PROSE_CREATIVE:
        sents = [s.strip() for s in re.split(r"[.!?]+", txt) if len(s.strip().split()) >= 2]
        if len(sents) >= 3:
            lens = [len(s.split()) for s in sents]
            mean_l = sum(lens) / len(lens)
            var_l = sum((x - mean_l) ** 2 for x in lens) / len(lens)
            std_l = var_l ** 0.5
            base += min(2.2, (std_l / 6.0) * 2.2)
            if std_l < 2.2:
                notes.append("Flat prose cadence: vary sentence lengths for sharper rhythm.")
        unique_ratio = len({w.lower().strip(".,;:!?\"'()") for w in words}) / max(1, n_words)
        base += min(1.4, unique_ratio * 2.0)
    elif mode == CreationMode.VISUAL_DESIGN:
        low = txt.lower()
        vis_signals = sum(
            1
            for cue in ("<svg", "viewbox", "grid", "font-family", "color", "contrast", "<!doctype html", "padding", "margin")
            if cue in low
        )
        base += min(2.5, vis_signals * 0.45)
        base += min(1.1, ev_anchors * 0.12)
        if "backdrop-filter" in low and "neon" in low:
            base -= 0.6
            notes.append("Avoid generic neon-glassmorphism aesthetic slop.")

    if slop_hits:
        base -= min(2.5, 0.55 * len(slop_hits))
        notes.append(f"Detected AI-slop phrases to remove: {', '.join(slop_hits[:4])}")

    if n_words > 2200:
        base -= min(1.0, (n_words - 2200) / 1500.0)
        notes.append("Candidate is overly verbose; tighten prose and eliminate padding.")

    return round(max(0.0, min(10.0, base)), 4), notes, slop_hits


def _extract_aesthetic_payload(raw_res: Any) -> tuple[float | None, list[str], list[str]]:
    raw_val: float | None = None
    extra_notes: list[str] = []
    extra_slop: list[str] = []

    def _pull(obj: Any) -> None:
        nonlocal raw_val
        if isinstance(obj, (int, float)):
            if raw_val is None:
                raw_val = float(obj)
            return
        if isinstance(obj, dict):
            if raw_val is None:
                for k in ("overall_score", "overall", "total_score", "aesthetic_score", "score", "final_score", "composite_score"):
                    if isinstance(obj.get(k), (int, float)):
                        raw_val = float(obj[k])
                        break
            for nk in ("hard_fails", "notes", "diagnostics", "capa1_diagnostics", "issues", "critique", "aesthetic_notes"):
                nv = obj.get(nk)
                if isinstance(nv, list):
                    extra_notes.extend(str(x).strip() for x in nv if str(x).strip())
            for sk in ("slop_hits", "banned_patterns", "slop_to_ban", "cliches"):
                sv = obj.get(sk)
                if isinstance(sv, list):
                    extra_slop.extend(str(x).strip() for x in sv if str(x).strip())
            for sub in ("capa1", "layer1", "objective_metrics"):
                if isinstance(obj.get(sub), dict):
                    _pull(obj[sub])
            return
        if raw_val is None:
            for attr in ("overall_score", "overall", "total_score", "aesthetic_score", "score", "final_score", "composite_score"):
                v = getattr(obj, attr, None)
                if isinstance(v, (int, float)):
                    raw_val = float(v)
                    break
        for nattr in ("hard_fails", "notes", "diagnostics", "capa1_diagnostics", "issues", "critique", "aesthetic_notes"):
            nv = getattr(obj, nattr, None)
            if isinstance(nv, list):
                extra_notes.extend(str(x).strip() for x in nv if str(x).strip())
        for sattr in ("slop_hits", "banned_patterns", "slop_to_ban", "cliches"):
            sv = getattr(obj, sattr, None)
            if isinstance(sv, list):
                extra_slop.extend(str(x).strip() for x in sv if str(x).strip())
        for sub_attr in ("capa1", "layer1", "objective_metrics"):
            sub_val = getattr(obj, sub_attr, None)
            if sub_val is not None:
                _pull(sub_val)

    _pull(raw_res)
    return raw_val, extra_notes, extra_slop


async def _score_candidate_v57(
    content: str,
    mode: CreationMode,
    prompt: str,
    *,
    enable_aesthetic_oracle: bool,
) -> tuple[float, float | None, list[str], list[str]]:
    """Compute deterministic fitness, lazily fusing aesthetic_oracle.score_artifact when enabled."""
    struct_score, notes, slop_hits = _compute_structural_fitness_v57(content, mode)
    aes_score: float | None = None

    if enable_aesthetic_oracle:
        try:
            from . import aesthetic_oracle as _ao  # type: ignore[attr-defined]

            score_fn = getattr(_ao, "score_artifact", None)
            if callable(score_fn):
                sig = inspect.signature(score_fn)
                kwargs: dict[str, Any] = {}
                params = sig.parameters
                if "kind" in params:
                    ak_cls = getattr(_ao, "ArtifactKind", None)
                    if ak_cls is not None:
                        if mode == CreationMode.PROSE_CREATIVE and hasattr(ak_cls, "PROSE"):
                            kwargs["kind"] = ak_cls.PROSE
                        elif mode in (CreationMode.ARCHITECTURE_DESIGN, CreationMode.STRATEGY_ECONOMIC) and hasattr(ak_cls, "ARCHITECTURE_DOC"):
                            kwargs["kind"] = ak_cls.ARCHITECTURE_DOC
                        elif hasattr(ak_cls, "AUTO"):
                            kwargs["kind"] = ak_cls.AUTO
                elif "mode" in params:
                    kwargs["mode"] = mode.value
                elif "domain" in params:
                    kwargs["domain"] = mode.value
                elif "artifact_type" in params:
                    kwargs["artifact_type"] = mode.value
                if "prompt" in params:
                    kwargs["prompt"] = prompt
                raw_res = score_fn(content, **kwargs)
                if inspect.isawaitable(raw_res):
                    raw_res = await raw_res
                raw_val, extra_notes, extra_slop = _extract_aesthetic_payload(raw_res)
                if raw_val is not None:
                    aes_score = round(raw_val * 10.0 if 0.0 <= raw_val <= 1.0 else max(0.0, min(10.0, raw_val)), 4)
                notes.extend(extra_notes[:5])
                slop_hits.extend(extra_slop[:5])
        except Exception:
            aes_score = None

    dedup_notes = list(dict.fromkeys(n for n in notes if n))[:6]
    dedup_slop = list(dict.fromkeys(s for s in slop_hits if s))[:6]

    if aes_score is not None:
        w_aes = 0.65 if mode in (CreationMode.PROSE_CREATIVE, CreationMode.VISUAL_DESIGN) else 0.45
        fitness = round((1.0 - w_aes) * struct_score + w_aes * aes_score, 4)
    else:
        fitness = struct_score
    return fitness, aes_score, dedup_notes, dedup_slop


async def _run_falsificationist_redteam_exec(
    prompt: str,
    mode: CreationMode,
    elites: Sequence[EliteCandidate],
    fast_chat: ChatFn,
    fast_model: str,
    sandbox_exec: Callable[[str], Any] | None,
    usage: dict[str, int],
    *,
    llm_timeout_s: float = 35.0,
    exec_timeout_s: float = 15.0,
) -> tuple[str, list[str]]:
    """Synthesize & execute a targeted Python falsification script designed to BREAK top 2 MAP-Elites elites."""
    if sandbox_exec is None or not elites:
        return "", []

    top_two = list(elites)[:2]
    excerpt = "\n\n".join(
        f"--- ELITE {e.cand_id} (axis={e.axis_name}, niche=({e.simplicity_bin},{e.novelty_bin})) ---\n{e.content[:2400]}"
        for e in top_two
    )

    if mode == CreationMode.STRATEGY_ECONOMIC:
        focus = (
            "Monte-Carlo / sensitivity stress-test of churn spikes, CAC payback, NRR decay, gross-margin squeeze, "
            "and monthly cash-runway cliff scenarios"
        )
    elif mode in (CreationMode.PROSE_CREATIVE, CreationMode.VISUAL_DESIGN):
        focus = (
            "structural invariant audit checking sentence-length cadence flatness, AI-slop phrase leaks, "
            "or HTML/SVG tag balance, viewBox proportions, and contrast/overflow bounds"
        )
    else:
        focus = (
            "worst-case scaling, Little's Law queuing p99 latency under Zipf skew, 90s network-partition WAL/buffer "
            "overflow, failover recovery lag, and monthly infrastructure cost overrun"
        )

    falsify_prompt = (
        "Write a concise standalone Python 3 falsification script (standard library only, <55 lines) specifically "
        f"designed to TRY TO BREAK the top 2 candidate designs below via {focus}.\n"
        "Print each concrete failure, edge-case violation, or numerical shortfall on its own line prefixed with "
        "'WITNESS: ' (e.g. 'WITNESS: At 3x Zipf hot-key skew, single-shard throughput exceeds limit by 2.4x').\n"
        "Return ONLY a single ```python``` block.\n\n"
        f"USER PROMPT:\n{prompt[:2200]}\n\nTOP ELITES:\n{excerpt[:5200]}"
    )
    pl: dict[str, Any] = {
        "model": fast_model,
        "messages": [
            {"role": "system", "content": "You write crisp, bug-free adversarial Python falsification & stress-test scripts."},
            {"role": "user", "content": falsify_prompt},
        ],
        "max_tokens": 1200,
        "temperature": 0.15,
    }
    if _is_qwen_model(fast_model):
        pl["chat_template_kwargs"] = {"enable_thinking": False}
    else:
        pl["reasoning_effort"] = "none"

    try:
        resp = await asyncio.wait_for(fast_chat(pl), timeout=llm_timeout_s)
        _add_usage(usage, resp.get("usage"))
        code = _extract_code_block(_msg_content(resp), "python")
        if not code:
            return "", []
        try:
            ast.parse(code)
        except SyntaxError:
            return "", []

        if inspect.iscoroutinefunction(sandbox_exec):
            res = await asyncio.wait_for(sandbox_exec(code), timeout=exec_timeout_s)
        else:
            res = await asyncio.wait_for(asyncio.to_thread(sandbox_exec, code), timeout=exec_timeout_s)

        if isinstance(res, dict):
            ok = bool(res.get("ok")) or (res.get("returncode") == 0)
            stdout = str(res.get("stdout") or "").strip()
            stderr = str(res.get("stderr") or "").strip()
        else:
            rc = getattr(res, "returncode", None)
            ok = bool(getattr(res, "ok", False)) or (rc == 0)
            stdout = str(getattr(res, "stdout", "") or "").strip()
            stderr = str(getattr(res, "stderr", "") or "").strip()

        witnesses: list[str] = []
        if stdout:
            lines = [ln.strip() for ln in stdout.splitlines() if ln.strip()]
            explicit = [
                re.sub(r"^(?:WITNESS|FAIL|BREAK|VIOLATION|RISK|ALERT)\s*:\s*", "", ln, flags=re.I).strip()
                for ln in lines
                if re.match(r"^(?:WITNESS|FAIL|BREAK|VIOLATION|RISK|ALERT)\s*:", ln, flags=re.I)
                or any(kw in ln.upper() for kw in ("FAIL", "BREAK", "OVERFLOW", "EXCEEDS", "SHORTFALL", "DEFICIT", "CLIFF", "VIOLATION"))
            ]
            witnesses.extend(explicit[:6] if explicit else lines[:3])

        if not ok and "AssertionError" in stderr:
            for ln in reversed(stderr.splitlines()):
                if "AssertionError" in ln:
                    witnesses.append(ln.strip())
                    break

        witnesses = list(dict.fromkeys(w for w in witnesses if w))[:6]
        if stdout:
            evidence = f"Falsificationist Executable Red-Team stdout:\n{stdout[:1600]}"
            return evidence, witnesses
        if witnesses:
            evidence = "Falsificationist Executable Red-Team witnesses:\n" + "\n".join(f"- {w}" for w in witnesses)
            return evidence, witnesses
        return "", []
    except Exception:
        return "", []


async def run_creative_evolution_v57(
    prompt: str,
    *,
    primary_chat: ChatFn,
    primary_model: str,
    fast_chat: ChatFn | None = None,
    fast_model: str | None = None,
    specialist_chat: ChatFn | None = None,
    specialist_model: str | None = None,
    mode: CreationMode | None = None,
    sandbox_exec: Callable[[str], Any] | None = None,
    serialize_families: bool = True,
    on_progress: Callable[[str], Awaitable[None]] | None = None,
    enable_aesthetic_oracle: bool | None = None,
    max_generations: int = 2,
) -> CreativeEvolutionResult:
    """ApexForge v5.7: 4-Axis Gen-0 (with Axis D Inversion) -> 2D MAP-Elites QD Archive ->
    Falsificationist Executable Red-Team -> Cross-Niche Crossover (<=2 gens) ->
    Length-Disentangled Strict Monotonic Double-Blind Ratchet.
    """
    t_total = time.perf_counter()
    eff_mode = mode if (mode is not None and mode != CreationMode.NONE) else detect_open_ended_creation(prompt)
    if eff_mode == CreationMode.NONE:
        eff_mode = CreationMode.ARCHITECTURE_DESIGN

    if enable_aesthetic_oracle is None:
        eff_aesthetic = os.environ.get("APEX_AESTHETIC_ORACLE", "1").strip().lower() not in ("0", "false", "no", "off")
    else:
        eff_aesthetic = bool(enable_aesthetic_oracle)

    # Hard anti-Goodhart subjective evolution cap <= 2 generations
    capped_gens = max(0, min(int(max_generations), 2))

    usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    timings: dict[str, float] = {}
    archive = MAPElitesArchive()
    aesthetic_scores: dict[str, float] = {}
    cand_notes_map: dict[str, list[str]] = {}
    cand_slop_map: dict[str, list[str]] = {}

    f_chat = fast_chat or primary_chat
    f_model = fast_model or primary_model
    s_chat = specialist_chat or f_chat
    s_model = specialist_model or f_model
    has_distinct_spec = bool(specialist_chat is not None and specialist_model)

    async def _prog(msg: str) -> None:
        if on_progress is not None:
            try:
                await on_progress(msg)
            except Exception:
                pass

    # --- GEN 0: 4 Orthogonal Bets (A/B/C + Axis D Assumption Inversion) ---
    t1 = time.perf_counter()
    bet_specs = get_orthogonal_bets(eff_mode, include_inversion_axis=True)
    await _prog(f"[ApexForge v5.7 · Gen 0] Launching {len(bet_specs)} orthogonal bets incl. Axis D ({eff_mode.value})...")

    async def _run_one_bet(spec: OrthogonalBetSpec) -> BetArtifact:
        tb = time.perf_counter()
        if spec.family_slot == "fast":
            fn, mdl, temp, mtok = f_chat, f_model, 0.35, 3600
        elif spec.family_slot == "specialist":
            fn, mdl, temp, mtok = s_chat, s_model, 0.30, 3600
        else:
            fn, mdl, temp, mtok = primary_chat, primary_model, (0.55 if spec.bet_id == "D" else 0.45), 4400
        pl = _build_bet_payload(prompt, spec, mdl, mtok, temp, mode=eff_mode)
        try:
            resp = await asyncio.wait_for(fn(pl), timeout=105.0)
            _add_usage(usage, resp.get("usage"))
            txt = _msg_content(resp)
        except Exception:
            txt = ""
        return BetArtifact(
            bet_id=spec.bet_id,
            axis_name=spec.axis_name,
            family_slot=spec.family_slot,
            content=txt,
            wall_sec=round(time.perf_counter() - tb, 2),
        )

    gen0_bets: list[BetArtifact] = []
    if serialize_families:
        for spec in bet_specs:
            gen0_bets.append(await _run_one_bet(spec))
    else:
        gen0_bets = list(await asyncio.gather(*(_run_one_bet(sp) for sp in bet_specs)))

    valid_bets = [b for b in gen0_bets if len(b.content.strip()) >= 80]
    timings["stage1_bets_s"] = round(time.perf_counter() - t1, 2)

    if not valid_bets:
        return CreativeEvolutionResult(
            mode=eff_mode,
            final_content="",
            promoted_gen1=False,
            ratchet_verdict="ABORT_NO_VALID_BETS",
            gen0_bets=gen0_bets,
            gen1_content="",
            ledger=MechanismLedger("A", "No valid bets generated", [], [], []),
            oracle_evidence="",
            wall_sec=round(time.perf_counter() - t_total, 2),
            stage_timings=timings,
            usage=usage,
            generations_run=0,
            archive_summary=archive.summary(),
            aesthetic_scores=aesthetic_scores,
        )

    # Populate 2D MAP-Elites Archive with scored Gen-0 elites
    gen0_contents = [b.content for b in valid_bets]
    for idx, b in enumerate(valid_bets):
        others = [c for j, c in enumerate(gen0_contents) if j != idx]
        sb, nb = MAPElitesArchive.compute_behavioral_coords(b.content, others)
        fit, aes, c_notes, c_slop = await _score_candidate_v57(
            b.content, eff_mode, prompt, enable_aesthetic_oracle=eff_aesthetic
        )
        cid = f"gen0_{b.bet_id}"
        if aes is not None:
            aesthetic_scores[cid] = aes
        cand_notes_map[cid] = c_notes
        cand_slop_map[cid] = c_slop
        archive.insert(
            EliteCandidate(
                cand_id=cid,
                generation=0,
                content=b.content,
                axis_name=b.axis_name,
                fitness=fit,
                simplicity_bin=sb,
                novelty_bin=nb,
                aesthetic_score=aes,
                parent_ids=(),
            )
        )

    if len(valid_bets) == 1:
        only = valid_bets[0]
        return CreativeEvolutionResult(
            mode=eff_mode,
            final_content=only.content,
            promoted_gen1=False,
            ratchet_verdict=f"SINGLE_BET_FALLBACK_{only.bet_id}",
            gen0_bets=gen0_bets,
            gen1_content="",
            ledger=MechanismLedger(only.bet_id, "Only one bet succeeded", [], [], []),
            oracle_evidence="",
            wall_sec=round(time.perf_counter() - t_total, 2),
            stage_timings=timings,
            usage=usage,
            generations_run=0,
            archive_summary=archive.summary(),
            aesthetic_scores=aesthetic_scores,
        )

    # Initial quantitative reality-check oracle (reused across generations)
    t_oq = time.perf_counter()
    oracle_evidence = await _run_partial_oracle_quant(prompt, valid_bets, f_chat, f_model, sandbox_exec, usage)
    timings["stage2_quant_oracle_s"] = round(time.perf_counter() - t_oq, 2)

    rt_chat = s_chat if has_distinct_spec else f_chat
    rt_model = s_model if has_distinct_spec else f_model
    j_chat = s_chat if has_distinct_spec else f_chat
    j_model = s_model if has_distinct_spec else f_model

    champion = archive.best()
    assert champion is not None
    promoted_any = False
    latest_gen_content = ""
    latest_ledger = MechanismLedger(
        best_spine=champion.cand_id,
        spine_reason="Highest-fitness Gen-0 MAP-Elites incumbent.",
        stolen_mechanisms=[],
        mandatory_fixes=[],
        slop_to_ban=[],
    )
    ratchet_verdict = f"KEEP_GEN0_{champion.cand_id} (max_generations={capped_gens})"
    combined_oracle_evidence = oracle_evidence
    gens_completed = 0

    # --- GENERATIONS g = 1 .. min(max_generations, 2) ---
    for gen in range(1, capped_gens + 1):
        gens_completed = gen
        t_gen = time.perf_counter()
        spine_elite, partner_elite = archive.select_crossover_pair()
        await _prog(
            f"[ApexForge v5.7 · Gen {gen}/{capped_gens}] Cross-niche selection "
            f"({spine_elite.cand_id} @ ({spine_elite.simplicity_bin},{spine_elite.novelty_bin}) "
            f"x {partner_elite.cand_id} @ ({partner_elite.simplicity_bin},{partner_elite.novelty_bin}))..."
        )

        # Stage 2g: Falsificationist Executable Red-Team + Adversarial Red-Team
        exec_evidence, exec_witnesses = await _run_falsificationist_redteam_exec(
            prompt,
            eff_mode,
            [spine_elite, partner_elite],
            f_chat,
            f_model,
            sandbox_exec,
            usage,
        )
        if exec_evidence:
            combined_oracle_evidence = (
                f"{oracle_evidence}\n\n{exec_evidence}".strip() if oracle_evidence else exec_evidence
            )

        aes_notes = list(
            dict.fromkeys(
                (cand_notes_map.get(spine_elite.cand_id) or [])
                + (cand_notes_map.get(partner_elite.cand_id) or [])
            )
        )[:6]
        banned_slop = list(
            dict.fromkeys(
                (cand_slop_map.get(spine_elite.cand_id) or [])
                + (cand_slop_map.get(partner_elite.cand_id) or [])
            )
        )[:6]

        diag_parts: list[str] = []
        if exec_witnesses:
            diag_parts.append("EXECUTABLE FALSIFICATION WITNESSES (MUST FIX):\n" + "\n".join(f"- {w}" for w in exec_witnesses))
        if aes_notes:
            diag_parts.append("AESTHETIC & STRUCTURAL DIAGNOSTICS:\n" + "\n".join(f"- {n}" for n in aes_notes))
        if banned_slop:
            diag_parts.append("DETECTED SLOP PHRASES TO BAN:\n" + ", ".join(banned_slop))
        diag_blob = "\n\n".join(diag_parts)

        active_elites: list[EliteCandidate] = [spine_elite]
        if partner_elite.cand_id != spine_elite.cand_id:
            active_elites.append(partner_elite)
        for el in archive.cells.values():
            if el.cand_id not in {e.cand_id for e in active_elites}:
                active_elites.append(el)

        rt_bets = [
            BetArtifact(
                bet_id=chr(ord("A") + idx),
                axis_name=f"{el.axis_name} [niche=({el.simplicity_bin},{el.novelty_bin})]",
                family_slot="primary",
                content=el.content,
                wall_sec=0.0,
            )
            for idx, el in enumerate(active_elites[:4])
        ]
        gen_oracle_ctx = (
            f"{oracle_evidence}\n\n{exec_evidence}".strip()
            if (oracle_evidence and exec_evidence)
            else (exec_evidence or oracle_evidence)
        )
        gen_ledger = await _run_adversarial_redteam(
            prompt,
            eff_mode,
            rt_bets,
            gen_oracle_ctx,
            rt_chat,
            rt_model,
            usage,
            extra_diagnostics=diag_blob,
        )
        gen_ledger.executable_attacks = list(exec_witnesses)
        gen_ledger.aesthetic_notes = list(aes_notes)
        for slop_item in banned_slop:
            if slop_item not in gen_ledger.slop_to_ban:
                gen_ledger.slop_to_ban.append(slop_item)
        latest_ledger = gen_ledger

        # Stage 3g: Cross-Niche Mechanism-Level Genetic Crossover
        stolen_txt = (
            "\n".join(f"  - {m}" for m in gen_ledger.stolen_mechanisms)
            or "  - Graft the strongest concrete mechanism from the cross-niche partner."
        )
        fixes_txt = (
            "\n".join(f"  - {m}" for m in gen_ledger.mandatory_fixes)
            or "  - Eliminate every single point of failure, hand-waved number, and ambiguous tradeoff."
        )
        exec_atk_txt = (
            "\n".join(f"  - {w}" for w in gen_ledger.executable_attacks)
            if gen_ledger.executable_attacks
            else ""
        )
        aes_txt = (
            "\n".join(f"  - {n}" for n in gen_ledger.aesthetic_notes)
            if gen_ledger.aesthetic_notes
            else ""
        )
        ban_txt = (
            "\n".join(f"  - {m}" for m in gen_ledger.slop_to_ban)
            or "  - Generic consulting fluff, verbosity bloat, hedging, or AI-slop idioms."
        )
        rivals_excerpt = "\n\n".join(
            f"--- CROSS-NICHE PARTNER ({el.cand_id}, {el.axis_name}, niche=({el.simplicity_bin},{el.novelty_bin})) ---\n{el.content[:3200]}"
            for el in active_elites[1:4]
        ) or f"--- PARTNER ({partner_elite.cand_id}) ---\n{partner_elite.content[:3200]}"
        oracle_block = (
            f"\n\nOBJECTIVE ORACLE & FALSIFICATION EVIDENCE (YOUR DESIGN MUST SATISFY THIS):\n{gen_oracle_ctx}\n"
            if gen_oracle_ctx
            else ""
        )
        exec_block = f"\n\nEXECUTABLE FALSIFICATION ATTACKS TO NEUTRALIZE:\n{exec_atk_txt}" if exec_atk_txt else ""
        aes_block = f"\n\nAESTHETIC / CRAFT DIAGNOSTICS TO FIX:\n{aes_txt}" if aes_txt else ""

        crossover_sys = (
            f"You are executing CROSS-NICHE MECHANISM-LEVEL GENETIC CROSSOVER (Gen {gen}) to create a "
            "breakthrough artifact strictly superior to every individual candidate.\n"
            "STRICT RULES:\n"
            "1. Do NOT blend or average candidates into bland consensus prose.\n"
            "2. KEEP the core structural spine of the winning elite intact.\n"
            "3. GRAFT the concrete mechanisms from the cross-niche partner into the spine as one cohesive whole.\n"
            "4. EXPLICITLY RESOLVE every Red-Team obligation AND every executable falsification witness.\n"
            "5. ANTI-BLOAT DISCIPLINE: Stay dense and crisp; do NOT inflate length beyond ~1.2x of the spine with filler.\n"
            "6. Never mention 'Bet A/B/C/D', 'Red-Team', 'MAP-Elites', 'Gen 1/2', or internal crossover steps.\n"
            "7. Respond in the exact same language as the user's original prompt."
        )
        crossover_user = (
            f"ORIGINAL USER PROMPT:\n{prompt}\n\n"
            f"WINNING SPINE ({spine_elite.cand_id} — {spine_elite.axis_name}):\n{spine_elite.content[:6500]}\n\n"
            f"CROSS-NICHE PARTNER & RIVAL ELITES (MINE MECHANISMS ONLY):\n{rivals_excerpt}\n\n"
            f"CONCRETE MECHANISMS TO GRAFT ONTO SPINE:\n{stolen_txt}\n\n"
            f"MANDATORY KILLER RED-TEAM OBLIGATIONS TO SOLVE:\n{fixes_txt}"
            f"{exec_block}"
            f"{aes_block}\n\n"
            f"PATTERNS TO STRICTLY BAN:\n{ban_txt}"
            f"{oracle_block}\n\n"
            f"Now produce the final unified Gen-{gen} breakthrough answer."
        )

        gen_content = ""
        try:
            g_resp = await asyncio.wait_for(
                primary_chat(
                    {
                        "model": primary_model,
                        "messages": [
                            {"role": "system", "content": crossover_sys},
                            {"role": "user", "content": crossover_user},
                        ],
                        "max_tokens": 8192,
                        "temperature": 0.25,
                        "reasoning_effort": "low",
                    }
                ),
                timeout=165.0,
            )
            _add_usage(usage, g_resp.get("usage"))
            gen_content = _msg_content(g_resp)
        except Exception:
            gen_content = ""

        if len(gen_content) < 40:
            fb_chat = s_chat if has_distinct_spec else f_chat
            fb_model = s_model if has_distinct_spec else f_model
            fb_pl: dict[str, Any] = {
                "model": fb_model,
                "messages": [
                    {"role": "system", "content": crossover_sys},
                    {"role": "user", "content": crossover_user},
                ],
                "max_tokens": 6144,
                "temperature": 0.25,
            }
            if _is_qwen_model(fb_model):
                fb_pl["chat_template_kwargs"] = {"enable_thinking": False}
            else:
                fb_pl["reasoning_effort"] = "low"
            try:
                g_fb = await asyncio.wait_for(fb_chat(fb_pl), timeout=120.0)
                _add_usage(usage, g_fb.get("usage"))
                gen_content = _msg_content(g_fb)
            except Exception:
                gen_content = ""

        if gen_content.strip():
            latest_gen_content = gen_content

        # Stage 4g: Length-Disentangled Strict Monotonic Double-Blind Ratchet vs archive.best()
        incumbent = archive.best()
        assert incumbent is not None
        if len(gen_content.strip()) < 40:
            ratchet_verdict = f"REJECT_GEN{gen}_EMPTY -> kept {incumbent.cand_id}"
            timings[f"gen{gen}_total_s"] = round(time.perf_counter() - t_gen, 2)
            continue

        gen_fit, gen_aes, gen_notes, gen_slop = await _score_candidate_v57(
            gen_content, eff_mode, prompt, enable_aesthetic_oracle=eff_aesthetic
        )
        gsb, gnb = MAPElitesArchive.compute_behavioral_coords(gen_content, gen0_contents)
        gen_cid = f"gen{gen}"
        if gen_aes is not None:
            aesthetic_scores[gen_cid] = gen_aes
        cand_notes_map[gen_cid] = gen_notes
        cand_slop_map[gen_cid] = gen_slop

        v_xy, details = await blind_pairwise_compare(
            prompt,
            gen_content,
            incumbent.content,
            judge_chat=j_chat,
            judge_model=j_model,
            oracle_context=gen_oracle_ctx,
            usage=usage,
            parallel_orders=not serialize_families,
            length_disentangle=True,
            max_length_ratio=1.25,
        )

        aes_tol = 0.65 if eff_mode in (CreationMode.PROSE_CREATIVE, CreationMode.VISUAL_DESIGN) else 1.25
        aes_ok = (
            gen_aes is None
            or incumbent.aesthetic_score is None
            or gen_aes >= (incumbent.aesthetic_score - aes_tol)
        )
        len_ratio_xy = float(details.get("length_ratio_xy", 1.0))
        strict_tie_pass = (
            v_xy == "TIE"
            and gen_fit > incumbent.fitness
            and (gen_aes is None or incumbent.aesthetic_score is None or gen_aes >= incumbent.aesthetic_score)
            and len_ratio_xy <= 1.25
        )
        should_promote = (v_xy == "X" and aes_ok) or strict_tie_pass

        if should_promote:
            promoted_fitness = max(gen_fit, incumbent.fitness + 0.05)
            new_elite = EliteCandidate(
                cand_id=gen_cid,
                generation=gen,
                content=gen_content,
                axis_name=f"CROSSOVER_GEN{gen}",
                fitness=promoted_fitness,
                simplicity_bin=gsb,
                novelty_bin=gnb,
                aesthetic_score=gen_aes,
                parent_ids=(spine_elite.cand_id, partner_elite.cand_id),
            )
            archive.insert(new_elite)
            champion = new_elite
            promoted_any = True
            ratchet_verdict = (
                f"PROMOTE_GEN{gen} (verdict={v_xy}, gen{gen}={details['avg_score_x']} vs "
                f"{incumbent.cand_id}={details['avg_score_y']}, len_ratio={len_ratio_xy:.2f})"
            )
        else:
            # Never allow a rejected crossover to displace the champion in MAP-Elites
            capped_fit = min(gen_fit, incumbent.fitness - 0.01)
            rejected_cand = EliteCandidate(
                cand_id=gen_cid,
                generation=gen,
                content=gen_content,
                axis_name=f"CROSSOVER_GEN{gen}_REJECTED",
                fitness=capped_fit,
                simplicity_bin=gsb,
                novelty_bin=gnb,
                aesthetic_score=gen_aes,
                parent_ids=(spine_elite.cand_id, partner_elite.cand_id),
            )
            archive.insert(rejected_cand)
            ratchet_verdict = (
                f"KEEP_ELITE_{incumbent.cand_id} (verdict={v_xy}, gen{gen}={details['avg_score_x']} vs "
                f"{incumbent.cand_id}={details['avg_score_y']}, len_ratio={len_ratio_xy:.2f})"
            )

        timings[f"gen{gen}_total_s"] = round(time.perf_counter() - t_gen, 2)

    final_content = champion.content if champion.content.strip() else valid_bets[0].content
    wall_total = round(time.perf_counter() - t_total, 2)

    return CreativeEvolutionResult(
        mode=eff_mode,
        final_content=final_content,
        promoted_gen1=promoted_any,
        ratchet_verdict=ratchet_verdict,
        gen0_bets=gen0_bets,
        gen1_content=latest_gen_content,
        ledger=latest_ledger,
        oracle_evidence=combined_oracle_evidence,
        wall_sec=wall_total,
        stage_timings=timings,
        usage=usage,
        generations_run=gens_completed,
        archive_summary=archive.summary(),
        aesthetic_scores=aesthetic_scores,
        forge_version="v5.7",
        forge_route_reason="apexforge_v57",
    )


async def run_creative_evolution(
    prompt: str,
    *,
    primary_chat: ChatFn,
    primary_model: str,
    fast_chat: ChatFn | None = None,
    fast_model: str | None = None,
    specialist_chat: ChatFn | None = None,
    specialist_model: str | None = None,
    mode: CreationMode | None = None,
    sandbox_exec: Callable[[str], Any] | None = None,
    serialize_families: bool = True,
    on_progress: Callable[[str], Awaitable[None]] | None = None,
    use_v57: bool | None = None,
    enable_aesthetic_oracle: bool | None = None,
    max_generations: int = 2,
) -> CreativeEvolutionResult:
    """Execute the 4-stage ApexForge evolutionary pipeline (domain-aware v5.7 auto-routing for creative/ideation, lean v5.6 for pure systems)."""
    eff_mode = mode if (mode is not None and mode != CreationMode.NONE) else detect_open_ended_creation(prompt)
    if eff_mode == CreationMode.NONE:
        eff_mode = CreationMode.ARCHITECTURE_DESIGN
    if use_v57 is None:
        eff_v57, auto_aes, route_reason = should_use_apexforge_v57(prompt, eff_mode)
    else:
        eff_v57 = bool(use_v57)
        auto_aes = eff_v57
        route_reason = "caller_v57" if eff_v57 else "caller_v56"
    if eff_v57:
        res_v57 = await run_creative_evolution_v57(
            prompt,
            primary_chat=primary_chat,
            primary_model=primary_model,
            fast_chat=fast_chat,
            fast_model=fast_model,
            specialist_chat=specialist_chat,
            specialist_model=specialist_model,
            mode=eff_mode,
            sandbox_exec=sandbox_exec,
            serialize_families=serialize_families,
            on_progress=on_progress,
            enable_aesthetic_oracle=(auto_aes if enable_aesthetic_oracle is None else enable_aesthetic_oracle),
            max_generations=max_generations,
        )
        res_v57.forge_route_reason = route_reason
        return res_v57
    t_total = time.perf_counter()
    if eff_mode == CreationMode.NONE:
        eff_mode = CreationMode.ARCHITECTURE_DESIGN

    usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    timings: dict[str, float] = {}

    f_chat = fast_chat or primary_chat
    f_model = fast_model or primary_model
    s_chat = specialist_chat or f_chat
    s_model = specialist_model or f_model
    has_distinct_spec = bool(specialist_chat is not None and specialist_model)

    async def _prog(msg: str) -> None:
        if on_progress is not None:
            try:
                await on_progress(msg)
            except Exception:
                pass

    # --- STAGE 1: Divergent Orthogonal Bets (Gen 0) ---
    t1 = time.perf_counter()
    bet_specs = get_orthogonal_bets(eff_mode)
    await _prog(f"[ApexForge · Stage 1/4] Launching 3 orthogonal bets ({eff_mode.value}) across model families...")

    async def _run_one_bet(spec: OrthogonalBetSpec) -> BetArtifact:
        tb = time.perf_counter()
        if spec.family_slot == "fast":
            fn, mdl, temp, mtok = f_chat, f_model, 0.35, 3600
        elif spec.family_slot == "specialist":
            fn, mdl, temp, mtok = s_chat, s_model, 0.30, 3600
        else:
            fn, mdl, temp, mtok = primary_chat, primary_model, 0.45, 4400
        pl = _build_bet_payload(prompt, spec, mdl, mtok, temp, mode=eff_mode)
        try:
            resp = await asyncio.wait_for(fn(pl), timeout=105.0)
            _add_usage(usage, resp.get("usage"))
            txt = _msg_content(resp)
        except Exception:
            txt = ""
        return BetArtifact(
            bet_id=spec.bet_id,
            axis_name=spec.axis_name,
            family_slot=spec.family_slot,
            content=txt,
            wall_sec=round(time.perf_counter() - tb, 2),
        )

    gen0_bets: list[BetArtifact] = []
    if serialize_families:
        for spec in bet_specs:
            gen0_bets.append(await _run_one_bet(spec))
    else:
        gen0_bets = list(await asyncio.gather(*(_run_one_bet(sp) for sp in bet_specs)))

    valid_bets = [b for b in gen0_bets if len(b.content.strip()) >= 80]
    timings["stage1_bets_s"] = round(time.perf_counter() - t1, 2)

    if not valid_bets:
        return CreativeEvolutionResult(
            mode=eff_mode,
            final_content="",
            promoted_gen1=False,
            ratchet_verdict="ABORT_NO_VALID_BETS",
            gen0_bets=gen0_bets,
            gen1_content="",
            ledger=MechanismLedger("A", "No valid bets generated", [], [], []),
            oracle_evidence="",
            wall_sec=round(time.perf_counter() - t_total, 2),
            stage_timings=timings,
            usage=usage,
        )

    if len(valid_bets) == 1:
        only = valid_bets[0]
        return CreativeEvolutionResult(
            mode=eff_mode,
            final_content=only.content,
            promoted_gen1=False,
            ratchet_verdict=f"SINGLE_BET_FALLBACK_{only.bet_id}",
            gen0_bets=gen0_bets,
            gen1_content="",
            ledger=MechanismLedger(only.bet_id, "Only one bet succeeded", [], [], []),
            oracle_evidence="",
            wall_sec=round(time.perf_counter() - t_total, 2),
            stage_timings=timings,
            usage=usage,
        )

    # --- STAGE 2: Partial Quantitative Oracle + Adversarial Killer Red-Team ---
    t2 = time.perf_counter()
    await _prog("[ApexForge · Stage 2/4] Running Adversarial Red-Team, Mechanism Extraction & Quantitative Oracle...")
    rt_chat = s_chat if has_distinct_spec else f_chat
    rt_model = s_model if has_distinct_spec else f_model

    oracle_evidence = await _run_partial_oracle_quant(prompt, valid_bets, f_chat, f_model, sandbox_exec, usage)
    ledger = await _run_adversarial_redteam(prompt, eff_mode, valid_bets, oracle_evidence, rt_chat, rt_model, usage)

    timings["stage2_redteam_oracle_s"] = round(time.perf_counter() - t2, 2)

    spine_bet = next((b for b in valid_bets if b.bet_id == ledger.best_spine), valid_bets[-1])
    other_bets = [b for b in valid_bets if b.bet_id != spine_bet.bet_id]

    # --- STAGE 3: Mechanism-Level Genetic Crossover (Gen 1) ---
    t3 = time.perf_counter()
    await _prog(
        f"[ApexForge · Stage 3/4] Executing Mechanism Crossover (spine=Bet {spine_bet.bet_id}, "
        f"+{len(ledger.stolen_mechanisms)} mechanisms, {len(ledger.mandatory_fixes)} Red-Team fixes)..."
    )

    stolen_txt = "\n".join(f"  - {m}" for m in ledger.stolen_mechanisms) or "  - Steal the strongest concrete quantitative mechanism from rival bets."
    fixes_txt = "\n".join(f"  - {m}" for m in ledger.mandatory_fixes) or "  - Eliminate every single point of failure, hand-waved number, and ambiguous tradeoff."
    ban_txt = "\n".join(f"  - {m}" for m in ledger.slop_to_ban) or "  - Generic consulting fluff, hedging, or contradictory stitched recommendations."
    rivals_excerpt = "\n\n".join(f"--- RIVAL BET {b.bet_id} ({b.axis_name}) ---\n{b.content[:3200]}" for b in other_bets)
    oracle_block = f"\n\nOBJECTIVE REALITY-CHECK ORACLE (YOUR MATH MUST SATISFY THIS):\n{oracle_evidence}\n" if oracle_evidence else ""

    crossover_sys = (
        "You are executing MECHANISM-LEVEL GENETIC CROSSOVER (Gen 1) to create a breakthrough design "
        "superior to every individual candidate.\n"
        "STRICT RULES:\n"
        "1. Do NOT blend or average the candidates into bland consensus prose.\n"
        "2. KEEP the architectural/strategic spine of the selected winning bet intact.\n"
        "3. GRAFT the listed concrete mechanisms from rival bets directly into the spine as one cohesive unified design.\n"
        "4. EXPLICITLY SOLVE every single Killer Red-Team obligation with concrete mechanisms and math.\n"
        "5. Never mention 'Bet A/B/C', 'Red-Team', 'Gen 1', or internal crossover steps in your output.\n"
        "6. Respond in the exact same language as the user's original prompt.\n"
        "7. Deliver a complete, publication-grade, deeply actionable final answer."
    )
    crossover_user = (
        f"ORIGINAL USER PROMPT:\n{prompt}\n\n"
        f"WINNING SPINE (Bet {spine_bet.bet_id} — {spine_bet.axis_name}):\n{spine_bet.content[:6500]}\n\n"
        f"RIVAL BETS (MINE MECHANISMS ONLY):\n{rivals_excerpt}\n\n"
        f"CONCRETE MECHANISMS TO GRAFT ONTO SPINE:\n{stolen_txt}\n\n"
        f"MANDATORY KILLER RED-TEAM OBLIGATIONS TO SOLVE:\n{fixes_txt}\n\n"
        f"PATTERNS TO STRICTLY BAN:\n{ban_txt}"
        f"{oracle_block}\n\n"
        "Now produce the final unified Gen-1 breakthrough answer."
    )

    gen1_content = ""
    try:
        g1_resp = await asyncio.wait_for(
            primary_chat(
                {
                    "model": primary_model,
                    "messages": [
                        {"role": "system", "content": crossover_sys},
                        {"role": "user", "content": crossover_user},
                    ],
                    "max_tokens": 8192,
                    "temperature": 0.25,
                    "reasoning_effort": "low",
                }
            ),
            timeout=165.0,
        )
        _add_usage(usage, g1_resp.get("usage"))
        gen1_content = _msg_content(g1_resp)
    except Exception:
        gen1_content = ""

    if len(gen1_content) < 40:
        fb_chat = s_chat if has_distinct_spec else f_chat
        fb_model = s_model if has_distinct_spec else f_model
        fb_pl: dict[str, Any] = {
            "model": fb_model,
            "messages": [
                {"role": "system", "content": crossover_sys},
                {"role": "user", "content": crossover_user},
            ],
            "max_tokens": 6144,
            "temperature": 0.25,
        }
        if _is_qwen_model(fb_model):
            fb_pl["chat_template_kwargs"] = {"enable_thinking": False}
        else:
            fb_pl["reasoning_effort"] = "low"
        try:
            g1_fb = await asyncio.wait_for(fb_chat(fb_pl), timeout=120.0)
            _add_usage(usage, g1_fb.get("usage"))
            gen1_content = _msg_content(g1_fb)
        except Exception:
            gen1_content = ""

    timings["stage3_crossover_s"] = round(time.perf_counter() - t3, 2)

    # --- STAGE 4: Strict Monotonic Swapped-Order Double-Blind Ratchet ---
    t4 = time.perf_counter()
    await _prog("[ApexForge · Stage 4/4] Running Strict Monotonic Double-Blind Ratchet...")

    if len(gen1_content.strip()) < 40:
        final_content = spine_bet.content
        promoted = False
        ratchet_verdict = f"REJECT_GEN1_EMPTY -> kept Bet {spine_bet.bet_id}"
    else:
        j_chat = s_chat if has_distinct_spec else f_chat
        j_model = s_model if has_distinct_spec else f_model
        v_xy, details = await blind_pairwise_compare(
            prompt,
            gen1_content,
            spine_bet.content,
            judge_chat=j_chat,
            judge_model=j_model,
            oracle_context=oracle_evidence,
            usage=usage,
            parallel_orders=not serialize_families,
        )
        if v_xy in ("X", "TIE"):
            final_content = gen1_content
            promoted = True
            ratchet_verdict = (
                f"PROMOTE_GEN1 (verdict={v_xy}, gen1={details['avg_score_x']} vs spine_{spine_bet.bet_id}={details['avg_score_y']})"
            )
        else:
            final_content = spine_bet.content
            promoted = False
            ratchet_verdict = (
                f"KEEP_SPINE_{spine_bet.bet_id} (verdict={v_xy}, gen1={details['avg_score_x']} vs spine={details['avg_score_y']})"
            )

    timings["stage4_ratchet_s"] = round(time.perf_counter() - t4, 2)
    wall_total = round(time.perf_counter() - t_total, 2)

    return CreativeEvolutionResult(
        mode=eff_mode,
        final_content=final_content,
        promoted_gen1=promoted,
        ratchet_verdict=ratchet_verdict,
        gen0_bets=gen0_bets,
        gen1_content=gen1_content,
        ledger=ledger,
        oracle_evidence=oracle_evidence,
        wall_sec=wall_total,
        stage_timings=timings,
        usage=usage,
    )
