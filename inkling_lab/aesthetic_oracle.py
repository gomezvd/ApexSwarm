"""4-Layer Artistic Taste Oracle for ApexSwarm.

Provides fast, deterministic, zero-GPU perceptual/aesthetic evaluation across
prose, technical architecture, HTML/CSS UI, and SVG artifacts, paired with:
  - Layer 1: Deterministic Perceptual & Physical Oracles (<20 ms CPU):
      * Exact sRGB -> linear RGB -> Oklab -> OKLCH color science
      * WCAG 2.1 contrast ratio & APCA-W3 perceptual lightness contrast (Lc)
      * Bilingual (EN + ES) AI-slop phrase & template fingerprinter
      * Length-controlled lexical richness (MATTR-50, Distinct-2/3, hapax)
      * Prosodic cadence variance & burstiness (anti-AI 16-22 word plateau)
      * Birkhoff / Wundt / Schmidhuber zlib compression & surprisal arc
      * CSS/SVG OKLCH hue discipline, 60-30-10 balance, typography scale,
        SVG layer depth/viewBox hygiene, and optional Pillow screenshot metrics
      * GDPO per-channel normalized composite scoring (0..10)
  - Layer 2: AesCode Visual Graph Rubrics (12-item binary YES/NO VGR checklists
      + robust JSON parser + async multimodal/text judge runner)
  - Layer 3: Anti-Goodharting length-disentanglement penalty helper
  - Layer 4: Few-Shot Personal Taste Oracle (pure-Python L2 MAP Bradley-Terry
      logistic MLE regularized toward Bayesian Public Taste Priors, <1 ms CPU,
      zero cold-start via PUBLIC_TASTE_PRIORS, atomic JSON persistence, and
      fit_from_corpus() for empirical public preference datasets).
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
import inspect
import io
import json
import math
import os
from pathlib import Path
import re
import time
from typing import Any
import zlib

try:
    from PIL import Image, ImageFilter

    _HAS_PIL = True
except Exception:  # pragma: no cover - optional dependency fallback
    Image = None  # type: ignore[assignment]
    ImageFilter = None  # type: ignore[assignment]
    _HAS_PIL = False

try:
    import numpy as _np

    _HAS_NUMPY = True
except Exception:  # pragma: no cover - optional dependency fallback
    _np = None  # type: ignore[assignment]
    _HAS_NUMPY = False


__all__ = [
    "FEATURE_NAMES",
    "PUBLIC_TASTE_PRIORS",
    "DEFAULT_EMPIRICAL_PRIORS_PATH",
    "ArtifactKind",
    "AestheticReport",
    "PersonalTasteOracle",
    "is_aesthetic_oracle_enabled",
    "load_empirical_public_priors",
    "list_public_taste_priors",
    "get_public_taste_prior",
    "detect_artifact_kind",
    "is_3d_scene_html",
    "rgb_to_oklch",
    "wcag_contrast_ratio",
    "apca_contrast_lc",
    "evaluate_prose_aesthetics",
    "evaluate_visual_code_aesthetics",
    "evaluate_3d_scene_aesthetics",
    "extract_feature_vector",
    "score_artifact",
    "build_vgr_binary_checklist",
    "build_3d_vgr_binary_checklist",
    "parse_vgr_json_response",
    "evaluate_vgr_binary",
    "compute_length_penalty",
]


FEATURE_NAMES: tuple[str, ...] = (
    "anti_slop_clean",
    "lexical_richness",
    "cadence_rhythm",
    "wundt_complexity",
    "compression_progress",
    "structural_clarity",
    "concrete_specificity",
    "conciseness",
    "color_harmony_oklch",
    "contrast_apca",
    "palette_restraint",
    "whitespace_balance",
    "typographic_hierarchy",
    "visual_symmetry",
    "layer_depth",
    "originality_signal",
)


def _normalize_prior(raw: Mapping[str, float], target_norm: float = 1.2) -> dict[str, float]:
    vec = {k: float(raw.get(k, 0.0)) for k in FEATURE_NAMES}
    norm = math.sqrt(sum(v * v for v in vec.values()))
    if norm <= 1e-12:
        return vec
    scale = target_norm / norm
    return {k: round(v * scale, 4) for k, v in vec.items()}


PUBLIC_TASTE_PRIORS: dict[str, dict[str, float]] = {
    "balanced_craft": _normalize_prior(
        {
            "anti_slop_clean": 1.05,
            "lexical_richness": 0.65,
            "cadence_rhythm": 0.70,
            "wundt_complexity": 0.75,
            "compression_progress": 0.65,
            "structural_clarity": 0.85,
            "concrete_specificity": 0.85,
            "conciseness": 0.65,
            "color_harmony_oklch": 0.80,
            "contrast_apca": 1.00,
            "palette_restraint": 0.70,
            "whitespace_balance": 0.80,
            "typographic_hierarchy": 0.80,
            "visual_symmetry": 0.55,
            "layer_depth": 0.65,
            "originality_signal": 0.85,
        }
    ),
    "editorial_swiss": _normalize_prior(
        {
            "anti_slop_clean": 0.90,
            "lexical_richness": 0.35,
            "cadence_rhythm": 0.40,
            "wundt_complexity": 0.45,
            "compression_progress": 0.30,
            "structural_clarity": 1.15,
            "concrete_specificity": 0.65,
            "conciseness": 1.35,
            "color_harmony_oklch": 0.70,
            "contrast_apca": 1.45,
            "palette_restraint": 1.50,
            "whitespace_balance": 1.55,
            "typographic_hierarchy": 1.55,
            "visual_symmetry": 0.85,
            "layer_depth": 0.25,
            "originality_signal": 0.45,
        }
    ),
    "vivid_expressive": _normalize_prior(
        {
            "anti_slop_clean": 0.85,
            "lexical_richness": 1.05,
            "cadence_rhythm": 1.40,
            "wundt_complexity": 1.15,
            "compression_progress": 0.95,
            "structural_clarity": 0.45,
            "concrete_specificity": 0.55,
            "conciseness": 0.20,
            "color_harmony_oklch": 1.55,
            "contrast_apca": 0.90,
            "palette_restraint": 0.25,
            "whitespace_balance": 0.40,
            "typographic_hierarchy": 0.60,
            "visual_symmetry": 0.65,
            "layer_depth": 1.55,
            "originality_signal": 1.50,
        }
    ),
    "literary_antislop": _normalize_prior(
        {
            "anti_slop_clean": 1.65,
            "lexical_richness": 1.50,
            "cadence_rhythm": 1.55,
            "wundt_complexity": 1.40,
            "compression_progress": 1.35,
            "structural_clarity": 0.65,
            "concrete_specificity": 1.15,
            "conciseness": 0.85,
            "color_harmony_oklch": 0.15,
            "contrast_apca": 0.20,
            "palette_restraint": 0.15,
            "whitespace_balance": 0.20,
            "typographic_hierarchy": 0.20,
            "visual_symmetry": 0.15,
            "layer_depth": 0.15,
            "originality_signal": 1.50,
        }
    ),
    "technical_precision": _normalize_prior(
        {
            "anti_slop_clean": 1.35,
            "lexical_richness": 0.40,
            "cadence_rhythm": 0.30,
            "wundt_complexity": 0.55,
            "compression_progress": 0.50,
            "structural_clarity": 1.60,
            "concrete_specificity": 1.60,
            "conciseness": 1.45,
            "color_harmony_oklch": 0.40,
            "contrast_apca": 1.35,
            "palette_restraint": 0.75,
            "whitespace_balance": 0.80,
            "typographic_hierarchy": 0.95,
            "visual_symmetry": 0.35,
            "layer_depth": 0.25,
            "originality_signal": 0.45,
        }
    ),
    "3d_museum_craft": _normalize_prior(
        {
            "anti_slop_clean": 1.40,
            "lexical_richness": 0.15,
            "cadence_rhythm": 0.15,
            "wundt_complexity": 1.30,
            "compression_progress": 0.25,
            "structural_clarity": 1.45,
            "concrete_specificity": 1.15,
            "conciseness": 0.30,
            "color_harmony_oklch": 1.35,
            "contrast_apca": 1.25,
            "palette_restraint": 0.65,
            "whitespace_balance": 1.10,
            "typographic_hierarchy": 0.70,
            "visual_symmetry": 0.90,
            "layer_depth": 1.65,
            "originality_signal": 1.55,
        }
    ),
}

DEFAULT_EMPIRICAL_PRIORS_PATH: Path = (
    Path(__file__).resolve().parent.parent / "assets" / "taste_priors" / "public_taste_priors.json"
)

_EMPIRICAL_PRIORS_CACHE: dict[str, tuple[float, dict[str, dict[str, Any]]]] = {}


def load_empirical_public_priors(
    path: str | Path | None = None,
) -> dict[str, dict[str, Any]]:
    """Load calibrated empirical public taste priors from JSON.

    Gracefully returns ``{}`` if the file is missing, unreadable, or malformed so
    callers never crash when empirical prior assets have not been generated.
    """
    target = Path(path) if path is not None else DEFAULT_EMPIRICAL_PRIORS_PATH
    try:
        stat = target.stat()
    except OSError:
        return {}

    cache_key = str(target.resolve())
    cached = _EMPIRICAL_PRIORS_CACHE.get(cache_key)
    if cached is not None and cached[0] == stat.st_mtime:
        return {
            name: {**meta, "weights": dict(meta["weights"])}
            for name, meta in cached[1].items()
        }

    try:
        with open(target, "r", encoding="utf-8") as f:
            raw = json.load(f)
    except Exception:
        return {}

    raw_priors = raw.get("priors") if isinstance(raw, dict) else None
    if not isinstance(raw_priors, dict):
        return {}

    loaded: dict[str, dict[str, Any]] = {}
    for name, entry in raw_priors.items():
        if not isinstance(name, str) or not name.strip() or not isinstance(entry, dict):
            continue
        raw_w = entry.get("weights")
        if not isinstance(raw_w, dict):
            continue
        weights: dict[str, float] = {}
        valid = True
        for feat in FEATURE_NAMES:
            try:
                fval = float(raw_w.get(feat, 0.0))
            except (TypeError, ValueError):
                valid = False
                break
            if not math.isfinite(fval):
                valid = False
                break
            weights[feat] = fval
        if not valid:
            continue
        clean_entry = dict(entry)
        clean_entry["weights"] = weights
        loaded[name] = clean_entry

    _EMPIRICAL_PRIORS_CACHE[cache_key] = (stat.st_mtime, loaded)
    return {
        name: {**meta, "weights": dict(meta["weights"])}
        for name, meta in loaded.items()
    }


def list_public_taste_priors(
    *,
    include_empirical: bool = True,
    empirical_path: str | Path | None = None,
) -> list[str]:
    """Return all available public taste prior names (hand-crafted + empirical)."""
    names = list(PUBLIC_TASTE_PRIORS.keys())
    if include_empirical:
        for emp_name in load_empirical_public_priors(empirical_path):
            if emp_name not in PUBLIC_TASTE_PRIORS:
                names.append(emp_name)
    return names


def get_public_taste_prior(
    name: str,
    *,
    empirical_path: str | Path | None = None,
) -> dict[str, float]:
    """Resolve a public taste prior vector by name (hand-crafted or empirical)."""
    if name in PUBLIC_TASTE_PRIORS:
        return dict(PUBLIC_TASTE_PRIORS[name])
    empirical = load_empirical_public_priors(empirical_path)
    if name in empirical:
        return dict(empirical[name]["weights"])
    valid = sorted(set(PUBLIC_TASTE_PRIORS) | set(empirical))
    raise ValueError(f"Unknown prior_name={name!r}. Valid priors: {valid}")


class ArtifactKind(str, Enum):
    PROSE = "prose"
    HTML_UI = "html_ui"
    SVG = "svg"
    SCENE_3D = "3d_scene"
    ARCHITECTURE = "architecture"
    AUTO = "auto"


def is_aesthetic_oracle_enabled() -> bool:
    """Return True when APEX_AESTHETIC_ORACLE env var is enabled (default False)."""
    raw = os.environ.get("APEX_AESTHETIC_ORACLE", "").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def _clamp(val: float, lo: float, hi: float) -> float:
    if val < lo:
        return lo
    if val > hi:
        return hi
    return val


def _sigmoid(x: float) -> float:
    if x >= 0.0:
        if x > 60.0:
            return 1.0
        return 1.0 / (1.0 + math.exp(-x))
    if x < -60.0:
        return 0.0
    ex = math.exp(x)
    return ex / (1.0 + ex)


def _to_signed_feature(unit_score: float) -> float:
    """Map a [0.0, 1.0] quality channel to standardized [-1.0, 1.0] feature space."""
    return _clamp(2.0 * unit_score - 1.0, -1.0, 1.0)


def _empty_feature_vector() -> dict[str, float]:
    return {k: 0.0 for k in FEATURE_NAMES}


@dataclass
class AestheticReport:
    kind: ArtifactKind
    overall_score: float
    channels: dict[str, float] = field(default_factory=dict)
    feature_vector: dict[str, float] = field(default_factory=_empty_feature_vector)
    hard_fails: list[str] = field(default_factory=list)
    diagnostics: list[str] = field(default_factory=list)
    slop_hits: list[str] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    elapsed_ms: float = 0.0
    details: dict[str, Any] = field(default_factory=dict)

    def to_prompt_summary(self, max_chars: int = 900) -> str:
        """Format a dense, actionable LLM-ready critique summary bounded to max_chars."""
        if max_chars <= 0:
            return ""
        parts: list[str] = [
            f"[AestheticOracle kind={self.kind.value} score={self.overall_score:.2f}/10]"
        ]
        if self.hard_fails:
            parts.append("HARD_FAILS: " + ", ".join(self.hard_fails))
        if self.channels:
            ordered = sorted(self.channels.items(), key=lambda kv: kv[1])
            chan_str = ", ".join(f"{k}={v:.2f}" for k, v in ordered[:8])
            parts.append(f"Channels(low->high): {chan_str}")
        if self.slop_hits:
            preview = ", ".join(self.slop_hits[:8])
            parts.append(f"AI_SLOP({len(self.slop_hits)}): {preview}")
        if self.diagnostics:
            parts.append("Fixes: " + " | ".join(self.diagnostics[:6]))
        text = "\n".join(parts)
        if len(text) <= max_chars:
            return text
        if max_chars <= 3:
            return text[:max_chars]
        return text[: max_chars - 3].rstrip() + "..."


# ---------------------------------------------------------------------------
# Artifact Kind Detection
# ---------------------------------------------------------------------------

_FENCE_RE = re.compile(r"^\s*```[a-zA-Z0-9_-]*\s*\n(.*?)\n```\s*$", re.DOTALL)
_HTML_DOC_RE = re.compile(
    r"<!doctype\s+html|<html\b|<head\b|<body\b",
    re.IGNORECASE,
)
_HTML_UI_TAG_RE = re.compile(
    r"<(?:div|section|header|main|nav|footer|article|button|form|input|canvas|table|style|script)\b",
    re.IGNORECASE,
)
_SVG_OPEN_RE = re.compile(r"<svg\b[^>]*>", re.IGNORECASE)
_SVG_INNER_RE = re.compile(
    r"</svg>|\bviewBox\s*=|<(?:path|circle|ellipse|rect|polygon|polyline|defs|linearGradient|g)\b",
    re.IGNORECASE,
)
_ARCH_HEADING_RE = re.compile(r"(?m)^#{1,4}\s+\S")
_ARCH_CUES_RE = re.compile(
    r"\b(?:architecture|arquitectura|latency|latencia|throughput|sla|slo|rto|rpo|p95|p99|"
    r"failover|sharding|quorum|idempotent|idempotency|circuit\s+breaker|backpressure|"
    r"trade-?offs?|adr|rfc|runbook|unit\s+economics|cac|ltv|gross\s+margin|"
    r"control\s+plane|data\s+plane|event-?driven|microservices?|distributed|"
    r"consensus|replication|partition|observability|telemetry|failure\s+modes?)\b",
    re.IGNORECASE,
)
_ARCH_STRUCT_RE = re.compile(
    r"(```mermaid|\|[\s:-]+\|[\s:-]+\||┌─|\+---+|--+>|==+>|\b(?:ms|qps|rps|mb/s|gb/s|tb)\b)",
    re.IGNORECASE,
)

# Three.js / WebGL 3D scene detectors (applied to FULL HTML including <script>)
_THREE_STRONG_CODE_RE = re.compile(
    r"(?:\bnew\s+(?:THREE\.)?(?:WebGLRenderer|WebGPURenderer)\s*\("
    r"|\bimport\s+[^;]{1,120}\bfrom\s*['\"](?:three|three/addons/[^'\"]+|https?://[^'\"]*three[^'\"]*)['\"]"
    r"|['\"]three['\"]\s*:\s*['\"][^'\"]*three[^'\"]*['\"]"
    r"|<script[^>]+src\s*=\s*['\"][^'\"]*three(?:\.min|\.module|\.core|\.webgpu)?\.js[^'\"]*['\"])",
    re.IGNORECASE,
)
_THREE_SECONDARY_RES: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:THREE\.)?PerspectiveCamera\b"),
    re.compile(r"\b(?:THREE\.)?OrbitControls\b"),
    re.compile(r"\bnew\s+(?:THREE\.)?Scene\s*\("),
    re.compile(r"\b(?:THREE\.)?Mesh(?:Standard|Physical|Lambert|Phong|Basic)Material\b"),
    re.compile(r"\b(?:THREE\.)?(?:Box|Sphere|Cylinder|Cone|Torus|Plane|Buffer|Extrude|Tube|Lathe)Geometry\b"),
    re.compile(r"\b(?:PMREMGenerator|RoomEnvironment|ACESFilmicToneMapping|PCFSoftShadowMap)\b"),
    re.compile(r"\bgetContext\s*\(\s*['\"]webgl2?['\"]", re.IGNORECASE),
)


def is_3d_scene_html(content: str) -> bool:
    """Return True when HTML/JS code implements a Three.js or WebGL 3D scene."""
    raw = _strip_outer_fence(content)
    if not raw or len(raw) < 80:
        return False
    low = raw.lower()
    if "<script" not in low and "three" not in low and "webgl" not in low:
        return False
    if _THREE_STRONG_CODE_RE.search(raw):
        return True
    hits = sum(1 for rx in _THREE_SECONDARY_RES if rx.search(raw))
    return hits >= 2


def _strip_outer_fence(content: str) -> str:
    stripped = (content or "").strip()
    m = _FENCE_RE.match(stripped)
    return m.group(1).strip() if m else stripped


def detect_artifact_kind(content: str) -> ArtifactKind:
    """Reliably classify an artifact as SCENE_3D, SVG, HTML_UI, ARCHITECTURE, or PROSE."""
    raw = _strip_outer_fence(content)
    if not raw:
        return ArtifactKind.PROSE

    # Full HTML documents: distinguish 3D Three.js/WebGL scenes from 2D HTML UIs.
    if _HTML_DOC_RE.search(raw[:4000]):
        if is_3d_scene_html(raw):
            return ArtifactKind.SCENE_3D
        return ArtifactKind.HTML_UI

    # Standalone SVG documents (optionally preceded by XML declaration or comments).
    head_clean = re.sub(
        r"^\s*(?:<\?xml[^?]*\?>\s*|<!--.*?-->\s*)*",
        "",
        raw[:2000],
        flags=re.DOTALL,
    )
    if head_clean.lower().startswith("<svg") and _SVG_INNER_RE.search(raw):
        return ArtifactKind.SVG

    # HTML fragment with multiple UI/layout tags and closing tags.
    html_tags = _HTML_UI_TAG_RE.findall(raw)
    if len(html_tags) >= 3 and ("</" in raw):
        if is_3d_scene_html(raw):
            return ArtifactKind.SCENE_3D
        return ArtifactKind.HTML_UI

    # Embedded SVG with minimal surrounding prose.
    if _SVG_OPEN_RE.search(raw) and _SVG_INNER_RE.search(raw):
        svg_start = raw.lower().find("<svg")
        svg_end = raw.lower().rfind("</svg>")
        if svg_start != -1 and svg_end > svg_start:
            svg_ratio = (svg_end + 6 - svg_start) / max(1, len(raw))
            if svg_ratio >= 0.45:
                return ArtifactKind.SVG

    # Structured technical architecture / strategy document.
    headings = len(_ARCH_HEADING_RE.findall(raw))
    arch_cues = len(_ARCH_CUES_RE.findall(raw))
    arch_struct = len(_ARCH_STRUCT_RE.findall(raw))
    if (headings >= 2 and (arch_cues >= 3 or (arch_cues >= 2 and arch_struct >= 1))) or (
        arch_cues >= 5 and arch_struct >= 2
    ):
        return ArtifactKind.ARCHITECTURE

    return ArtifactKind.PROSE


# ---------------------------------------------------------------------------
# Layer 1A: Exact Color Science (sRGB -> Linear -> Oklab -> OKLCH, WCAG, APCA)
# ---------------------------------------------------------------------------

def _srgb_channel_to_linear(c: float) -> float:
    c = _clamp(c / 255.0, 0.0, 1.0)
    if c <= 0.04045:
        return c / 12.92
    return ((c + 0.055) / 1.055) ** 2.4


def rgb_to_oklch(r: float, g: float, b: float) -> tuple[float, float, float]:
    """Convert sRGB (0..255) to perceptual OKLCH (L in [0,1], C >= 0, H in [0,360))."""
    lr = _srgb_channel_to_linear(float(r))
    lg = _srgb_channel_to_linear(float(g))
    lb = _srgb_channel_to_linear(float(b))

    l_lms = 0.4122214708 * lr + 0.5363325363 * lg + 0.0514459929 * lb
    m_lms = 0.2119034982 * lr + 0.6806995451 * lg + 0.1073969566 * lb
    s_lms = 0.0883024619 * lr + 0.2817188376 * lg + 0.6299787005 * lb

    l_ = math.cbrt(l_lms)
    m_ = math.cbrt(m_lms)
    s_ = math.cbrt(s_lms)

    L = 0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_
    a = 1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_
    b_val = 0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757662 * s_

    C = math.hypot(a, b_val)
    if C <= 1e-7:
        C = 0.0
        H = 0.0
    else:
        H = math.degrees(math.atan2(b_val, a)) % 360.0
    return (_clamp(L, 0.0, 1.0), C, H)


def wcag_contrast_ratio(
    rgb1: tuple[float, float, float],
    rgb2: tuple[float, float, float],
) -> float:
    """Compute WCAG 2.1 contrast ratio in [1.0, 21.0] for two sRGB (0..255) colors."""
    y1 = (
        0.2126 * _srgb_channel_to_linear(rgb1[0])
        + 0.7152 * _srgb_channel_to_linear(rgb1[1])
        + 0.0722 * _srgb_channel_to_linear(rgb1[2])
    )
    y2 = (
        0.2126 * _srgb_channel_to_linear(rgb2[0])
        + 0.7152 * _srgb_channel_to_linear(rgb2[1])
        + 0.0722 * _srgb_channel_to_linear(rgb2[2])
    )
    hi = max(y1, y2)
    lo = min(y1, y2)
    return (hi + 0.05) / (lo + 0.05)


def apca_contrast_lc(
    text_rgb: tuple[float, float, float],
    bg_rgb: tuple[float, float, float],
) -> float:
    """Compute APCA-W3 (0.0.98G-4g) signed perceptual lightness contrast Lc (~[-108, +106]).

    Positive Lc indicates dark text on light background (BoW).
    Negative Lc indicates light text on dark background (WoB).
    Magnitude |Lc| >= 60 is comfortable content text, >= 75 body text, < 30 illegible.
    """
    def _apca_y(rgb: tuple[float, float, float]) -> float:
        sr = _clamp(float(rgb[0]) / 255.0, 0.0, 1.0)
        sg = _clamp(float(rgb[1]) / 255.0, 0.0, 1.0)
        sb = _clamp(float(rgb[2]) / 255.0, 0.0, 1.0)
        y = 0.2126729 * (sr ** 2.4) + 0.7151522 * (sg ** 2.4) + 0.0721750 * (sb ** 2.4)
        if y <= 0.022:
            y = y + ((0.022 - y) ** 1.414)
        return y

    y_txt = _apca_y(text_rgb)
    y_bg = _apca_y(bg_rgb)
    if abs(y_bg - y_txt) < 0.0005:
        return 0.0

    if y_bg > y_txt:
        # Dark text on light background (BoW -> positive Lc)
        sapc = ((y_bg ** 0.56) - (y_txt ** 0.57)) * 1.14
        if sapc < 0.1:
            return 0.0
        return (sapc - 0.027) * 100.0
    else:
        # Light text on dark background (WoB -> negative Lc)
        sapc = ((y_bg ** 0.65) - (y_txt ** 0.62)) * 1.14
        if sapc > -0.1:
            return 0.0
        return (sapc + 0.027) * 100.0


# ---------------------------------------------------------------------------
# Color Parsing Helpers
# ---------------------------------------------------------------------------

_NAMED_CSS_COLORS: dict[str, tuple[int, int, int]] = {
    "black": (0, 0, 0),
    "white": (255, 255, 255),
    "red": (255, 0, 0),
    "green": (0, 128, 0),
    "blue": (0, 0, 255),
    "yellow": (255, 255, 0),
    "cyan": (0, 255, 255),
    "aqua": (0, 255, 255),
    "magenta": (255, 0, 255),
    "fuchsia": (255, 0, 255),
    "gray": (128, 128, 128),
    "grey": (128, 128, 128),
    "darkgray": (169, 169, 169),
    "darkgrey": (169, 169, 169),
    "lightgray": (211, 211, 211),
    "lightgrey": (211, 211, 211),
    "dimgray": (105, 105, 105),
    "silver": (192, 192, 192),
    "slategray": (112, 128, 144),
    "navy": (0, 0, 128),
    "teal": (0, 128, 128),
    "olive": (128, 128, 0),
    "maroon": (128, 0, 0),
    "purple": (128, 0, 128),
    "indigo": (75, 0, 130),
    "orange": (255, 165, 0),
    "coral": (255, 127, 80),
    "crimson": (220, 20, 60),
    "gold": (255, 215, 0),
    "ivory": (255, 255, 240),
    "linen": (250, 240, 230),
    "beige": (245, 245, 220),
    "snow": (255, 250, 250),
    "whitesmoke": (245, 245, 245),
    "ghostwhite": (248, 248, 255),
    "aliceblue": (240, 248, 255),
    "midnightblue": (25, 25, 112),
    "steelblue": (70, 130, 180),
    "dodgerblue": (30, 144, 255),
    "royalblue": (65, 105, 225),
    "forestgreen": (34, 139, 34),
    "seagreen": (46, 139, 87),
    "tomato": (255, 99, 71),
    "salmon": (250, 128, 114),
    "brown": (165, 42, 42),
    "tan": (210, 180, 140),
    "pink": (255, 192, 203),
    "violet": (238, 130, 238),
    "plum": (221, 160, 221),
    "khaki": (240, 230, 140),
    "wheat": (245, 222, 179),
    "charcoal": (54, 69, 79),
}

_HEX_COLOR_RE = re.compile(r"#([0-9a-fA-F]{3,8})\b")
_RGB_FUNC_RE = re.compile(
    r"rgba?\(\s*([0-9.]+%?)\s*[,\s]\s*([0-9.]+%?)\s*[,\s]\s*([0-9.]+%?)(?:\s*[,/]\s*([0-9.]+%?))?\s*\)",
    re.IGNORECASE,
)
_HSL_FUNC_RE = re.compile(
    r"hsla?\(\s*(-?[0-9.]+)(?:deg)?\s*[,\s]\s*([0-9.]+)%\s*[,\s]\s*([0-9.]+)%(?:\s*[,/]\s*([0-9.]+%?))?\s*\)",
    re.IGNORECASE,
)


def _hsl_to_rgb(h_deg: float, s_pct: float, l_pct: float) -> tuple[int, int, int]:
    h = (h_deg % 360.0) / 360.0
    s = _clamp(s_pct / 100.0, 0.0, 1.0)
    light = _clamp(l_pct / 100.0, 0.0, 1.0)
    if s == 0.0:
        v = int(round(light * 255.0))
        return (v, v, v)
    q = light * (1.0 + s) if light < 0.5 else light + s - light * s
    p = 2.0 * light - q

    def _hue2rgb(t: float) -> float:
        t = t % 1.0
        if t < 1.0 / 6.0:
            return p + (q - p) * 6.0 * t
        if t < 0.5:
            return q
        if t < 2.0 / 3.0:
            return p + (q - p) * (2.0 / 3.0 - t) * 6.0
        return p

    return (
        int(round(_clamp(_hue2rgb(h + 1.0 / 3.0), 0.0, 1.0) * 255.0)),
        int(round(_clamp(_hue2rgb(h), 0.0, 1.0) * 255.0)),
        int(round(_clamp(_hue2rgb(h - 1.0 / 3.0), 0.0, 1.0) * 255.0)),
    )


def _parse_rgb_channel(tok: str) -> int:
    tok = tok.strip()
    if tok.endswith("%"):
        return int(round(_clamp(float(tok[:-1]) * 2.55, 0.0, 255.0)))
    return int(round(_clamp(float(tok), 0.0, 255.0)))


def _parse_alpha(tok: str | None) -> float:
    if tok is None:
        return 1.0
    tok = tok.strip()
    if tok.endswith("%"):
        return _clamp(float(tok[:-1]) / 100.0, 0.0, 1.0)
    return _clamp(float(tok), 0.0, 1.0)


def _parse_single_color(value: str) -> tuple[int, int, int] | None:
    """Parse the first opaque/visible CSS color token from a CSS value string."""
    if not value:
        return None
    val = value.strip()
    low = val.lower()
    if low in {"none", "transparent", "inherit", "initial", "unset", "currentcolor"}:
        return None
    if low in _NAMED_CSS_COLORS:
        return _NAMED_CSS_COLORS[low]

    m_hex = _HEX_COLOR_RE.search(val)
    if m_hex:
        hx = m_hex.group(1)
        if len(hx) in (3, 4):
            if len(hx) == 4 and int(hx[3] * 2, 16) < 25:
                return None
            return (int(hx[0] * 2, 16), int(hx[1] * 2, 16), int(hx[2] * 2, 16))
        if len(hx) in (6, 8):
            if len(hx) == 8 and int(hx[6:8], 16) < 25:
                return None
            return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))

    m_rgb = _RGB_FUNC_RE.search(val)
    if m_rgb:
        if _parse_alpha(m_rgb.group(4)) < 0.12:
            return None
        return (
            _parse_rgb_channel(m_rgb.group(1)),
            _parse_rgb_channel(m_rgb.group(2)),
            _parse_rgb_channel(m_rgb.group(3)),
        )

    m_hsl = _HSL_FUNC_RE.search(val)
    if m_hsl:
        if _parse_alpha(m_hsl.group(4)) < 0.12:
            return None
        return _hsl_to_rgb(float(m_hsl.group(1)), float(m_hsl.group(2)), float(m_hsl.group(3)))

    for word in re.findall(r"\b[a-zA-Z]+\b", low):
        if word in _NAMED_CSS_COLORS:
            return _NAMED_CSS_COLORS[word]
    return None


def _extract_all_colors(text: str) -> list[tuple[int, int, int]]:
    colors: list[tuple[int, int, int]] = []
    for m in _HEX_COLOR_RE.finditer(text):
        hx = m.group(1)
        if len(hx) in (3, 4):
            if len(hx) == 4 and int(hx[3] * 2, 16) < 25:
                continue
            colors.append((int(hx[0] * 2, 16), int(hx[1] * 2, 16), int(hx[2] * 2, 16)))
        elif len(hx) in (6, 8):
            if len(hx) == 8 and int(hx[6:8], 16) < 25:
                continue
            colors.append((int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16)))
    for m in _RGB_FUNC_RE.finditer(text):
        if _parse_alpha(m.group(4)) < 0.12:
            continue
        colors.append(
            (
                _parse_rgb_channel(m.group(1)),
                _parse_rgb_channel(m.group(2)),
                _parse_rgb_channel(m.group(3)),
            )
        )
    for m in _HSL_FUNC_RE.finditer(text):
        if _parse_alpha(m.group(4)) < 0.12:
            continue
        colors.append(_hsl_to_rgb(float(m.group(1)), float(m.group(2)), float(m.group(3))))
    return colors


def _rgb_to_hex(rgb: tuple[int, int, int]) -> str:
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"


# ---------------------------------------------------------------------------
# Layer 1B: Prose & Architecture Deterministic Oracles
# ---------------------------------------------------------------------------

# Precompiled EN + ES AI-slop phrase & structural cliché patterns: (label, regex, weight)
_SLOP_PATTERNS: tuple[tuple[str, re.Pattern[str], float], ...] = (
    # Core English LLM lexical tells
    ("tapestry", re.compile(r"\b(?:rich\s+|intricate\s+|vibrant\s+)?tapestr(?:y|ies)\b", re.I), 1.3),
    ("delve", re.compile(r"\bdelv(?:e|es|ed|ing)\b", re.I), 1.3),
    ("beacon", re.compile(r"\bbeacon(?:\s+of)?\b", re.I), 1.2),
    ("testament", re.compile(r"\b(?:stands?\s+as\s+a\s+|a\s+)?testament(?:\s+to)?\b", re.I), 1.2),
    ("intricate", re.compile(r"\bintricate(?:ly)?\b", re.I), 1.0),
    ("landscape", re.compile(r"\b(?:ever-evolving\s+|evolving\s+|digital\s+|complex\s+|modern\s+)?landscape\b", re.I), 0.9),
    ("underscore", re.compile(r"\bunderscor(?:e|es|ed|ing)\b", re.I), 1.1),
    ("realm", re.compile(r"\brealms?\b", re.I), 1.1),
    ("pivotal", re.compile(r"\bpivotal\b", re.I), 1.0),
    ("ever-evolving", re.compile(r"\bever-evolving\b", re.I), 1.2),
    ("multifaceted", re.compile(r"\bmultifaceted\b", re.I), 1.0),
    ("paramount", re.compile(r"\bparamount\b", re.I), 1.0),
    ("synergy", re.compile(r"\bsynerg(?:y|ies|istic)\b", re.I), 1.0),
    ("holistic", re.compile(r"\bholistic(?:ally)?\b", re.I), 0.9),
    ("cutting-edge", re.compile(r"\bcutting-edge\b", re.I), 0.9),
    ("game-changer", re.compile(r"\bgame-?changer\b", re.I), 1.1),
    ("seamlessly", re.compile(r"\bseamless(?:ly)?\b", re.I), 0.8),
    ("vibrant", re.compile(r"\bvibrant\s+(?:tapestry|community|ecosystem|mosaic|world)\b", re.I), 1.1),
    (
        "it's not just X, it's Y",
        re.compile(r"\bit(?:'s|\s+is)\s+not\s+(?:just|merely|only)\b[^.!?\n]{1,90}\b(?:it(?:'s|\s+is)|but\s+(?:also|rather))\b", re.I),
        1.5,
    ),
    ("not just X, but Y", re.compile(r"\bnot\s+only\b[^.!?\n]{1,80}\bbut\s+also\b", re.I), 0.9),
    (
        "in today's fast-paced world",
        re.compile(r"\bin\s+today'?s\s+(?:fast-paced|rapidly\s+evolving|digital|modern)\s+world\b", re.I),
        1.5,
    ),
    ("it is worth noting", re.compile(r"\bit\s+(?:is|'s)\s+(?:worth\s+noting|important\s+to\s+note)\s+that\b", re.I), 1.1),
    ("serves as a reminder", re.compile(r"\bserves?\s+as\s+a\s+(?:poignant\s+|powerful\s+)?reminder\b", re.I), 1.3),
    (
        "moralizing wrap-up",
        re.compile(
            r"\b(?:in\s+conclusion|ultimately,\s+it\s+reminds\s+us|as\s+we\s+move\s+forward|"
            r"paving\s+the\s+way\s+for|the\s+future\s+belongs\s+to|together,?\s+we\s+can)\b",
            re.I,
        ),
        1.2,
    ),
    ("let's dive in", re.compile(r"\b(?:let'?s\s+dive\s+in|without\s+further\s+ado)\b", re.I), 1.2),
    # Core Spanish LLM lexical & structural tells
    ("un tapiz de", re.compile(r"\b(?:un\s+|rico\s+|intrincado\s+)?tapiz(?:\s+de)?\b", re.I), 1.4),
    ("cabe destacar", re.compile(r"\bcabe\s+(?:destacar|señalar|mencionar)\b", re.I), 1.3),
    ("en última instancia", re.compile(r"\ben\s+[úu]ltima\s+instancia\b", re.I), 1.3),
    (
        "no solo X sino también Y",
        re.compile(r"\bno\s+(?:es\s+)?s[oó]lo\b[^.!?\n]{1,90}\bsino\s+(?:tambi[eé]n|que)\b", re.I),
        1.4,
    ),
    (
        "panorama en constante evolución",
        re.compile(r"\b(?:en\s+el\s+)?panorama\s+(?:actual|digital|en\s+constante\s+evoluci[oó]n)\b", re.I),
        1.3,
    ),
    (
        "en el dinámico mundo",
        re.compile(r"\ben\s+el\s+(?:din[aá]mico|cambiante|vertiginoso)\s+mundo\b", re.I),
        1.4,
    ),
    (
        "un papel fundamental/crucial",
        re.compile(r"\b(?:juega|desempe[ñn]a)\s+un\s+papel\s+(?:fundamental|crucial|clave|pivotal)\b", re.I),
        1.2,
    ),
    ("faro de", re.compile(r"\bfaro\s+de\b", re.I), 1.2),
    ("testimonio de", re.compile(r"\btestimonio\s+de\b", re.I), 1.2),
    ("intrincado/a", re.compile(r"\bintrincad[oa]s?\b", re.I), 1.0),
    (
        "cierre moralizante ES",
        re.compile(
            r"\b(?:en\s+conclusi[oó]n|en\s+definitiva,\s+nos\s+recuerda|"
            r"a\s+medida\s+que\s+avanzamos|en\s+un\s+mundo\s+cada\s+vez\s+m[aá]s|sin\s+duda\s+alguna)\b",
            re.I,
        ),
        1.2,
    ),
)

_FILLER_PHRASES_RE = re.compile(
    r"\b(?:in\s+order\s+to|due\s+to\s+the\s+fact\s+that|with\s+respect\s+to|"
    r"it\s+should\s+be\s+noted\s+that|for\s+all\s+intents\s+and\s+purposes|"
    r"at\s+the\s+end\s+of\s+the\s+day|when\s+it\s+comes\s+to|"
    r"con\s+el\s+fin\s+de|debido\s+al\s+hecho\s+de\s+que|en\s+lo\s+que\s+respecta\s+a|"
    r"es\s+importante\s+destacar\s+que)\b",
    re.IGNORECASE,
)
_VAGUE_HEDGE_RE = re.compile(
    r"\b(?:various|numerous|significant|important|essential|effectively|"
    r"generally|somewhat|things|aspects|factors|solutions|innovative|"
    r"diversos|numerosos|significativo|aspectos|factores|soluciones|innovador(?:a|es)?)\b",
    re.IGNORECASE,
)
_CONCRETE_NUM_RE = re.compile(
    r"\b\d+(?:[.,]\d+)?(?:\s*(?:ms|s|sec|min|hr|h|hz|khz|mhz|ghz|kb|mb|gb|tb|pb|"
    r"px|rem|em|cm|mm|km|m|kg|g|ml|l|w|kw|mw|v|ma|°c|°f|%|qps|rps|tps|fps|bps|usd|eur|€|\$))?\b",
    re.IGNORECASE,
)
_WORD_RE = re.compile(r"[^\W\d_]+(?:['’-][^\W\d_]+)*", re.UNICODE)
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-ZÁÉÍÓÚÑ¿¡\"'«(])|\n{2,}")
_PROPER_OR_QUOTED_RE = re.compile(
    r'(?:"[^"\n]{2,50}"|«[^»\n]{2,50}»|(?<!^)(?<!\. )\b[A-ZÁÉÍÓÚÑ][a-záéíóúñ]{2,}\b)'
)
_SENSORY_CONCRETE_RE = re.compile(
    r"\b(?:rust|salt|iron|glass|cedar|copper|ash|gravel|brass|rain|smoke|chalk|"
    r"linen|ink|bone|frost|mud|steam|oak|steel|brick|shadow|lantern|velvet|"
    r"coppery|bitter|acrid|crisp|cold|damp|hum|click|clatter|whistle|crack|"
    r"óxido|sal|hierro|vidrio|cobre|ceniza|grava|lluvia|humo|tiza|tinta|"
    r"hueso|escarcha|barro|vapor|acero|ladrillo|sombra|linterna|frío|crujir|"
    r"socket|mutex|wal|b-tree|raft|ring\s+buffer|nvme|cache|queue|shard|"
    r"timeout|retry|backoff|canary|checkpoint|ledger|bitmap|bloom\s+filter)\b",
    re.IGNORECASE,
)


def _scan_slop(text: str) -> tuple[list[str], float]:
    """Return (exact matched slop phrases, weighted slop hit score)."""
    hits: list[str] = []
    seen: set[str] = set()
    weighted = 0.0
    for _label, pat, weight in _SLOP_PATTERNS:
        for m in pat.finditer(text):
            exact = re.sub(r"\s+", " ", m.group(0).strip())
            key = exact.lower()
            if key and key not in seen:
                seen.add(key)
                hits.append(exact)
            weighted += weight
    return hits, weighted


def _compute_mattr(tokens: Sequence[str], window: int = 50) -> float:
    n = len(tokens)
    if n == 0:
        return 0.0
    if n <= window:
        return len(set(tokens)) / n
    counts: Counter[str] = Counter(tokens[:window])
    distinct = len(counts)
    total = distinct / window
    steps = n - window
    for i in range(steps):
        out_tok = tokens[i]
        counts[out_tok] -= 1
        if counts[out_tok] == 0:
            del counts[out_tok]
            distinct -= 1
        in_tok = tokens[i + window]
        if counts[in_tok] == 0:
            distinct += 1
        counts[in_tok] += 1
        total += distinct / window
    return total / (steps + 1)


def _distinct_n(tokens: Sequence[str], n_gram: int) -> float:
    n = len(tokens)
    if n < n_gram:
        return 1.0 if n > 0 else 0.0
    grams = {tuple(tokens[i : i + n_gram]) for i in range(n - n_gram + 1)}
    return len(grams) / (n - n_gram + 1)


def _split_sentences(text: str) -> list[str]:
    protected = re.sub(
        r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Sra|Jr|vs|etc|e\.g|i\.e|Fig|No)\.\s+",
        lambda m: m.group(0).replace(".", "<DOT>"),
        text,
    )
    raw_parts = _SENT_SPLIT_RE.split(protected.strip())
    out: list[str] = []
    for part in raw_parts:
        s = part.replace("<DOT>", ".").strip()
        if s:
            for sub in re.split(r"\n+(?=[#*\-•\d]+[.)\s])", s):
                sub = sub.strip()
                if sub:
                    out.append(sub)
    return out


def _wundt_inverted_u(ratio: float, lo_opt: float = 0.42, hi_opt: float = 0.62, sigma: float = 0.16) -> float:
    """Inverted-U Wundt curve peaking at 1.0 inside [lo_opt, hi_opt]."""
    if lo_opt <= ratio <= hi_opt:
        return 1.0
    dist = (lo_opt - ratio) if ratio < lo_opt else (ratio - hi_opt)
    return math.exp(-0.5 * ((dist / sigma) ** 2))


def _compute_compression_metrics(raw_bytes: bytes) -> tuple[float, float, float]:
    """Return (calibrated_zlib_ratio, wundt_score, compression_progress_score)."""
    n = len(raw_bytes)
    if n == 0:
        return (0.0, 0.0, 0.0)
    comp_len = len(zlib.compress(raw_bytes, level=6))
    eff_comp = max(1.0, comp_len - (10.0 if n < 220 else 6.0))
    ratio = _clamp(eff_comp / n, 0.02, 1.05)
    wundt = _wundt_inverted_u(ratio, lo_opt=0.42, hi_opt=0.62, sigma=0.16)

    if n < 180:
        return (ratio, wundt, _clamp(0.45 + 0.45 * wundt, 0.0, 1.0))

    n_chunks = min(8, max(4, n // 140))
    chunk_size = n // n_chunks
    chunks = [raw_bytes[i * chunk_size : (i + 1) * chunk_size] for i in range(n_chunks - 1)]
    chunks.append(raw_bytes[(n_chunks - 1) * chunk_size :])

    prefix = chunks[0]
    prev_comp = len(zlib.compress(prefix, level=6))
    novelty_ratios: list[float] = []
    for ch in chunks[1:]:
        standalone = max(1, len(zlib.compress(ch, level=6)) - 8)
        prefix = prefix + ch
        new_comp = len(zlib.compress(prefix, level=6))
        delta = max(0, new_comp - prev_comp)
        prev_comp = new_comp
        novelty_ratios.append(_clamp(delta / standalone, 0.0, 1.2))

    if not novelty_ratios:
        return (ratio, wundt, 0.5)
    mean_nov = sum(novelty_ratios) / len(novelty_ratios)
    progress_center = _wundt_inverted_u(mean_nov, lo_opt=0.56, hi_opt=0.86, sigma=0.20)
    nov_std = math.sqrt(sum((x - mean_nov) ** 2 for x in novelty_ratios) / len(novelty_ratios))
    dyn_bonus = _clamp(nov_std / 0.12, 0.0, 1.0) * 0.15
    progress_score = _clamp(0.85 * progress_center + dyn_bonus, 0.0, 1.0)
    return (ratio, wundt, progress_score)


def _compute_surprisal_arc(token_logprobs: Sequence[float]) -> tuple[float, float, float]:
    """Compute (surprisal_mean, surprisal_std, surprisal_arc_score) from token logprobs."""
    vals = [max(0.0, -float(lp)) for lp in token_logprobs if math.isfinite(float(lp))]
    if len(vals) < 4:
        return (0.0, 0.0, 0.5)
    mean_s = sum(vals) / len(vals)
    var_s = sum((v - mean_s) ** 2 for v in vals) / len(vals)
    std_s = math.sqrt(var_s)
    mean_score = _wundt_inverted_u(mean_s, lo_opt=1.1, hi_opt=3.4, sigma=0.55)
    std_score = _wundt_inverted_u(std_s, lo_opt=0.6, hi_opt=2.2, sigma=0.35)
    arc_score = _clamp(0.55 * mean_score + 0.45 * std_score, 0.0, 1.0)
    return (mean_s, std_s, arc_score)


def evaluate_prose_aesthetics(
    text: str,
    *,
    reference_len: int | None = None,
    token_logprobs: Sequence[float] | None = None,
    kind: ArtifactKind = ArtifactKind.PROSE,
) -> AestheticReport:
    """Deterministic Layer-1 aesthetic oracle for prose and technical architecture text."""
    t0 = time.perf_counter()
    clean = (text or "").strip()
    eff_kind = ArtifactKind.ARCHITECTURE if kind == ArtifactKind.ARCHITECTURE else ArtifactKind.PROSE

    if not clean:
        elapsed = (time.perf_counter() - t0) * 1000.0
        fv = {
            k: (-1.0 if k in {"anti_slop_clean", "lexical_richness", "structural_clarity"} else 0.0)
            for k in FEATURE_NAMES
        }
        return AestheticReport(
            kind=eff_kind,
            overall_score=0.0,
            channels={"anti_slop": 0.0, "lexical": 0.0, "cadence": 0.0, "wundt": 0.0, "specificity": 0.0},
            feature_vector=fv,
            hard_fails=["empty_artifact"],
            diagnostics=["Artifact is empty."],
            slop_hits=[],
            metrics={"word_count": 0.0, "char_count": 0.0},
            elapsed_ms=round(elapsed, 3),
        )

    tokens = _WORD_RE.findall(clean.lower())
    n_words = len(tokens)
    n_chars = len(clean)
    hard_fails: list[str] = []
    diagnostics: list[str] = []

    if n_words < 8:
        hard_fails.append("degenerate_stub")
        diagnostics.append(f"Text is too short ({n_words} words) to establish voice or structure.")

    # 1. Bilingual EN+ES AI-Slop detection
    slop_hits, slop_weight = _scan_slop(clean)
    slop_per_100 = (slop_weight / max(10, n_words)) * 100.0
    anti_slop_score = _clamp(
        math.exp(-0.22 * slop_per_100) * (1.0 - 0.03 * min(10, len(slop_hits))),
        0.0,
        1.0,
    )
    if slop_hits:
        sample = ", ".join(slop_hits[:5])
        diagnostics.append(f"Remove AI-slop clichés ({len(slop_hits)} found): {sample}.")
    if len(slop_hits) >= 6 and slop_per_100 >= 5.5:
        hard_fails.append("excessive_ai_slop")

    # 2. Length-controlled lexical richness
    mattr50 = _compute_mattr(tokens, window=50)
    dist2 = _distinct_n(tokens, 2)
    dist3 = _distinct_n(tokens, 3)
    freq = Counter(tokens)
    hapax_vocab_ratio = sum(1 for c in freq.values() if c == 1) / max(1, len(freq))
    hapax_token_ratio = sum(1 for c in freq.values() if c == 1) / max(1, n_words)

    mattr_score = _clamp((mattr50 - 0.48) / 0.36, 0.0, 1.0)
    d2_score = _clamp((dist2 - 0.55) / 0.38, 0.0, 1.0)
    d3_score = _clamp((dist3 - 0.65) / 0.32, 0.0, 1.0)
    hapax_score = _clamp((hapax_vocab_ratio - 0.40) / 0.42, 0.0, 1.0)
    lexical_score = _clamp(
        0.42 * mattr_score + 0.23 * d2_score + 0.20 * d3_score + 0.15 * hapax_score,
        0.0,
        1.0,
    )
    if n_words >= 30 and mattr50 < 0.62:
        diagnostics.append(f"Low lexical diversity (MATTR-50={mattr50:.2f}); reduce repeated phrasing.")

    # 3. Prosodic cadence variance & burstiness
    sentences = _split_sentences(clean)
    sent_lens = [len(_WORD_RE.findall(s)) for s in sentences]
    sent_lens = [x for x in sent_lens if x > 0]
    if len(sent_lens) >= 2:
        mean_sl = sum(sent_lens) / len(sent_lens)
        std_sl = math.sqrt(sum((x - mean_sl) ** 2 for x in sent_lens) / len(sent_lens))
        cv_sl = std_sl / max(1.0, mean_sl)
        succ_diffs = [abs(sent_lens[i + 1] - sent_lens[i]) for i in range(len(sent_lens) - 1)]
        burstiness = (sum(succ_diffs) / len(succ_diffs)) / max(1.0, mean_sl)
        plateau_ratio = sum(1 for x in sent_lens if 16 <= x <= 22) / len(sent_lens)
        has_short = any(x <= 9 for x in sent_lens)
        has_long = any(x >= 18 for x in sent_lens)

        std_score = _wundt_inverted_u(std_sl, lo_opt=5.5, hi_opt=13.5, sigma=4.2)
        cv_score = _wundt_inverted_u(cv_sl, lo_opt=0.35, hi_opt=0.85, sigma=0.25)
        burst_score = _clamp(burstiness / 0.55, 0.0, 1.0)
        cadence_score = 0.40 * std_score + 0.30 * cv_score + 0.30 * burst_score
        if has_short and has_long:
            cadence_score = min(1.0, cadence_score + 0.08)
        if len(sent_lens) >= 3 and std_sl < 3.6 and plateau_ratio >= 0.55:
            cadence_score *= 0.45
            diagnostics.append(
                f"Monotone sentence cadence (std={std_sl:.1f}, {plateau_ratio:.0%} in 16-22 word AI plateau); "
                "mix punchy short and longer sentences."
            )
        elif len(sent_lens) >= 4 and std_sl < 3.0:
            cadence_score *= 0.65
            diagnostics.append(f"Flat sentence rhythm (std={std_sl:.1f}); vary sentence length for human cadence.")
        cadence_score = _clamp(cadence_score, 0.0, 1.0)
    else:
        mean_sl = float(sent_lens[0]) if sent_lens else 0.0
        std_sl = 0.0
        cv_sl = 0.0
        burstiness = 0.0
        plateau_ratio = 0.0
        cadence_score = 0.40

    # 4. Birkhoff / Wundt / Schmidhuber compression & optional surprisal arc
    zlib_ratio, wundt_score, comp_prog_score = _compute_compression_metrics(clean.encode("utf-8"))
    surprisal_mean = 0.0
    surprisal_std = 0.0
    surprisal_arc = 0.5
    if token_logprobs:
        surprisal_mean, surprisal_std, surprisal_arc = _compute_surprisal_arc(token_logprobs)
        comp_prog_score = _clamp(0.55 * comp_prog_score + 0.45 * surprisal_arc, 0.0, 1.0)
        wundt_score = _clamp(0.70 * wundt_score + 0.30 * surprisal_arc, 0.0, 1.0)

    if zlib_ratio < 0.34 and n_words >= 40:
        diagnostics.append(f"High redundancy (zlib ratio={zlib_ratio:.2f}); tighten repetitive phrasing.")
    elif zlib_ratio > 0.78 and n_words >= 40:
        diagnostics.append(f"Low structural coherence (zlib ratio={zlib_ratio:.2f}); improve thematic continuity.")

    # 5. Concrete specificity vs abstract vagueness
    num_hits = len(_CONCRETE_NUM_RE.findall(clean))
    sensory_hits = len(_SENSORY_CONCRETE_RE.findall(clean))
    entity_hits = len(_PROPER_OR_QUOTED_RE.findall(clean))
    vague_hits = len(_VAGUE_HEDGE_RE.findall(clean))
    concrete_density = (num_hits * 1.1 + sensory_hits * 1.4 + entity_hits * 0.7) / max(15, n_words) * 100.0
    vague_density = (vague_hits / max(15, n_words)) * 100.0
    specificity_score = _clamp(
        0.25 + 0.75 * (1.0 - math.exp(-0.22 * concrete_density)) - 0.045 * vague_density,
        0.0,
        1.0,
    )
    if eff_kind == ArtifactKind.ARCHITECTURE and num_hits < 3 and n_words >= 60:
        specificity_score = min(specificity_score, 0.48)
        diagnostics.append("Architecture lacks concrete quantitative specs (latencies, capacities, SLAs, or costs).")
    elif n_words >= 50 and specificity_score < 0.45:
        diagnostics.append("Prose is overly abstract; ground claims with concrete sensory details, numbers, or named examples.")

    # 6. Structural clarity & paragraph / heading discipline
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", clean) if p.strip()]
    headings = _ARCH_HEADING_RE.findall(clean)
    has_tables_or_code = bool(re.search(r"```|\|[\s:-]+\|", clean))
    max_para_words = max((len(_WORD_RE.findall(p)) for p in paragraphs), default=0)

    if eff_kind == ArtifactKind.ARCHITECTURE:
        heading_score = _clamp(len(headings) / 4.0, 0.0, 1.0)
        para_score = 1.0 if (len(paragraphs) >= 3 and max_para_words <= 140) else 0.55
        struct_bonus = 0.15 if has_tables_or_code else 0.0
        structural_score = _clamp(0.45 * heading_score + 0.40 * para_score + struct_bonus, 0.0, 1.0)
        heading_levels = {len(h.strip().split()[0]) for h in headings}
        typo_hier_score = _clamp(0.35 + 0.30 * len(heading_levels) + (0.20 if has_tables_or_code else 0.0), 0.0, 1.0)
        ws_score = _clamp(1.0 - max(0, max_para_words - 95) / 140.0, 0.25, 1.0)
    else:
        if n_words >= 120 and len(paragraphs) == 1:
            structural_score = 0.45
            diagnostics.append("Single wall of text; split into deliberate paragraphs for pacing.")
        else:
            para_balance = (
                1.0
                if max_para_words <= 130
                else _clamp(1.0 - (max_para_words - 130) / 180.0, 0.35, 1.0)
            )
            sent_sanity = 1.0 if (6.0 <= mean_sl <= 28.0 or n_words < 20) else 0.65
            structural_score = _clamp(0.55 * para_balance + 0.45 * sent_sanity, 0.0, 1.0)
        typo_hier_score = 0.5
        ws_score = 0.5

    # 7. Conciseness & length-disentanglement check
    filler_hits = len(_FILLER_PHRASES_RE.findall(clean))
    filler_per_100 = (filler_hits / max(15, n_words)) * 100.0
    conciseness_score = _clamp(0.95 - 0.14 * filler_per_100 - 0.03 * vague_density, 0.10, 1.0)
    length_ratio = 1.0
    if reference_len is not None and reference_len > 0:
        length_ratio = n_chars / float(reference_len)
        if length_ratio > 1.25:
            hard_fails.append("length_bloat")
            excess = length_ratio - 1.25
            conciseness_score = _clamp(conciseness_score * math.exp(-1.1 * excess), 0.0, 1.0)
            diagnostics.append(
                f"Length bloat detected ({n_chars} vs ref {reference_len}, ratio={length_ratio:.2f}x > 1.25x); cut verbosity."
            )
    if filler_hits >= 2:
        diagnostics.append(f"Trim {filler_hits} filler phrases ('in order to', 'due to the fact that', etc.).")

    # 8. Originality signal
    originality_score = _clamp(
        0.35 * anti_slop_score + 0.25 * d3_score + 0.20 * hapax_score + 0.20 * comp_prog_score,
        0.0,
        1.0,
    )

    channels: dict[str, float] = {
        "anti_slop": round(anti_slop_score, 4),
        "lexical": round(lexical_score, 4),
        "cadence": round(cadence_score, 4),
        "wundt": round(wundt_score, 4),
        "compression_progress": round(comp_prog_score, 4),
        "structural": round(structural_score, 4),
        "specificity": round(specificity_score, 4),
        "conciseness": round(conciseness_score, 4),
        "originality": round(originality_score, 4),
    }

    fv = _empty_feature_vector()
    fv["anti_slop_clean"] = round(_to_signed_feature(anti_slop_score), 4)
    fv["lexical_richness"] = round(_to_signed_feature(lexical_score), 4)
    fv["cadence_rhythm"] = round(_to_signed_feature(cadence_score), 4)
    fv["wundt_complexity"] = round(_to_signed_feature(wundt_score), 4)
    fv["compression_progress"] = round(_to_signed_feature(comp_prog_score), 4)
    fv["structural_clarity"] = round(_to_signed_feature(structural_score), 4)
    fv["concrete_specificity"] = round(_to_signed_feature(specificity_score), 4)
    fv["conciseness"] = round(_to_signed_feature(conciseness_score), 4)
    fv["originality_signal"] = round(_to_signed_feature(originality_score), 4)
    if eff_kind == ArtifactKind.ARCHITECTURE:
        fv["typographic_hierarchy"] = round(_to_signed_feature(typo_hier_score), 4)
        fv["whitespace_balance"] = round(_to_signed_feature(ws_score), 4)

    overall = _gdpo_composite_score(channels, eff_kind, hard_fails)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    metrics: dict[str, float] = {
        "word_count": float(n_words),
        "char_count": float(n_chars),
        "slop_count": float(len(slop_hits)),
        "slop_per_100w": round(slop_per_100, 4),
        "mattr_50": round(mattr50, 4),
        "distinct_2": round(dist2, 4),
        "distinct_3": round(dist3, 4),
        "hapax_ratio": round(hapax_vocab_ratio, 4),
        "hapax_token_ratio": round(hapax_token_ratio, 4),
        "sent_count": float(len(sent_lens)),
        "sent_len_mean": round(mean_sl, 4),
        "sent_len_std": round(std_sl, 4),
        "sent_len_cv": round(cv_sl, 4),
        "cadence_burstiness": round(burstiness, 4),
        "ai_plateau_ratio": round(plateau_ratio, 4),
        "zlib_ratio": round(zlib_ratio, 4),
        "length_ratio": round(length_ratio, 4),
    }
    if token_logprobs:
        metrics["surprisal_mean"] = round(surprisal_mean, 4)
        metrics["surprisal_std"] = round(surprisal_std, 4)
        metrics["surprisal_arc_score"] = round(surprisal_arc, 4)

    return AestheticReport(
        kind=eff_kind,
        overall_score=overall,
        channels=channels,
        feature_vector=fv,
        hard_fails=hard_fails,
        diagnostics=diagnostics,
        slop_hits=slop_hits,
        metrics=metrics,
        elapsed_ms=round(elapsed_ms, 3),
    )


# ---------------------------------------------------------------------------
# Layer 1C: Visual Code (HTML UI + SVG + Optional Pixel Screenshot) Oracles
# ---------------------------------------------------------------------------

_SCRIPT_BLOCK_RE = re.compile(r"<script\b[^>]*>.*?</script>", re.I | re.S)
_STYLE_BLOCK_RE = re.compile(r"<style\b[^>]*>(.*?)</style>", re.I | re.S)
_CSS_COMMENT_RE = re.compile(r"/\*.*?\*/", re.S)
_CSS_RULE_RE = re.compile(r"([^{}@]+?)\{([^{}]+)\}")
_CSS_VAR_DEF_RE = re.compile(r"(--[a-zA-Z0-9_-]+)\s*:\s*([^;{}]+)")
_CSS_VAR_REF_RE = re.compile(r"var\(\s*(--[a-zA-Z0-9_-]+)(?:\s*,\s*([^)]+))?\s*\)")
_INLINE_STYLE_RE = re.compile(r"style\s*=\s*['\"]([^'\"]+)['\"]", re.I)
_FONT_SIZE_RE = re.compile(r"font-size\s*:\s*([^;}\"']+)", re.I)
_LINE_HEIGHT_RE = re.compile(r"line-height\s*:\s*([0-9.]+)", re.I)
_FONT_FAMILY_RE = re.compile(r"font-family\s*:\s*([^;}\"']+)", re.I)
_SVG_VIEWBOX_RE = re.compile(r"viewBox\s*=\s*['\"]([^'\"]+)['\"]", re.I)
_SVG_PRIMITIVE_RE = re.compile(
    r"<(?:path|circle|ellipse|rect|polygon|polyline|line|text|use)\b",
    re.I,
)
_SVG_CURVE_CMD_RE = re.compile(r"[CcQqSsTtAa]")
_SVG_DEFS_ITEM_RE = re.compile(
    r"<(?:linearGradient|radialGradient|filter|clipPath|mask|pattern|symbol)\b",
    re.I,
)
_SVG_TEXT_FILL_RE = re.compile(r"<text\b[^>]*\bfill\s*=\s*['\"]([^'\"]+)['\"]", re.I)
_SVG_BG_RECT_RE = re.compile(
    r"<rect\b[^>]*(?:width\s*=\s*['\"](?:100%|\d{3,})['\"][^>]*\bfill\s*=\s*['\"]([^'\"]+)['\"]|"
    r"\bfill\s*=\s*['\"]([^'\"]+)['\"][^>]*width\s*=\s*['\"](?:100%|\d{3,})['\"])",
    re.I,
)
_SVG_TAG_STREAM_RE = re.compile(r"<(/?)g\b", re.I)
_HTML_TAG_STRIP_RE = re.compile(r"<[^>]+>")
_LAYOUT_TOKENS_RE = re.compile(
    r"\b(?:display\s*:\s*(?:grid|flex)|gap\s*:|padding\s*:|margin\s*:|max-width\s*:|grid-template|aspect-ratio)\b",
    re.I,
)
_CSS_DECL_SPLIT_RE = re.compile(r";")


def _resolve_css_vars(value: str, var_map: Mapping[str, str], depth: int = 2) -> str:
    cur = value
    for _ in range(depth):
        if "var(" not in cur:
            break
        cur = _CSS_VAR_REF_RE.sub(
            lambda m: var_map.get(m.group(1), (m.group(2) or "").strip()),
            cur,
        )
    return cur


def _parse_css_declarations(block: str, var_map: Mapping[str, str]) -> dict[str, str]:
    decls: dict[str, str] = {}
    for raw_item in _CSS_DECL_SPLIT_RE.split(block):
        if ":" not in raw_item:
            continue
        k, v = raw_item.split(":", 1)
        k = k.strip().lower()
        v = _resolve_css_vars(v.strip(), var_map)
        if k and v:
            decls[k] = v
    return decls


def _parse_font_size_px(val: str) -> float | None:
    v = val.strip().lower()
    if v.startswith("clamp(") and v.endswith(")"):
        inner = [p.strip() for p in v[6:-1].split(",")]
        pxs = [p for p in (_parse_font_size_px(x) for x in inner) if p is not None]
        if pxs:
            return sum(pxs) / len(pxs)
        return None
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(px|rem|em|pt)\b", v)
    if not m:
        return None
    num = float(m.group(1))
    unit = m.group(2)
    if unit == "px":
        return num
    if unit in ("rem", "em"):
        return num * 16.0
    if unit == "pt":
        return num * 1.3333
    return None


def _hue_angle_diff(h1: float, h2: float) -> float:
    d = abs(h1 - h2) % 360.0
    return 360.0 - d if d > 180.0 else d


def _evaluate_oklch_palette(colors: Sequence[tuple[int, int, int]]) -> dict[str, Any]:
    """Analyze OKLCH hue discipline, 60-30-10 balance, palette restraint, and muddy washes."""
    if not colors:
        return {
            "harmony": 0.45,
            "restraint": 0.50,
            "distinct_total": 0,
            "distinct_chromatic": 0,
            "neutral_ratio": 0.5,
            "muddy_ratio": 0.0,
            "ai_purple_slop": False,
        }

    oklch_list = [rgb_to_oklch(r, g, b) for (r, g, b) in colors]
    clusters: list[tuple[float, float, float, int]] = []
    for L, C, H in oklch_list:
        matched = -1
        for idx, (cL, cC, cH, cnt) in enumerate(clusters):
            if abs(L - cL) < 0.055 and abs(C - cC) < 0.035 and (
                (C < 0.04 and cC < 0.04) or _hue_angle_diff(H, cH) < 14.0
            ):
                matched = idx
                break
        if matched >= 0:
            cL, cC, cH, cnt = clusters[matched]
            clusters[matched] = (cL, cC, cH, cnt + 1)
        else:
            clusters.append((L, C, H, 1))

    neutral_count = sum(1 for _L, C, _H in oklch_list if C < 0.04)
    neutral_ratio = neutral_count / len(oklch_list)

    chromatic_clusters = sorted(
        [(L, C, H, cnt) for (L, C, H, cnt) in clusters if C >= 0.04],
        key=lambda x: x[3],
        reverse=True,
    )
    hue_families: list[float] = []
    for _L, _C, H, _cnt in chromatic_clusters:
        if all(_hue_angle_diff(H, fh) >= 22.0 for fh in hue_families):
            hue_families.append(H)

    n_hue_fam = len(hue_families)
    if n_hue_fam == 0:
        restraint = 0.88
    elif n_hue_fam <= 3:
        restraint = 0.96
    elif n_hue_fam == 4:
        restraint = 0.84
    elif n_hue_fam == 5:
        restraint = 0.66
    else:
        restraint = _clamp(0.60 - 0.10 * (n_hue_fam - 5), 0.10, 0.60)

    if n_hue_fam <= 1:
        hue_harmony = 0.86
    else:
        pair_scores: list[float] = []
        top_hues = hue_families[:5]
        for i in range(len(top_hues)):
            for j in range(i + 1, len(top_hues)):
                dh = _hue_angle_diff(top_hues[i], top_hues[j])
                if dh <= 55.0:
                    s = 0.92
                elif 155.0 <= dh <= 180.0:
                    s = 0.95
                elif 105.0 <= dh <= 155.0:
                    s = 0.88
                elif 75.0 <= dh <= 105.0:
                    s = 0.72
                else:
                    s = 0.58
                pair_scores.append(s)
        hue_harmony = sum(pair_scores) / max(1, len(pair_scores))

    balance_60_30_10 = _wundt_inverted_u(neutral_ratio, lo_opt=0.35, hi_opt=0.85, sigma=0.25)

    muddy = sum(1 for L, C, _H in oklch_list if 0.36 <= L <= 0.64 and 0.03 <= C <= 0.085)
    muddy_ratio = muddy / len(oklch_list)
    muddy_pen = 0.30 * max(0.0, muddy_ratio - 0.35)

    hex_set = {_rgb_to_hex(c) for c in colors}
    ai_purple_slop = bool(
        ({"#667eea", "#764ba2"} <= hex_set)
        or ({"#8b5cf6", "#ec4899"} <= hex_set)
        or ({"#6366f1", "#a855f7", "#ec4899"} <= hex_set)
    )

    harmony = _clamp(
        0.52 * hue_harmony
        + 0.33 * balance_60_30_10
        + 0.15 * restraint
        - muddy_pen
        - (0.08 if ai_purple_slop else 0.0),
        0.0,
        1.0,
    )
    return {
        "harmony": harmony,
        "restraint": restraint,
        "distinct_total": len(clusters),
        "distinct_chromatic": n_hue_fam,
        "neutral_ratio": neutral_ratio,
        "muddy_ratio": muddy_ratio,
        "ai_purple_slop": ai_purple_slop,
    }


def _analyze_screenshot(screenshot_path: str) -> dict[str, float] | None:
    """Compute real pixel whitespace, quadrant symmetry, and edge/PNG complexity via PIL."""
    if not _HAS_PIL or not screenshot_path:
        return None
    p = Path(screenshot_path)
    if not p.is_file():
        return None
    try:
        with Image.open(p) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((256, 256))
            w, h = rgb.size
            if w < 4 or h < 4:
                return None

            buf = io.BytesIO()
            rgb.save(buf, format="PNG", compress_level=6)
            png_ratio = len(buf.getvalue()) / float(max(1, w * h * 3))

            if _HAS_NUMPY:
                arr = _np.asarray(rgb, dtype=_np.float32)
                color_std = float(_np.std(arr))
                border = _np.concatenate(
                    [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]],
                    axis=0,
                )
                bg = _np.median(border, axis=0)
                dist = _np.sqrt(_np.sum((arr - bg) ** 2, axis=2))
                whitespace_ratio = float(_np.mean(dist < 18.0))

                fg_mass = _np.clip(dist / 255.0, 0.0, 1.0)
                my, mx = h // 2, w // 2
                tl = float(_np.sum(fg_mass[:my, :mx]))
                tr = float(_np.sum(fg_mass[:my, mx:]))
                bl = float(_np.sum(fg_mass[my:, :mx]))
                br = float(_np.sum(fg_mass[my:, mx:]))

                lum = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
                gx = _np.abs(lum[:, 1:] - lum[:, :-1])
                gy = _np.abs(lum[1:, :] - lum[:-1, :])
                edge_density = float(0.5 * (_np.mean(gx > 12.0) + _np.mean(gy > 12.0)))
            else:
                pixels = list(rgb.getdata())
                n_px = len(pixels)
                mean_r = sum(px[0] for px in pixels) / n_px
                mean_g = sum(px[1] for px in pixels) / n_px
                mean_b = sum(px[2] for px in pixels) / n_px
                var = sum(
                    (px[0] - mean_r) ** 2 + (px[1] - mean_g) ** 2 + (px[2] - mean_b) ** 2
                    for px in pixels
                ) / (3.0 * n_px)
                color_std = math.sqrt(var)
                bg_px = pixels[0]
                ws_cnt = 0
                tl = tr = bl = br = 0.0
                my, mx = h // 2, w // 2
                for idx, px in enumerate(pixels):
                    d = math.sqrt(
                        (px[0] - bg_px[0]) ** 2 + (px[1] - bg_px[1]) ** 2 + (px[2] - bg_px[2]) ** 2
                    )
                    if d < 18.0:
                        ws_cnt += 1
                    mass = min(1.0, d / 255.0)
                    y_i, x_i = divmod(idx, w)
                    if y_i < my:
                        if x_i < mx:
                            tl += mass
                        else:
                            tr += mass
                    else:
                        if x_i < mx:
                            bl += mass
                        else:
                            br += mass
                whitespace_ratio = ws_cnt / n_px
                edges = rgb.convert("L").filter(ImageFilter.FIND_EDGES)
                edge_vals = list(edges.getdata())
                edge_density = sum(1 for v in edge_vals if v > 18) / max(1, len(edge_vals))

            total_mass = tl + tr + bl + br
            if total_mass <= 1e-4:
                quad_sym = 0.0
            else:
                left = tl + bl
                right = tr + br
                top = tl + tr
                bottom = bl + br
                h_bal = 1.0 - abs(left - right) / (left + right + 1e-6)
                v_bal = 1.0 - abs(top - bottom) / (top + bottom + 1e-6)
                quad_sym = _clamp(0.62 * h_bal + 0.38 * v_bal, 0.0, 1.0)

            return {
                "img_whitespace_ratio": round(whitespace_ratio, 4),
                "img_quadrant_symmetry": round(quad_sym, 4),
                "img_edge_density": round(edge_density, 4),
                "img_png_ratio": round(png_ratio, 4),
                "img_color_std": round(color_std, 4),
            }
    except Exception:
        return None


# Tailwind CSS v3 exact perceptual palette & utility extractors (activated only when Tailwind classes appear)
_TW_SHADE_HEX: dict[str, dict[str, str]] = {
    "slate": {"50": "#f8fafc", "100": "#f1f5f9", "200": "#e2e8f0", "300": "#cbd5e1", "400": "#94a3b8", "500": "#64748b", "600": "#475569", "700": "#334155", "800": "#1e293b", "900": "#0f172a", "950": "#020617"},
    "gray": {"50": "#f9fafb", "100": "#f3f4f6", "200": "#e5e7eb", "300": "#d1d5db", "400": "#9ca3af", "500": "#6b7280", "600": "#4b5563", "700": "#374151", "800": "#1f2937", "900": "#111827", "950": "#030712"},
    "zinc": {"50": "#fafafa", "100": "#f4f4f5", "200": "#e4e4e7", "300": "#d4d4d8", "400": "#a1a1aa", "500": "#71717a", "600": "#52525b", "700": "#3f3f46", "800": "#27272a", "900": "#18181b", "950": "#09090b"},
    "neutral": {"50": "#fafafa", "100": "#f5f5f5", "200": "#e5e5e5", "300": "#d4d4d4", "400": "#a3a3a3", "500": "#737373", "600": "#525252", "700": "#404040", "800": "#262626", "900": "#171717", "950": "#0a0a0a"},
    "stone": {"50": "#fafaf9", "100": "#f5f5f4", "200": "#e7e5e4", "300": "#d6d3d1", "400": "#a8a29e", "500": "#78716c", "600": "#57534e", "700": "#44403c", "800": "#292524", "900": "#1c1917", "950": "#0c0a09"},
    "red": {"50": "#fef2f2", "100": "#fee2e2", "200": "#fecaca", "300": "#fca5a5", "400": "#f87171", "500": "#ef4444", "600": "#dc2626", "700": "#b91c1c", "800": "#991b1b", "900": "#7f1d1d", "950": "#450a0a"},
    "orange": {"50": "#fff7ed", "100": "#ffedd5", "200": "#fed7aa", "300": "#fdba74", "400": "#fb923c", "500": "#f97316", "600": "#ea580c", "700": "#c2410c", "800": "#9a3412", "900": "#7c2d12", "950": "#431407"},
    "amber": {"50": "#fffbeb", "100": "#fef3c7", "200": "#fde68a", "300": "#fcd34d", "400": "#fbbf24", "500": "#f59e0b", "600": "#d97706", "700": "#b45309", "800": "#92400e", "900": "#78350f", "950": "#451a03"},
    "yellow": {"50": "#fefce8", "100": "#fef9c3", "200": "#fef08a", "300": "#fde047", "400": "#facc15", "500": "#eab308", "600": "#ca8a04", "700": "#a16207", "800": "#854d0e", "900": "#713f12", "950": "#422006"},
    "lime": {"50": "#f7fee7", "100": "#ecfccb", "200": "#d9f99d", "300": "#bef264", "400": "#a3e635", "500": "#84cc16", "600": "#65a30d", "700": "#4d7c0f", "800": "#3f6212", "900": "#365314", "950": "#1a2e05"},
    "green": {"50": "#f0fdf4", "100": "#dcfce7", "200": "#bbf7d0", "300": "#86efac", "400": "#4ade80", "500": "#22c55e", "600": "#16a34a", "700": "#15803d", "800": "#166534", "900": "#14532d", "950": "#052e16"},
    "emerald": {"50": "#ecfdf5", "100": "#d1fae5", "200": "#a7f3d0", "300": "#6ee7b7", "400": "#34d399", "500": "#10b981", "600": "#059669", "700": "#047857", "800": "#065f46", "900": "#064e3b", "950": "#022c22"},
    "teal": {"50": "#f0fdfa", "100": "#ccfbf1", "200": "#99f6e4", "300": "#5eead4", "400": "#2dd4bf", "500": "#14b8a6", "600": "#0d9488", "700": "#0f766e", "800": "#115e59", "900": "#134e4a", "950": "#042f2e"},
    "cyan": {"50": "#ecfeff", "100": "#cffafe", "200": "#a5f3fc", "300": "#67e8f9", "400": "#22d3ee", "500": "#06b6d4", "600": "#0891b2", "700": "#0e7490", "800": "#155e75", "900": "#164e63", "950": "#083344"},
    "sky": {"50": "#f0f9ff", "100": "#e0f2fe", "200": "#bae6fd", "300": "#7dd3fc", "400": "#38bdf8", "500": "#0ea5e9", "600": "#0284c7", "700": "#0369a1", "800": "#075985", "900": "#0c4a6e", "950": "#082f49"},
    "blue": {"50": "#eff6ff", "100": "#dbeafe", "200": "#bfdbfe", "300": "#93c5fd", "400": "#60a5fa", "500": "#3b82f6", "600": "#2563eb", "700": "#1d4ed8", "800": "#1e40af", "900": "#1e3a8a", "950": "#172554"},
    "indigo": {"50": "#eef2ff", "100": "#e0e7ff", "200": "#c7d2fe", "300": "#a5b4fc", "400": "#818cf8", "500": "#6366f1", "600": "#4f46e5", "700": "#4338ca", "800": "#3730a3", "900": "#312e81", "950": "#1e1b4b"},
    "violet": {"50": "#f5f3ff", "100": "#ede9fe", "200": "#ddd6fe", "300": "#c4b5fd", "400": "#a78bfa", "500": "#8b5cf6", "600": "#7c3aed", "700": "#6d28d9", "800": "#5b21b6", "900": "#4c1d95", "950": "#2e1065"},
    "purple": {"50": "#faf5ff", "100": "#f3e8ff", "200": "#e9d5ff", "300": "#d8b4fe", "400": "#c084fc", "500": "#a855f7", "600": "#9333ea", "700": "#7e22ce", "800": "#6b21a8", "900": "#581c87", "950": "#3b0764"},
    "fuchsia": {"50": "#fdf4ff", "100": "#fae8ff", "200": "#f5d0fe", "300": "#f0abfc", "400": "#e879f9", "500": "#d946ef", "600": "#c026d3", "700": "#a21caf", "800": "#86198f", "900": "#701a75", "950": "#4a044e"},
    "pink": {"50": "#fdf2f8", "100": "#fce7f3", "200": "#fbcfe8", "300": "#f9a8d4", "400": "#f472b6", "500": "#ec4899", "600": "#db2777", "700": "#be185d", "800": "#9d174d", "900": "#831843", "950": "#500724"},
    "rose": {"50": "#fff1f2", "100": "#ffe4e6", "200": "#fecdd3", "300": "#fda4af", "400": "#fb7185", "500": "#f43f5e", "600": "#e11d48", "700": "#be123c", "800": "#9f1239", "900": "#881337", "950": "#4c0519"},
}
_TW_TEXT_SIZES_PX: dict[str, float] = {
    "text-xs": 12.0,
    "text-sm": 14.0,
    "text-base": 16.0,
    "text-lg": 18.0,
    "text-xl": 20.0,
    "text-2xl": 24.0,
    "text-3xl": 30.0,
    "text-4xl": 36.0,
    "text-5xl": 48.0,
    "text-6xl": 60.0,
    "text-7xl": 72.0,
    "text-8xl": 96.0,
    "text-9xl": 128.0,
}
_TW_TAG_STREAM_RE = re.compile(
    r"<(/?)([a-zA-Z][a-zA-Z0-9_-]*)([^>]*?)(/?)>",
    re.S,
)
_TW_CLASS_ATTR_RE = re.compile(
    r"\b(?:className|class)\s*=\s*(?:\"([^\"]*)\"|'([^']*)'|\{\s*`([^`]*)`\s*\})",
    re.S,
)
_TW_VOID_TAGS = frozenset({"area", "base", "br", "col", "embed", "hr", "img", "input", "link", "meta", "param", "source", "track", "wbr"})
_TW_COLOR_TOKEN_RE = re.compile(
    r"^(bg|text|border|from|via|to|fill|stroke|ring)-(white|black|(?:slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)-(?:50|100|200|300|400|500|600|700|800|900|950)|\[#[0-9a-fA-F]{3,6}\])$"
)
_TW_LAYOUT_TOKEN_RE = re.compile(
    r"^(?:flex|inline-flex|grid|inline-grid|grid-cols-\S+|gap-[xy0-9]\S*|space-[xy]-\S+|p[xytrbl]?-\d\S*|m[xytrbl]?-\d\S*|max-w-\S+|container)$"
)
_TW_ELEVATION_TOKEN_RE = re.compile(
    r"^(?:shadow(?:-(?:sm|md|lg|xl|2xl|inner))?|backdrop-blur(?:-\S+)?|bg-gradient-to-\S+|rounded(?:-(?:md|lg|xl|2xl|3xl|full))?|ring-\d\S*|border(?:-[248])?)$"
)
_TW_STATE_PREFIXES = ("hover:", "focus:", "active:", "disabled:", "group-hover:", "focus-within:", "focus-visible:")


def _resolve_tw_color(spec: str) -> tuple[int, int, int] | None:
    if spec == "white":
        return (255, 255, 255)
    if spec == "black":
        return (0, 0, 0)
    if spec.startswith("[#") and spec.endswith("]"):
        return _parse_single_color(spec[1:-1])
    if "-" in spec:
        fam, shade = spec.rsplit("-", 1)
        hx = _TW_SHADE_HEX.get(fam, {}).get(shade)
        if hx:
            return _parse_single_color(hx)
    return None


def _extract_tailwind_signals(markup: str) -> dict[str, Any]:
    """Extract perceptual colors, DOM-nested contrast pairs, typography, layout, and depth from Tailwind classes."""
    colors: list[tuple[int, int, int]] = []
    contrast_pairs: list[tuple[tuple[int, int, int], tuple[int, int, int], str]] = []
    bg_stack: list[tuple[str, tuple[int, int, int] | None]] = []
    default_bg: tuple[int, int, int] | None = None
    font_sizes: list[float] = []
    heading_sizes: list[float] = []
    body_sizes: list[float] = []
    has_font_family = False
    has_good_lh = False
    layout_hits = 0
    elevation_hits = 0
    has_grid_or_flex = False
    has_spacing = False
    design_tokens: set[str] = set()
    grad_families: set[str] = set()
    matched_any_tw = False

    def _inherited_bg() -> tuple[int, int, int] | None:
        for _t, bg_val in reversed(bg_stack):
            if bg_val is not None:
                return bg_val
        return default_bg

    for m in _TW_TAG_STREAM_RE.finditer(markup):
        is_close = bool(m.group(1))
        tag = m.group(2).lower()
        attrs = m.group(3) or ""
        is_self_close = bool(m.group(4)) or (tag in _TW_VOID_TAGS)

        if is_close:
            for idx in range(len(bg_stack) - 1, -1, -1):
                if bg_stack[idx][0] == tag:
                    del bg_stack[idx:]
                    break
            continue

        mc_attr = _TW_CLASS_ATTR_RE.search(attrs)
        raw_cls = (mc_attr.group(1) or mc_attr.group(2) or mc_attr.group(3) or "") if mc_attr else ""
        elem_bg: tuple[int, int, int] | None = None
        grad_bg: tuple[int, int, int] | None = None
        elem_fg: tuple[int, int, int] | None = None
        has_dynamic_cls = "${" in raw_cls

        if raw_cls:
            cleaned = re.sub(r"[\$\{\}\?\:\'\"`]", " ", raw_cls)
            is_page_shell = tag in ("body", "html", "main") or ("min-h-screen" in raw_cls)

            for tok in cleaned.split():
                is_state = tok.startswith(_TW_STATE_PREFIXES) or tok.startswith("dark:")
                base = tok.split(":")[-1]
                if "/" in base and not base.startswith("w-") and not base.startswith("h-"):
                    base = base.split("/", 1)[0]

                mc = _TW_COLOR_TOKEN_RE.match(base)
                if mc:
                    matched_any_tw = True
                    kind_prefix, spec = mc.group(1), mc.group(2)
                    rgb = _resolve_tw_color(spec)
                    if rgb is not None:
                        colors.append(rgb)
                        design_tokens.add(f"{kind_prefix}:{spec.split('-')[0]}")
                        if kind_prefix in ("from", "via", "to") and "-" in spec:
                            grad_families.add(spec.split("-", 1)[0])
                        if not is_state:
                            if kind_prefix == "bg":
                                elem_bg = rgb
                                if is_page_shell and default_bg is None:
                                    default_bg = rgb
                            elif kind_prefix in ("from", "to") and grad_bg is None:
                                grad_bg = rgb
                            elif kind_prefix == "text":
                                elem_fg = rgb
                    continue

                if base in _TW_TEXT_SIZES_PX:
                    matched_any_tw = True
                    px = _TW_TEXT_SIZES_PX[base]
                    font_sizes.append(px)
                    design_tokens.add(base)
                    if tag in ("h1", "h2") or px >= 24.0:
                        heading_sizes.append(px)
                    elif tag in ("p", "body", "span", "li", "div", "a", "td") and px <= 18.0:
                        body_sizes.append(px)
                    continue

                if base in ("font-sans", "font-serif", "font-mono"):
                    matched_any_tw = True
                    has_font_family = True
                    design_tokens.add(base)
                    continue

                if base in ("leading-normal", "leading-relaxed", "leading-loose", "leading-6", "leading-7"):
                    matched_any_tw = True
                    has_good_lh = True
                    continue

                if _TW_LAYOUT_TOKEN_RE.match(base):
                    matched_any_tw = True
                    layout_hits += 1
                    if base in ("flex", "inline-flex", "grid", "inline-grid") or base.startswith("grid-cols-"):
                        has_grid_or_flex = True
                    if base.startswith(("p-", "px-", "py-", "gap-", "space-", "max-w-")):
                        has_spacing = True
                    continue

                if _TW_ELEVATION_TOKEN_RE.match(base):
                    matched_any_tw = True
                    elevation_hits += 1
                    design_tokens.add(base.split("-", 1)[0])

        eff_bg = elem_bg if elem_bg is not None else grad_bg
        if elem_fg is not None and not has_dynamic_cls:
            pair_bg = eff_bg if eff_bg is not None else _inherited_bg()
            if pair_bg is not None and len(contrast_pairs) < 32:
                contrast_pairs.append((elem_fg, pair_bg, f"tw:{tag}"))

        if not is_self_close:
            bg_stack.append((tag, eff_bg))

    tw_purple_slop = bool(
        (grad_families & {"indigo", "purple", "violet"})
        and (grad_families & {"purple", "pink", "fuchsia"})
        and len(grad_families & {"indigo", "purple", "violet", "pink", "fuchsia"}) >= 2
    )

    return {
        "active": matched_any_tw,
        "colors": colors,
        "contrast_pairs": contrast_pairs,
        "default_bg": default_bg,
        "font_sizes": font_sizes,
        "heading_sizes": heading_sizes,
        "body_sizes": body_sizes,
        "has_font_family": has_font_family,
        "has_good_lh": has_good_lh,
        "layout_hits": layout_hits,
        "elevation_hits": elevation_hits,
        "has_grid_or_flex": has_grid_or_flex,
        "has_spacing": has_spacing,
        "design_token_count": len(design_tokens),
        "ai_purple_slop": tw_purple_slop,
    }


def evaluate_visual_code_aesthetics(
    code: str,
    *,
    kind: ArtifactKind = ArtifactKind.AUTO,
    screenshot_path: str | None = None,
) -> AestheticReport:
    """Deterministic Layer-1 aesthetic oracle for HTML/CSS UI, SVG, and 3D WebGL artifacts."""
    t0 = time.perf_counter()
    raw = _strip_outer_fence(code)
    eff_kind = detect_artifact_kind(raw) if kind == ArtifactKind.AUTO else kind
    if eff_kind == ArtifactKind.SCENE_3D:
        shot_bytes: bytes | None = None
        if screenshot_path:
            try:
                shot_bytes = Path(screenshot_path).read_bytes()
            except OSError:
                shot_bytes = None
        return evaluate_3d_scene_aesthetics(raw, screenshot_bytes=shot_bytes)
    if eff_kind not in (ArtifactKind.HTML_UI, ArtifactKind.SVG):
        eff_kind = ArtifactKind.SVG if "<svg" in raw.lower() else ArtifactKind.HTML_UI

    hard_fails: list[str] = []
    diagnostics: list[str] = []

    if not raw or len(raw) < 25:
        elapsed = (time.perf_counter() - t0) * 1000.0
        fv = {k: (-1.0 if k in {"structural_clarity", "layer_depth"} else 0.0) for k in FEATURE_NAMES}
        return AestheticReport(
            kind=eff_kind,
            overall_score=0.0,
            channels={"contrast": 0.0, "palette": 0.0, "hierarchy": 0.0, "craft": 0.0},
            feature_vector=fv,
            hard_fails=["degenerate_stub"],
            diagnostics=["Visual artifact is empty or trivially short."],
            slop_hits=[],
            metrics={"char_count": float(len(raw))},
            elapsed_ms=round(elapsed, 3),
        )

    no_script = _SCRIPT_BLOCK_RE.sub(" ", raw)
    style_blocks = _STYLE_BLOCK_RE.findall(no_script)
    css_text = _CSS_COMMENT_RE.sub(" ", "\n".join(style_blocks))
    inline_styles = _INLINE_STYLE_RE.findall(no_script)

    # 1. CSS custom properties / design tokens (+ optional Tailwind utility signals for React/JSX/HTML)
    tw_info = _extract_tailwind_signals(no_script) if eff_kind == ArtifactKind.HTML_UI else {"active": False}
    var_map: dict[str, str] = {}
    for m in _CSS_VAR_DEF_RE.finditer(css_text):
        var_map[m.group(1).strip()] = m.group(2).strip()
    token_count = len(var_map)
    if tw_info["active"] and token_count == 0:
        token_count = min(12, int(tw_info["design_token_count"] // 2))

    # 2. Extract colors across CSS, inline styles, Tailwind classes, and SVG attributes
    color_source = css_text + "\n" + "\n".join(inline_styles)
    if eff_kind == ArtifactKind.SVG or "<svg" in no_script.lower():
        svg_color_attrs = re.findall(
            r"(?:fill|stroke|stop-color|background(?:-color)?|color)\s*=\s*['\"]([^'\"]+)['\"]",
            no_script,
            re.I,
        )
        color_source += "\n" + "\n".join(svg_color_attrs)
    all_colors = _extract_all_colors(color_source)
    if tw_info["active"]:
        all_colors.extend(tw_info["colors"])
    for attr_val in re.findall(r"(?:fill|stroke|stop-color)\s*=\s*['\"]([a-zA-Z]+)['\"]", no_script, re.I):
        rgb = _NAMED_CSS_COLORS.get(attr_val.lower())
        if rgb is not None:
            all_colors.append(rgb)

    pal_info = _evaluate_oklch_palette(all_colors)
    if tw_info["active"] and tw_info["ai_purple_slop"] and not pal_info["ai_purple_slop"]:
        pal_info["ai_purple_slop"] = True
        pal_info["harmony"] = _clamp(float(pal_info["harmony"]) - 0.08, 0.0, 1.0)
    color_harmony = float(pal_info["harmony"])
    palette_restraint = float(pal_info["restraint"])
    if pal_info["distinct_chromatic"] >= 6:
        diagnostics.append(
            f"Unrestrained palette ({pal_info['distinct_chromatic']} chromatic hue families); "
            "restrict to 1-4 harmonious OKLCH hues."
        )
    if pal_info["muddy_ratio"] > 0.45:
        diagnostics.append(
            "Muddy mid-tone color wash detected; increase lightness separation between surface and accents."
        )
    if pal_info["ai_purple_slop"]:
        diagnostics.append("Generic AI purple-indigo gradient detected; choose a purposeful domain palette.")

    # 3. Extract foreground/background pairs & compute APCA Lc + WCAG 2.1 contrast
    # Distinguish explicit same-rule/DOM-paired colors from inferred-on-body colors so
    # nested light-on-dark panels (e.g. `.crt-head`, `.btn.active small`) never trigger
    # false-positive hard-fails against a light `body` background.
    contrast_pairs: list[tuple[tuple[int, int, int], tuple[int, int, int], str, bool]] = []
    default_bg: tuple[int, int, int] | None = None
    declared_bgs: list[tuple[int, int, int]] = []
    body_text_colors: list[tuple[tuple[int, int, int], str]] = []

    for m in _CSS_RULE_RE.finditer(css_text):
        sel = m.group(1).strip().lower()
        decls = _parse_css_declarations(m.group(2), var_map)
        bg = _parse_single_color(decls.get("background-color", "") or decls.get("background", ""))
        fg = _parse_single_color(decls.get("color", ""))
        if bg is not None:
            declared_bgs.append(bg)
        if any(s in sel for s in ("body", ":root", "html")) and bg is not None and default_bg is None:
            default_bg = bg
        if fg is not None and bg is not None:
            contrast_pairs.append((fg, bg, sel[:40], True))
        elif fg is not None:
            body_text_colors.append((fg, sel[:40]))

    for style_val in inline_styles:
        decls = _parse_css_declarations(style_val, var_map)
        bg = _parse_single_color(decls.get("background-color", "") or decls.get("background", ""))
        fg = _parse_single_color(decls.get("color", ""))
        if bg is not None:
            declared_bgs.append(bg)
        if fg is not None and bg is not None:
            contrast_pairs.append((fg, bg, "inline", True))
        elif fg is not None and default_bg is not None:
            contrast_pairs.append((fg, default_bg, "inline-on-body", False))

    if default_bg is not None:
        for fg, sel in body_text_colors[:16]:
            is_root_text = any(
                tok in sel.split() or sel.startswith(tok)
                for tok in ("body", "html", "main", "article")
            ) and "." not in sel and ":" not in sel
            # If a nested/component selector has strong contrast against another declared
            # surface background in the same stylesheet, it belongs to that container rather
            # than `body` (e.g. dark CRT bezel or active inverted pill).
            if not is_root_text and declared_bgs:
                w_def = wcag_contrast_ratio(fg, default_bg)
                best_alt_bg = max(declared_bgs, key=lambda b: wcag_contrast_ratio(fg, b))
                if w_def < 3.0 and wcag_contrast_ratio(fg, best_alt_bg) >= 4.5:
                    contrast_pairs.append((fg, best_alt_bg, sel, False))
                    continue
            contrast_pairs.append((fg, default_bg, sel, is_root_text))
    if tw_info["active"]:
        for _fg, _bg, _ctx in tw_info["contrast_pairs"]:
            contrast_pairs.append((_fg, _bg, _ctx, True))

    if eff_kind == ArtifactKind.SVG:
        svg_bg: tuple[int, int, int] | None = default_bg
        m_bg = _SVG_BG_RECT_RE.search(no_script)
        if m_bg:
            bg_raw = (m_bg.group(1) or m_bg.group(2) or "").strip()
            svg_bg = _parse_single_color(bg_raw)
            if svg_bg is None and bg_raw.lower().startswith("url(#"):
                gid = bg_raw[5:].rstrip(")").strip()
                m_grad = re.search(
                    rf'<(?:linearGradient|radialGradient)\b[^>]*\bid\s*=\s*["\']{re.escape(gid)}["\'][^>]*>(.*?)</(?:linearGradient|radialGradient)>',
                    no_script,
                    re.I | re.S,
                )
                if m_grad:
                    m_stop = re.search(r'stop-color\s*[:=]\s*["\']?([^;"\'\s/>]+)', m_grad.group(1), re.I)
                    if m_stop:
                        svg_bg = _parse_single_color(m_stop.group(1))
        if svg_bg is not None:
            for fill_val in _SVG_TEXT_FILL_RE.findall(no_script):
                fg = _parse_single_color(fill_val)
                if fg is not None:
                    contrast_pairs.append((fg, svg_bg, "svg-text", True))

    wcag_ratios: list[float] = []
    apca_lcs: list[float] = []
    failing_pairs = 0
    explicit_failing_pairs = 0
    worst_pair_msg = ""
    worst_wcag = 21.0
    for fg, bg, ctx, is_explicit in contrast_pairs:
        w_ratio = wcag_contrast_ratio(fg, bg)
        lc = abs(apca_contrast_lc(fg, bg))
        wcag_ratios.append(w_ratio)
        apca_lcs.append(lc)
        is_primary = is_explicit and (ctx in ("inline", "svg-text") or any(t in ctx for t in ("body", "html", "main", "p")))
        if (w_ratio < 3.0 or lc < 35.0) or (is_primary and (w_ratio < 4.5 or lc < 45.0)):
            failing_pairs += 1
            if is_explicit:
                explicit_failing_pairs += 1
            if w_ratio < worst_wcag:
                worst_wcag = w_ratio
                worst_pair_msg = (
                    f"Unreadable contrast on {ctx}: {_rgb_to_hex(fg)} on {_rgb_to_hex(bg)} "
                    f"(WCAG {w_ratio:.2f}:1, APCA Lc={lc:.1f})."
                )

    if wcag_ratios:
        sorted_w = sorted(wcag_ratios)
        sorted_lc = sorted(apca_lcs)
        min_wcag = sorted_w[0]
        med_wcag = sorted_w[len(sorted_w) // 2]
        min_apca = sorted_lc[0]
        med_apca = sorted_lc[len(sorted_lc) // 2]
        apca_med_score = _clamp((med_apca - 20.0) / 65.0, 0.0, 1.0)
        apca_min_score = _clamp((min_apca - 15.0) / 55.0, 0.0, 1.0)
        wcag_score = _clamp((med_wcag - 1.5) / 7.5, 0.0, 1.0)
        contrast_score = _clamp(0.45 * apca_med_score + 0.35 * apca_min_score + 0.20 * wcag_score, 0.0, 1.0)
        if explicit_failing_pairs > 0:
            hard_fails.append("wcag_contrast_fail")
            contrast_score = min(contrast_score, 0.35)
            diagnostics.append(
                worst_pair_msg or f"{failing_pairs} foreground/background pairs fail WCAG/APCA legibility."
            )
    else:
        min_wcag = 0.0
        med_wcag = 0.0
        min_apca = 0.0
        med_apca = 0.0
        if eff_kind == ArtifactKind.SVG and len(all_colors) >= 2:
            lights = [rgb_to_oklch(*c)[0] for c in all_colors]
            l_span = max(lights) - min(lights)
            contrast_score = _clamp((l_span - 0.12) / 0.58, 0.15, 0.92)
        else:
            contrast_score = 0.52

    # 4. Typography hierarchy & CSS layout discipline
    font_sizes: list[float] = []
    heading_sizes: list[float] = []
    body_sizes: list[float] = []
    for m in _CSS_RULE_RE.finditer(css_text):
        sel = m.group(1).strip().lower()
        decls = _parse_css_declarations(m.group(2), var_map)
        fs_raw = decls.get("font-size")
        if fs_raw:
            px = _parse_font_size_px(fs_raw)
            if px is not None and 6.0 <= px <= 200.0:
                font_sizes.append(px)
                if re.search(r"\b(?:h1|h2|\.hero|\.title|\.headline|\.display)\b", sel):
                    heading_sizes.append(px)
                elif re.search(r"\b(?:body|html|p|\.body|\.copy)\b", sel):
                    body_sizes.append(px)
    for style_val in inline_styles:
        for m_fs in _FONT_SIZE_RE.finditer(style_val):
            px = _parse_font_size_px(m_fs.group(1))
            if px is not None and 6.0 <= px <= 200.0:
                font_sizes.append(px)
    for m_fs in re.finditer(r"font-size\s*=\s*['\"]([^'\"]+)['\"]", no_script, re.I):
        val = m_fs.group(1).strip()
        px = _parse_font_size_px(val if re.search(r"[a-z]", val, re.I) else val + "px")
        if px is not None and 6.0 <= px <= 200.0:
            font_sizes.append(px)

    if tw_info["active"]:
        font_sizes.extend(tw_info["font_sizes"])
        heading_sizes.extend(tw_info["heading_sizes"])
        body_sizes.extend(tw_info["body_sizes"])

    if heading_sizes and body_sizes:
        h1_body_ratio = max(heading_sizes) / max(10.0, min(body_sizes))
    elif len(font_sizes) >= 2:
        h1_body_ratio = max(font_sizes) / max(10.0, min(font_sizes))
    else:
        h1_body_ratio = 1.0

    font_families = _FONT_FAMILY_RE.findall(css_text + " " + " ".join(inline_styles))
    if tw_info["active"] and tw_info["has_font_family"] and not font_families:
        font_families = ["tailwind-system"]
    line_heights = [float(x) for x in _LINE_HEIGHT_RE.findall(css_text) if 0.8 <= float(x) <= 3.0]
    has_good_lh = any(1.35 <= lh <= 1.8 for lh in line_heights) or (
        tw_info["active"] and bool(tw_info["has_good_lh"])
    )

    if eff_kind == ArtifactKind.HTML_UI:
        scale_score = (
            _clamp((h1_body_ratio - 1.0) / 1.2, 0.0, 1.0)
            if h1_body_ratio >= 1.25
            else _clamp((h1_body_ratio - 1.0) * 1.4, 0.0, 0.45)
        )
        if h1_body_ratio < 1.25 and len(raw) >= 200:
            diagnostics.append(
                f"Weak typographic hierarchy (H1/body ratio={h1_body_ratio:.2f} < 1.25); establish clearer scale."
            )
        typo_score = _clamp(
            0.55 * scale_score
            + (0.20 if font_families else 0.0)
            + (0.15 if has_good_lh else 0.05)
            + (0.10 if token_count >= 3 else 0.0),
            0.0,
            1.0,
        )
    else:
        typo_score = _clamp(
            0.55 + 0.35 * min(1.0, (h1_body_ratio - 1.0) / 1.0) + (0.10 if font_families else 0.0),
            0.35,
            1.0,
        )

    # 5. Structure, Layer Depth, SVG Craft & Whitespace signals
    layout_hits = len(_LAYOUT_TOKENS_RE.findall(css_text + " " + " ".join(inline_styles)))
    if tw_info["active"]:
        layout_hits += int(tw_info["layout_hits"])
    svg_primitives = 0
    svg_g_depth = 0
    svg_g_count = 0
    svg_defs_count = 0
    svg_curves = 0
    has_valid_viewbox = False

    if eff_kind == ArtifactKind.SVG:
        m_vb = _SVG_VIEWBOX_RE.search(no_script)
        if m_vb:
            nums = re.findall(r"-?[0-9]+(?:\.[0-9]+)?", m_vb.group(1))
            if len(nums) == 4 and float(nums[2]) > 0.0 and float(nums[3]) > 0.0:
                has_valid_viewbox = True
        if not has_valid_viewbox:
            hard_fails.append("svg_empty_viewbox")
            diagnostics.append("Missing or degenerate SVG viewBox; specify positive 'minX minY width height'.")

        svg_primitives = len(_SVG_PRIMITIVE_RE.findall(no_script))
        svg_defs_count = len(_SVG_DEFS_ITEM_RE.findall(no_script))
        cur_depth = 0
        for m_g in _SVG_TAG_STREAM_RE.finditer(no_script):
            if m_g.group(1) == "/":
                cur_depth = max(0, cur_depth - 1)
            else:
                svg_g_count += 1
                cur_depth += 1
                if cur_depth > svg_g_depth:
                    svg_g_depth = cur_depth
        path_ds = re.findall(r"\bd\s*=\s*['\"]([^'\"]+)['\"]", no_script, re.I)
        svg_curves = sum(len(_SVG_CURVE_CMD_RE.findall(d)) for d in path_ds)

        if svg_primitives < 3:
            hard_fails.append("degenerate_stub")
            diagnostics.append(f"Degenerate SVG stub ({svg_primitives} primitives); add structured geometric layers.")

        prim_score = _clamp((svg_primitives - 2) / 16.0, 0.0, 1.0)
        depth_score = _clamp(
            0.35 * min(1.0, svg_g_count / 4.0)
            + 0.30 * min(1.0, svg_g_depth / 2.0)
            + 0.35 * min(1.0, svg_defs_count / 3.0),
            0.0,
            1.0,
        )
        curve_bonus = 0.12 if svg_curves >= 3 else 0.0
        layer_depth = _clamp(0.65 * depth_score + 0.35 * prim_score + curve_bonus, 0.0, 1.0)
        structural_clarity = _clamp(
            (0.45 if has_valid_viewbox else 0.05) + 0.30 * min(1.0, svg_g_count / 3.0) + 0.25 * prim_score,
            0.0,
            1.0,
        )
        whitespace_balance = _clamp(
            0.45 + 0.35 * min(1.0, svg_primitives / 14.0) + (0.15 if has_valid_viewbox else 0.0),
            0.15,
            0.92,
        )
        visual_symmetry = _clamp(
            0.45 + 0.30 * min(1.0, svg_g_count / 4.0) + (0.15 if svg_defs_count >= 1 else 0.0),
            0.15,
            0.90,
        )
        concrete_specificity = _clamp(
            0.30 + 0.40 * prim_score + 0.30 * min(1.0, (svg_defs_count + svg_curves) / 8.0),
            0.0,
            1.0,
        )
    else:
        semantic_tags = len(
            re.findall(r"<(?:header|nav|main|section|article|aside|footer|h1|h2|figure|button)\b", no_script, re.I)
        )
        if semantic_tags < 2 and len(raw) < 220:
            hard_fails.append("degenerate_stub")
            diagnostics.append("Degenerate HTML UI stub; add semantic sections, styling tokens, and real content.")
        structural_clarity = _clamp(
            0.35 * min(1.0, semantic_tags / 6.0)
            + 0.35 * min(1.0, layout_hits / 8.0)
            + 0.30 * min(1.0, token_count / 5.0),
            0.0,
            1.0,
        )
        has_elevation = bool(
            re.search(r"box-shadow|backdrop-filter|linear-gradient|radial-gradient|border-radius", css_text, re.I)
        ) or (tw_info["active"] and int(tw_info["elevation_hits"]) > 0)
        layer_depth = _clamp(
            0.40 * min(1.0, token_count / 6.0)
            + 0.35 * min(1.0, layout_hits / 10.0)
            + (0.25 if has_elevation else 0.0),
            0.0,
            1.0,
        )
        whitespace_balance = _clamp(
            0.35
            + 0.45 * min(1.0, layout_hits / 8.0)
            + (
                0.15
                if (
                    re.search(r"padding|gap|max-width", css_text, re.I)
                    or (tw_info["active"] and bool(tw_info["has_spacing"]))
                )
                else 0.0
            ),
            0.15,
            0.92,
        )
        visual_symmetry = _clamp(
            0.45
            + 0.35 * min(1.0, layout_hits / 8.0)
            + (
                0.12
                if (
                    "grid" in css_text.lower()
                    or "flex" in css_text.lower()
                    or (tw_info["active"] and bool(tw_info["has_grid_or_flex"]))
                )
                else 0.0
            ),
            0.20,
            0.90,
        )
        concrete_specificity = _clamp(
            0.35 + 0.35 * min(1.0, token_count / 6.0) + 0.30 * min(1.0, semantic_tags / 6.0),
            0.0,
            1.0,
        )

    # 6. Check visible text copy inside HTML/SVG for AI-slop
    visible_copy = _HTML_TAG_STRIP_RE.sub(" ", _STYLE_BLOCK_RE.sub(" ", no_script))
    visible_copy = re.sub(r"\s+", " ", visible_copy).strip()
    slop_hits, slop_weight = _scan_slop(visible_copy)
    anti_slop = _clamp(1.0 - 0.14 * slop_weight - (0.15 if pal_info["ai_purple_slop"] else 0.0), 0.0, 1.0)
    if slop_hits:
        diagnostics.append(f"Replace AI-slop UI copy: {', '.join(slop_hits[:4])}.")

    # 7. Compression / Wundt complexity on visual source
    zlib_ratio, _wundt_raw, comp_prog_score = _compute_compression_metrics(raw.encode("utf-8"))
    wundt_visual = _wundt_inverted_u(zlib_ratio, lo_opt=0.28, hi_opt=0.58, sigma=0.18)

    # 8. Optional real pixel screenshot analysis (PIL + numpy)
    img_metrics = _analyze_screenshot(screenshot_path) if screenshot_path else None
    if img_metrics is not None:
        ws_r = img_metrics["img_whitespace_ratio"]
        if ws_r > 0.97 or img_metrics["img_color_std"] < 3.5:
            hard_fails.append("blank_screenshot")
            diagnostics.append("Rendered screenshot appears nearly blank.")
            whitespace_balance = 0.08
            visual_symmetry = 0.08
            wundt_visual = 0.10
        else:
            img_ws_score = _wundt_inverted_u(ws_r, lo_opt=0.24, hi_opt=0.72, sigma=0.20)
            img_edge_score = _wundt_inverted_u(img_metrics["img_edge_density"], lo_opt=0.04, hi_opt=0.24, sigma=0.10)
            img_png_score = _wundt_inverted_u(img_metrics["img_png_ratio"], lo_opt=0.04, hi_opt=0.35, sigma=0.15)
            whitespace_balance = _clamp(0.35 * whitespace_balance + 0.65 * img_ws_score, 0.0, 1.0)
            visual_symmetry = _clamp(0.30 * visual_symmetry + 0.70 * img_metrics["img_quadrant_symmetry"], 0.0, 1.0)
            wundt_visual = _clamp(0.35 * wundt_visual + 0.40 * img_edge_score + 0.25 * img_png_score, 0.0, 1.0)

    conciseness = _clamp(0.85 if "degenerate_stub" not in hard_fails else 0.30, 0.0, 1.0)
    originality = _clamp(
        0.35 * anti_slop + 0.30 * color_harmony + 0.20 * layer_depth + 0.15 * wundt_visual,
        0.0,
        1.0,
    )

    channels: dict[str, float] = {
        "color_harmony": round(color_harmony, 4),
        "contrast": round(contrast_score, 4),
        "palette_restraint": round(palette_restraint, 4),
        "whitespace": round(whitespace_balance, 4),
        "typography": round(typo_score, 4),
        "symmetry": round(visual_symmetry, 4),
        "layer_depth": round(layer_depth, 4),
        "structural": round(structural_clarity, 4),
        "wundt": round(wundt_visual, 4),
        "anti_slop": round(anti_slop, 4),
        "originality": round(originality, 4),
    }

    fv = _empty_feature_vector()
    fv["anti_slop_clean"] = round(_to_signed_feature(anti_slop), 4)
    fv["wundt_complexity"] = round(_to_signed_feature(wundt_visual), 4)
    fv["compression_progress"] = round(_to_signed_feature(comp_prog_score), 4)
    fv["structural_clarity"] = round(_to_signed_feature(structural_clarity), 4)
    fv["concrete_specificity"] = round(_to_signed_feature(concrete_specificity), 4)
    fv["conciseness"] = round(_to_signed_feature(conciseness), 4)
    fv["color_harmony_oklch"] = round(_to_signed_feature(color_harmony), 4)
    fv["contrast_apca"] = round(_to_signed_feature(contrast_score), 4)
    fv["palette_restraint"] = round(_to_signed_feature(palette_restraint), 4)
    fv["whitespace_balance"] = round(_to_signed_feature(whitespace_balance), 4)
    fv["typographic_hierarchy"] = round(_to_signed_feature(typo_score), 4)
    fv["visual_symmetry"] = round(_to_signed_feature(visual_symmetry), 4)
    fv["layer_depth"] = round(_to_signed_feature(layer_depth), 4)
    fv["originality_signal"] = round(_to_signed_feature(originality), 4)

    overall = _gdpo_composite_score(channels, eff_kind, hard_fails)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    metrics: dict[str, float] = {
        "char_count": float(len(raw)),
        "color_count": float(len(all_colors)),
        "distinct_colors": float(pal_info["distinct_total"]),
        "distinct_hue_families": float(pal_info["distinct_chromatic"]),
        "neutral_ratio": round(float(pal_info["neutral_ratio"]), 4),
        "muddy_ratio": round(float(pal_info["muddy_ratio"]), 4),
        "css_token_count": float(token_count),
        "contrast_pair_count": float(len(contrast_pairs)),
        "failing_contrast_pairs": float(failing_pairs),
        "min_wcag_ratio": round(min_wcag, 4),
        "median_wcag_ratio": round(med_wcag, 4),
        "min_apca_lc": round(min_apca, 4),
        "median_apca_lc": round(med_apca, 4),
        "h1_body_ratio": round(h1_body_ratio, 4),
        "zlib_ratio": round(zlib_ratio, 4),
        "svg_primitives": float(svg_primitives),
        "svg_g_count": float(svg_g_count),
        "svg_g_depth": float(svg_g_depth),
        "svg_defs_count": float(svg_defs_count),
    }
    if img_metrics is not None:
        metrics.update(img_metrics)

    return AestheticReport(
        kind=eff_kind,
        overall_score=overall,
        channels=channels,
        feature_vector=fv,
        hard_fails=hard_fails,
        diagnostics=diagnostics,
        slop_hits=slop_hits,
        metrics=metrics,
        elapsed_ms=round(elapsed_ms, 3),
    )


# ---------------------------------------------------------------------------
# Layer 1D: Native 3D Artistic Oracle (Three.js / WebGL Scenes, <25ms CPU)
# ---------------------------------------------------------------------------

_3D_SPANISH_PROMPT_RE = re.compile(
    r"\b(?:crea|escena|dise[ñn]o|pagoda|gale[oó]n|planetario|isla|estanque|cascada|arrecife|"
    r"iluminaci[oó]n|atardecer|tormenta|escritorio|engranajes|c[uú]pula|c[aá]usticos|"
    r"controles|modos?|tiempo\s+real|autocontenido|santuario|puente|cerezos|lat[oó]n|cristal)\b",
    re.IGNORECASE,
)
_3D_ENGLISH_HUD_RE = re.compile(
    r"\b(?:Day|Sunset|Night|Storm|Lantern(?:\s+Night)?|Observatory|Studio|Exploded|Explode|"
    r"Floating\s+Pagoda|Galleon|Time\s+Speed|Speed|Lighting|Weather|Reset\s+View|Controls|"
    r"Camera|Auto\s*Rotate|Drag\s+to\s+orbit|Play|Pause)\b"
)
_3D_SPANISH_HUD_RE = re.compile(
    r"\b(?:D[ií]a|Atardecer|Noche|Tormenta|Estudio|Observatorio|Despiece|Velocidad|"
    r"Iluminaci[oó]n|Clima|C[aá]mara|Reiniciar|Centrar|Restablecer|Controles|Pausar|"
    r"Reanudar|Reproducir|Santuario|Pagoda|Gale[oó]n|Planetario|Orrery|Arrastra(?:r)?|"
    r"[ÓO]rbita|Orbitar|Vista|Modos?|Escena|Relojer[ií]a)\b",
    re.IGNORECASE,
)
_3D_TAG_STRIP_RE = re.compile(r"<[^>]+>")


def _scan_3d_static_signals(raw: str) -> dict[str, int]:
    """C-speed literal scanner for Three.js procedural craft & lighting signals (<1ms on 160 KB)."""
    c = raw.count
    low_btn = raw.lower().count("<button")
    return {
        "extrude": c("ExtrudeGeometry"),
        "tube": c("TubeGeometry"),
        "lathe": c("LatheGeometry"),
        "curve": c("CatmullRomCurve3") + c("CubicBezierCurve3") + c("QuadraticBezierCurve3") + c("SplineCurve"),
        "instanced": c("InstancedMesh"),
        "shader": c("ShaderMaterial") + c("onBeforeCompile"),
        "canvas_tex": c("CanvasTexture") + c("DataTexture"),
        "shape": c("ShapeGeometry") + c("THREE.Shape(") + c("new Shape("),
        "vertex_disp": c("setXYZ") + c("setAttribute") + c("computeVertexNormals") + c("BufferGeometry"),
        "ibl": c("PMREMGenerator") + c("RoomEnvironment") + c("scene.environment"),
        "aces": c("ACESFilmicToneMapping"),
        "shadows": c("shadowMap.enabled") + c("PCFSoftShadowMap") + c("PCFShadowMap"),
        "pbr_mat": c("MeshStandardMaterial") + c("MeshPhysicalMaterial"),
        "pbr_maps": (
            c("bumpMap") + c("normalMap") + c("roughnessMap") + c("metalnessMap")
            + c("clearcoat") + c("transmission") + c("emissiveMap")
        ),
        "lights": (
            c("DirectionalLight") + c("HemisphereLight") + c("PointLight")
            + c("SpotLight") + c("AmbientLight") + c("RectAreaLight")
        ),
        "orbit": c("OrbitControls"),
        "raf": c("requestAnimationFrame"),
        "box3": c("Box3") + c("setFromObject"),
        "fog_atmo": c("FogExp2") + c("THREE.Fog(") + c("new Fog(") + c("skyDome") + c("skyMesh") + c("BackSide"),
        "buttons": low_btn,
        "apex3d": c("__APEX_3D__"),
    }


def _analyze_3d_screenshot_bytes(screenshot_bytes: bytes | None) -> dict[str, float]:
    """Fast (<15ms CPU) luminance percentile, hero detail entropy, and sky gradient analyzer."""
    if not screenshot_bytes or not _HAS_PIL or not _HAS_NUMPY or Image is None or _np is None:
        return {}
    try:
        im = Image.open(io.BytesIO(screenshot_bytes)).convert("RGB")
        im_small = im.resize((360, 225), Image.Resampling.BILINEAR)
        arr = _np.asarray(im_small, dtype=_np.float32)
        luma = 0.2126 * arr[:, :, 0] + 0.7152 * arr[:, :, 1] + 0.0722 * arr[:, :, 2]
        p10, p50, p90, p95 = [float(x) for x in _np.percentile(luma, [10, 50, 90, 95])]
        rgb_std = float(arr.std())
        luma_span = max(0.0, p95 - p10)

        h, w = luma.shape
        core = luma[int(h * 0.16) : int(h * 0.84), int(w * 0.16) : int(w * 0.84)]
        gx = _np.abs(_np.diff(core, axis=1))
        gy = _np.abs(_np.diff(core, axis=0))
        hero_edge_density = float(((gx > 10.0).mean() + (gy > 10.0).mean()) * 0.5)

        hist, _ = _np.histogram(core, bins=16, range=(0.0, 256.0))
        probs = hist[hist > 0] / max(1.0, float(hist.sum()))
        hero_entropy = float(-(probs * _np.log2(probs)).sum()) / 4.0

        # Colorfulness / saturation richness in hero region (catches flat monochrome grey)
        core_rgb = arr[int(h * 0.16) : int(h * 0.84), int(w * 0.16) : int(w * 0.84)]
        chroma = _np.max(core_rgb, axis=2) - _np.min(core_rgb, axis=2)
        hero_chroma_p75 = float(_np.percentile(chroma, 75))

        # Top sky/backdrop band gradient & tonal depth
        top = luma[: max(4, int(h * 0.16)), :]
        top_grad = float(abs(float(top[0, :].mean()) - float(top[-1, :].mean())))
        top_std = float(top.std())

        return {
            "rgb_std": round(rgb_std, 2),
            "luma_p10": round(p10, 2),
            "luma_p50": round(p50, 2),
            "luma_p90": round(p90, 2),
            "luma_p95": round(p95, 2),
            "luma_span": round(luma_span, 2),
            "hero_edge_density": round(hero_edge_density, 4),
            "hero_entropy": round(hero_entropy, 4),
            "hero_chroma_p75": round(hero_chroma_p75, 2),
            "top_grad": round(top_grad, 2),
            "top_std": round(top_std, 2),
        }
    except Exception:
        return {}


def _extract_visible_hud_text(html_code: str) -> str:
    """Extract visible non-script/non-style HUD copy from a 3D HTML file."""
    no_scr = _SCRIPT_BLOCK_RE.sub(" ", html_code or "")
    no_sty = _STYLE_BLOCK_RE.sub(" ", no_scr)
    # Remove <title> and <head> metadata so only rendered HUD text is checked
    body_idx = no_sty.lower().find("<body")
    body_part = no_sty[body_idx:] if body_idx >= 0 else no_sty
    txt = _3D_TAG_STRIP_RE.sub(" ", body_part)
    return re.sub(r"\s+", " ", txt).strip()[:3000]


def evaluate_3d_scene_aesthetics(
    html_code: str,
    *,
    scene_telemetry: Mapping[str, Any] | None = None,
    screenshot_bytes: bytes | None = None,
    prompt: str = "",
) -> AestheticReport:
    """Fast (<25ms CPU) deterministic Layer-1 3D Artistic Oracle for Three.js / WebGL scenes.

    Analyzes the FULL Three.js source (never stripping <script>), live WebGL/Three.js scene
    telemetry, and rendered hero screenshot luminance/entropy statistics across 4 craft pillars:
      1. Geometric Craft & Non-Primitive Richness (34%)
      2. PBR Material & IBL Lighting Depth (28%)
      3. Composition, Framing & Atmospheric Depth (22%)
      4. Interactivity, Presets & Minimalist Editorial HUD (16%)
    """
    t0 = time.perf_counter()
    raw = _strip_outer_fence(html_code or "")
    tel = dict(scene_telemetry) if isinstance(scene_telemetry, Mapping) else {}

    if not raw or len(raw) < 80:
        elapsed = (time.perf_counter() - t0) * 1000.0
        fv = {k: -1.0 for k in FEATURE_NAMES}
        return AestheticReport(
            kind=ArtifactKind.SCENE_3D,
            overall_score=0.0,
            channels={
                "geometric_craft": 0.0,
                "lighting_pbr_ibl": 0.0,
                "composition_framing": 0.0,
                "interactivity_hud": 0.0,
            },
            feature_vector=fv,
            hard_fails=["empty_artifact"],
            diagnostics=["3D HTML artifact is empty or trivially short."],
            metrics={"craft_3d_100": 0.0, "score_10": 0.0},
            elapsed_ms=round(elapsed, 3),
            details={
                "craft_3d_100": 0.0,
                "score_10": 0.0,
                "hard_defects": ["EMPTY_ARTIFACT: 3D HTML artifact is empty or truncated."],
                "elevation_hints": ["Generate a complete Three.js r187 ESM HTML5 scene closing cleanly through </html>."],
            },
        )

    # 1. Static Three.js code signals (full HTML including <script>, single-pass <3ms)
    counts = _scan_3d_static_signals(raw)
    html_kb = len(raw.encode("utf-8", errors="ignore")) / 1024.0

    strict_curved_core = sum(
        1 for k in ("extrude", "tube", "lathe", "curve", "instanced", "shader", "shape") if counts[k] > 0
    )
    has_vertex_disp = counts["vertex_disp"] >= 3
    curved_builder_kinds = strict_curved_core + (1 if has_vertex_disp else 0)
    curved_builder_calls = sum(counts[k] for k in ("extrude", "tube", "lathe", "curve", "instanced", "shader", "shape"))

    # 2. Rendered pixel statistics (from screenshot_bytes or telemetry fallback)
    px = _analyze_3d_screenshot_bytes(screenshot_bytes)
    if not px:
        for k_px, k_tel in (
            ("luma_p10", "luma_p10"),
            ("luma_p50", "luma_p50"),
            ("luma_p90", "luma_p90"),
            ("luma_p95", "luma_p95"),
            ("rgb_std", "canvas_rgb_std"),
        ):
            if tel.get(k_tel) is not None:
                try:
                    px[k_px] = float(tel[k_tel])
                except (TypeError, ValueError):
                    pass
        if "luma_p90" in px and "luma_p10" in px and "luma_span" not in px:
            p95_est = px.get("luma_p95", px["luma_p90"])
            px["luma_span"] = max(0.0, p95_est - px["luma_p10"])

    # 3. Extract normalized telemetry fields (supports aliases across harness/judge/refiner)
    hook_captured = bool(tel.get("hook_captured"))
    has_mesh_tel = any(tel.get(k) is not None for k in ("webgl_mesh_count", "meshes"))
    has_tri_tel = any(tel.get(k) is not None for k in ("webgl_triangle_count", "triangles"))
    meshes = int(tel.get("webgl_mesh_count", tel.get("meshes", 0)) or 0)
    tris = int(tel.get("webgl_triangle_count", tel.get("triangles", 0)) or 0)
    tel_textures = int(tel.get("webgl_texture_count", tel.get("textures", 0)) or 0)
    tel_lights = int(tel.get("webgl_light_count", tel.get("lights", 0)) or 0)
    instanced_meshes = int(tel.get("instanced_mesh_count", 0) or 0)
    has_geom_tel = bool(hook_captured or (has_mesh_tel and meshes > 0) or (has_tri_tel and tris > 0))

    raw_js_errs = tel.get("js_errors", tel.get("js_error_count", 0))
    js_errors = len(raw_js_errs) if isinstance(raw_js_errs, (list, tuple)) else int(raw_js_errs or 0)
    raw_con_errs = tel.get("console_errors", 0)
    con_errors = len(raw_con_errs) if isinstance(raw_con_errs, (list, tuple)) else int(raw_con_errs or 0)
    total_runtime_errors = js_errors + con_errors
    canvas_dead = bool(tel.get("canvas_dead", tel.get("canvas_is_dead", False)))
    if px and px.get("rgb_std", 25.0) < 3.5:
        canvas_dead = True

    hard_fails: list[str] = []
    hard_defects: list[str] = []
    elevation_hints: list[str] = []

    if canvas_dead:
        hard_fails.append("dead_webgl_canvas")
        hard_defects.append("DEAD_WEBGL_CANVAS: WebGL viewport rendered blank/uniform with near-zero pixel variance.")
        elevation_hints.append(
            "Verify Three.js r187 importmap URLs, WebGLRenderer sizing, non-zero camera distance, and RoomEnvironment IBL."
        )
    if total_runtime_errors > 0:
        hard_fails.append("js_runtime_error_3d")
        hard_defects.append(f"JS_RUNTIME_ERROR: {total_runtime_errors} runtime/console error(s) during WebGL render.")
        elevation_hints.append("Fix all JS/Three.js console/page errors so the scene boots cleanly with 0 errors.")

    # -----------------------------------------------------------------------
    # Pillar 1: Geometric Craft & Non-Primitive Richness (34%)
    # -----------------------------------------------------------------------
    s_builders = _clamp((strict_curved_core + (0.6 if has_vertex_disp else 0.0)) / 6.2, 0.0, 0.96)
    if curved_builder_calls >= 14:
        s_builders = min(1.0, s_builders + 0.05)
    s_tex_geo = _clamp(max(tel_textures, counts["canvas_tex"]) / 6.0, 0.0, 1.0)
    s_code_rich = _clamp((html_kb - 6.0) / 48.0, 0.0, 1.0)

    if has_geom_tel:
        if meshes < 12:
            s_mesh = _clamp(meshes / 48.0, 0.0, 0.25)
        elif meshes < 220:
            s_mesh = _clamp(0.25 + 0.63 * ((meshes - 12.0) / 208.0), 0.25, 0.88)
        else:
            s_mesh = _clamp(0.88 + 0.12 * min(1.0, (meshes - 220.0) / 900.0), 0.88, 1.0)
        if tris <= 0:
            s_tris = 0.0
        elif tris < 5000:
            s_tris = _clamp((tris / 5000.0) * 0.25, 0.0, 0.25)
        else:
            # Log-scale from 5,000 -> 260,000 triangles
            s_tris = _clamp(
                0.35 + 0.65 * (math.log10(tris) - math.log10(5000.0)) / (math.log10(260000.0) - math.log10(5000.0)),
                0.0,
                1.0,
            )
        inst_bonus = 0.04 if (instanced_meshes > 0 or counts["instanced"] > 0) else 0.0
        geom_score = _clamp(0.42 * s_builders + 0.24 * s_mesh + 0.24 * s_tris + 0.10 * s_tex_geo + inst_bonus, 0.0, 1.0)
    else:
        geom_score = _clamp(0.56 * s_builders + 0.20 * s_tex_geo + 0.24 * s_code_rich, 0.0, 1.0)

    severe_primitive_slop = bool(
        (has_geom_tel and (meshes < 25 or tris < 5000))
        or (not has_geom_tel and strict_curved_core == 0 and html_kb < 9.0)
    )
    moderate_primitive_slop = bool(not severe_primitive_slop and strict_curved_core == 0)

    if severe_primitive_slop:
        hard_fails.append("primitive_slop_3d")
        hard_defects.append(
            f"PRIMITIVE_SLOP: Severe toy/box placeholder geometry (meshes={meshes}, tris={tris}, "
            f"curved_builders={strict_curved_core}, size={html_kb:.1f}KB)."
        )
        elevation_hints.append(
            "Replace bare Box/Sphere/Cone primitives with >=40 articulated sub-meshes (>=15,000 triangles) using "
            "ExtrudeGeometry, TubeGeometry/CatmullRomCurve3, LatheGeometry, InstancedMesh, and custom displaced BufferGeometry."
        )
        geom_score = min(geom_score, 0.16)
    elif moderate_primitive_slop:
        hard_defects.append(
            f"PRIMITIVE_SLOP: Zero curved/procedural Three.js builders (Extrude/Tube/Lathe/Curve/InstancedMesh/ShaderMaterial=0; "
            f"meshes={meshes}, tris={tris})."
        )
        elevation_hints.append(
            "Upgrade primitive boxes/cones/spheres into curved procedural assemblies using ExtrudeGeometry, "
            "CatmullRomCurve3+TubeGeometry, LatheGeometry, InstancedMesh foliage/details, and custom GLSL ShaderMaterial."
        )
        geom_score = min(geom_score, 0.48)

    # -----------------------------------------------------------------------
    # Pillar 2: PBR Material & IBL Lighting Depth (28%)
    # -----------------------------------------------------------------------
    if hook_captured and ("has_ibl" in tel or "has_env_ibl" in tel):
        has_ibl = bool(tel.get("has_ibl", tel.get("has_env_ibl", False)))
    else:
        has_ibl = bool(tel.get("has_ibl", tel.get("has_env_ibl", False)) or counts["ibl"] > 0)

    tone_mapping_val = tel.get("tone_mapping")
    has_aces = bool(counts["aces"] > 0 or (tone_mapping_val is not None and int(tone_mapping_val) == 4))

    if hook_captured and ("has_shadows" in tel or "shadow_map_enabled" in tel):
        has_shadows = bool(tel.get("has_shadows", tel.get("shadow_map_enabled", False)))
    else:
        has_shadows = bool(tel.get("has_shadows", tel.get("shadow_map_enabled", False)) or counts["shadows"] > 0)

    eff_lights = max(tel_lights, counts["lights"])
    eff_tex = max(tel_textures, counts["canvas_tex"])
    s_ibl = 1.0 if has_ibl else 0.0
    s_aces = 1.0 if has_aces else 0.25
    s_shad = 1.0 if has_shadows else 0.20
    s_pbr_tex = _clamp((min(eff_tex, 6) / 4.0) * 0.65 + (0.20 if counts["pbr_mat"] > 0 else 0.0) + (0.15 if counts["pbr_maps"] >= 2 else 0.0), 0.0, 1.0)
    s_lights = _clamp(eff_lights / 3.0, 0.0, 1.0)

    # Exposure & tonal range from rendered screenshot pixels
    crushed_darks = False
    washed_out = False
    s_exposure = 0.72
    if "luma_p90" in px:
        p10 = px.get("luma_p10", 15.0)
        p90 = px["luma_p90"]
        luma_span = px.get("luma_span", max(0.0, p90 - p10))
        if p90 < 65.0:
            crushed_darks = True
            s_exposure = _clamp(p90 / 120.0, 0.05, 0.35)
        elif luma_span < 42.0:
            washed_out = True
            s_exposure = _clamp(luma_span / 90.0, 0.15, 0.45)
        else:
            s_hi = _clamp((p90 - 70.0) / 70.0, 0.25, 1.0)
            s_sp = _clamp((luma_span - 45.0) / 75.0, 0.25, 1.0)
            s_exposure = _clamp(0.50 * s_hi + 0.50 * s_sp, 0.0, 1.0)

    lighting_score = _clamp(
        0.30 * s_ibl + 0.14 * s_aces + 0.12 * s_shad + 0.18 * s_pbr_tex + 0.08 * s_lights + 0.18 * s_exposure,
        0.0,
        1.0,
    )

    if not has_ibl:
        hard_fails.append("no_ibl_3d")
        hard_defects.append("NO_IBL: Missing PMREMGenerator / RoomEnvironment scene.environment IBL reflections.")
        elevation_hints.append(
            "Initialize THREE.PMREMGenerator + RoomEnvironment (`scene.environment = pmrem.fromScene(new RoomEnvironment(), 0.04).texture`) "
            "so metals, water, glass, and lacquer reflect realistic studio/sky lighting instead of black."
        )
    if crushed_darks:
        hard_fails.append("crushed_darks_3d")
        hard_defects.append(
            f"CRUSHED_DARKS: Rendered frame is severely underexposed/crushed black (luma p90={px.get('luma_p90', 0):.1f}/255, "
            f"p50={px.get('luma_p50', 0):.1f})."
        )
        elevation_hints.append(
            "Fix crushed dark exposure: add RoomEnvironment PMREM IBL, raise HemisphereLight + DirectionalLight key/rim intensities "
            "for physical lighting (r187 decay=2), and tune ACESFilmic toneMappingExposure (~1.1–1.35)."
        )
        lighting_score = min(lighting_score, 0.40)
    elif washed_out:
        hard_fails.append("washed_out_3d")
        hard_defects.append(
            f"WASHED_OUT: Rendered frame has flat, low tonal contrast (luma span={px.get('luma_span', 0):.1f}/255)."
        )
        elevation_hints.append(
            "Increase directional key-to-fill lighting contrast, shadow depth (PCFSoftShadowMap), and darker grounding/plinth values."
        )
    if eff_tex < 2:
        elevation_hints.append(
            "Add 3+ procedural 256–512px CanvasTexture PBR maps (map + bumpMap + roughnessMap) for wood grain, stone, roof tiles, brass, or canvas."
        )

    # -----------------------------------------------------------------------
    # Pillar 3: Composition, Framing & Atmospheric Depth (22%)
    # -----------------------------------------------------------------------
    raw_clipped = tel.get("hero_clipped")
    hero_clipped = bool(raw_clipped) if raw_clipped is not None else False
    raw_fill = tel.get("hero_fill_ratio")
    hero_fill: float | None = None
    if raw_fill is not None:
        try:
            hero_fill = float(raw_fill)
        except (TypeError, ValueError):
            hero_fill = None

    if hero_clipped:
        s_framing = 0.20
        hard_fails.append("hero_clipped_3d")
        ndc = tel.get("ndc_bounds") or tel.get("hero_ndc_bounds") or {}
        hard_defects.append(
            f"HERO_CLIPPED: Hero 3D bounding box extends outside viewport frustum (ndc={ndc})."
        )
        elevation_hints.append(
            "Auto-frame heroGroup via exact 8-corner Box3 NDC projection so entire hero + plinth/finials stays inside "
            "NDC [-0.86, +0.86] with 10–15% clean breathing margin."
        )
    elif hero_fill is not None:
        if 0.32 <= hero_fill <= 0.86:
            s_framing = 1.0
        elif hero_fill < 0.32:
            s_framing = _clamp(0.25 + 0.75 * (hero_fill / 0.32), 0.15, 0.95)
            elevation_hints.append(f"Hero occupies only {hero_fill*100:.0f}% of frame area — pull camera closer for 45–75% hero presence.")
        else:
            s_framing = _clamp(1.0 - (hero_fill - 0.86) * 4.0, 0.30, 0.95)
            elevation_hints.append("Hero nearly fills edge-to-edge — back camera slightly for 10–14% breathing room.")
    else:
        s_framing = 0.82 if counts["box3"] > 0 else 0.55

    # Visual edge/detail entropy in hero region
    if "hero_edge_density" in px:
        edge_d = px["hero_edge_density"]
        ent = px.get("hero_entropy", 0.5)
        s_edge = _clamp((edge_d - 0.015) / 0.105, 0.0, 1.0)
        s_ent = _clamp((ent - 0.30) / 0.42, 0.0, 1.0)
        s_detail_px = 0.62 * s_edge + 0.38 * s_ent
    else:
        s_detail_px = _clamp(0.45 * s_builders + 0.55 * s_code_rich, 0.0, 1.0)

    # Sky / background depth gradient & atmosphere
    has_atmo_code = bool(counts["shader"] > 0 or counts["fog_atmo"] > 0)
    if "top_grad" in px:
        tg = px["top_grad"]
        ts = px.get("top_std", 0.0)
        if tg >= 12.0 or (has_atmo_code and ts >= 14.0):
            s_atmo = 1.0
        elif tg >= 4.0 or ts >= 18.0:
            s_atmo = 0.78
        elif has_atmo_code:
            s_atmo = 0.65
        else:
            s_atmo = 0.25
            elevation_hints.append(
                "Replace flat solid-color background with a custom GLSL gradient sky dome / atmospheric depth fog and horizon lighting."
            )
    else:
        s_atmo = 0.90 if counts["shader"] > 0 else (0.65 if counts["fog_atmo"] > 0 else 0.30)

    comp_score = _clamp(0.42 * s_framing + 0.38 * s_detail_px + 0.20 * s_atmo, 0.0, 1.0)

    # -----------------------------------------------------------------------
    # Pillar 4: Interactivity, Presets & Minimalist Editorial HUD (16%)
    # -----------------------------------------------------------------------
    has_orbit = bool(counts["orbit"] > 0 or float(tel.get("orbit_delta", 0.0) or 0.0) >= 0.005)
    has_raf = bool(counts["raf"] > 0)
    fps_val = int(tel.get("fps", 0) or 0)
    s_motion = (0.55 if has_orbit else 0.10) + (0.45 if (has_raf and (fps_val == 0 or fps_val >= 18)) else 0.10)

    raw_preset_delta = tel.get("preset_visual_delta", tel.get("preset_delta"))
    if raw_preset_delta is not None:
        try:
            pd = float(raw_preset_delta)
        except (TypeError, ValueError):
            pd = 0.0
        if pd >= 0.012:
            s_preset = 1.0
        elif pd > 0.001:
            s_preset = 0.72
        else:
            s_preset = 0.25
            elevation_hints.append("Ensure lighting/weather/view preset buttons visibly transform lighting, sky, and camera/mode state.")
    else:
        n_btns = counts["buttons"]
        s_preset = 0.92 if n_btns >= 3 else (0.70 if n_btns >= 1 else 0.25)

    # HUD viewport openness (ideal hud_coverage <= 0.16 -> >=84% open viewport)
    raw_hud_cov = tel.get("hud_coverage_ratio", tel.get("hud_coverage"))
    hud_cov: float | None = None
    if raw_hud_cov is not None:
        try:
            hud_cov = float(raw_hud_cov)
        except (TypeError, ValueError):
            hud_cov = None

    if hud_cov is not None:
        if hud_cov <= 0.06:
            s_hud_open = 1.0
        elif hud_cov <= 0.16:
            s_hud_open = _clamp(1.0 - (hud_cov - 0.06) * 0.8, 0.90, 1.0)
        elif hud_cov <= 0.24:
            s_hud_open = _clamp(0.90 - (hud_cov - 0.16) * 6.5, 0.35, 0.90)
            elevation_hints.append(
                f"Trim HUD coverage from {hud_cov*100:.1f}% down to <=12% so >=88% of the 3D viewport remains unobstructed."
            )
        else:
            s_hud_open = 0.15
            hard_fails.append("hud_clutter_3d")
            hard_defects.append(
                f"HUD_CLUTTER: Oversized HUD covers {hud_cov*100:.1f}% of the 3D viewport (must be <=16%, target <=12%)."
            )
            elevation_hints.append(
                "Remove full-width header/footer bars or wide sidebars; use a minimalist floating corner title + compact preset pills (<=12% area)."
            )
    else:
        # Static heuristic for giant opaque sidebars in 3D CSS
        has_wide_sidebar = bool(re.search(r"#?(?:left|right)?(?:panel|sidebar)\s*\{[^}]{0,300}width\s*:\s*(?:2[6-9]\d|[3-9]\d\d)px", raw, re.I))
        s_hud_open = 0.45 if has_wide_sidebar else 0.90

    # APCA contrast & DOM overlaps
    raw_mean_lc = tel.get("dom_mean_apca_lc", tel.get("min_apca_lc"))
    apca_fails = int(tel.get("dom_apca_failures", 0) or 0)
    dom_overlaps = int(tel.get("dom_overlaps", 0) or 0)
    if raw_mean_lc is not None:
        try:
            lc_val = float(raw_mean_lc)
        except (TypeError, ValueError):
            lc_val = 65.0
        s_apca = _clamp((lc_val - 28.0) / 30.0, 0.2, 1.0)
        if apca_fails >= 3:
            s_apca = max(0.25, s_apca - 0.25)
    else:
        s_apca = 0.85

    # Spanish prompt language fidelity
    vis_blob = str(tel.get("visible_text_blob") or "") or _extract_visible_hud_text(raw)
    spanish_prompt = bool(_3D_SPANISH_PROMPT_RE.search(prompt or ""))
    lang_mismatch = False
    if tel.get("spanish_ok") is False:
        lang_mismatch = True
    elif spanish_prompt and vis_blob:
        en_hits = len(_3D_ENGLISH_HUD_RE.findall(vis_blob))
        es_hits = len(_3D_SPANISH_HUD_RE.findall(vis_blob))
        if en_hits >= 2 and en_hits > es_hits:
            lang_mismatch = True

    if lang_mismatch:
        hard_fails.append("language_mismatch_3d")
        hard_defects.append(
            "LANGUAGE_MISMATCH: Spanish 3D prompt rendered with English HUD controls/labels."
        )
        elevation_hints.append(
            "Translate 100% of visible 3D HUD titles, presets, sliders, and hints into natural Spanish matching the user prompt."
        )

    s_lang = 0.15 if lang_mismatch else 1.0
    overlap_pen = min(0.45, dom_overlaps * 0.18)
    hud_score = _clamp(
        0.26 * s_motion + 0.22 * s_preset + 0.22 * s_hud_open + 0.15 * s_apca + 0.15 * s_lang - overlap_pen,
        0.0,
        1.0,
    )

    # -----------------------------------------------------------------------
    # Composite 3D Craft Index (0..100) & Score (0..10)
    # -----------------------------------------------------------------------
    raw_100 = 97.5 * (
        0.34 * geom_score
        + 0.28 * lighting_score
        + 0.22 * comp_score
        + 0.16 * hud_score
    )
    score_100 = raw_100
    cap_100 = 98.5

    if canvas_dead:
        score_100 -= 35.0
        cap_100 = min(cap_100, 18.0)
    if total_runtime_errors > 0:
        score_100 -= min(24.0, total_runtime_errors * 12.0)
        cap_100 = min(cap_100, 55.0)
    if severe_primitive_slop:
        score_100 -= 8.0
        cap_100 = min(cap_100, 34.0)
    elif moderate_primitive_slop:
        score_100 -= 1.0
        cap_100 = min(cap_100, 72.0)
    if not has_ibl:
        score_100 -= 1.0
        cap_100 = min(cap_100, 76.0)
    if hero_clipped:
        score_100 -= 1.0
        cap_100 = min(cap_100, 74.0)
    if crushed_darks:
        score_100 -= 2.0
        cap_100 = min(cap_100, 62.0)
    elif washed_out:
        score_100 -= 2.0
        cap_100 = min(cap_100, 74.0)
    if "hud_clutter_3d" in hard_fails:
        score_100 -= 2.0
        cap_100 = min(cap_100, 78.0)
    if lang_mismatch:
        score_100 -= 4.0
        cap_100 = min(cap_100, 72.0)

    craft_3d_100 = round(_clamp(min(score_100, cap_100), 0.0, 100.0), 2)
    score_10 = round(craft_3d_100 / 10.0, 3)

    channels = {
        "geometric_craft": round(geom_score, 4),
        "lighting_pbr_ibl": round(lighting_score, 4),
        "composition_framing": round(comp_score, 4),
        "interactivity_hud": round(hud_score, 4),
    }

    # Map cleanly into canonical 16-D signed feature vector for Layer-4 PersonalTasteOracle ("3d_museum_craft")
    fv = _empty_feature_vector()
    fv["anti_slop_clean"] = _to_signed_feature(0.10 if severe_primitive_slop else (0.45 if moderate_primitive_slop else 0.95))
    fv["layer_depth"] = _to_signed_feature(0.55 * geom_score + 0.45 * lighting_score)
    fv["structural_clarity"] = _to_signed_feature(0.60 * geom_score + 0.40 * comp_score)
    fv["color_harmony_oklch"] = _to_signed_feature(0.55 * lighting_score + 0.45 * s_atmo)
    fv["contrast_apca"] = _to_signed_feature(0.50 * s_exposure + 0.50 * s_apca)
    fv["whitespace_balance"] = _to_signed_feature(0.55 * s_framing + 0.45 * s_hud_open)
    fv["wundt_complexity"] = _to_signed_feature(0.50 * s_detail_px + 0.50 * s_builders)
    fv["originality_signal"] = _to_signed_feature(0.60 * s_builders + 0.40 * s_atmo)
    fv["concrete_specificity"] = _to_signed_feature(0.50 * s_pbr_tex + 0.50 * s_preset)
    fv["visual_symmetry"] = _to_signed_feature(s_framing)
    fv["typographic_hierarchy"] = _to_signed_feature(0.50 * s_apca + 0.50 * s_lang)
    fv["palette_restraint"] = _to_signed_feature(s_hud_open)

    metrics: dict[str, float] = {
        "craft_3d_100": craft_3d_100,
        "score_10": score_10,
        "html_kb": round(html_kb, 2),
        "curved_builder_kinds": float(curved_builder_kinds),
        "strict_curved_core": float(strict_curved_core),
        "curved_builder_calls": float(curved_builder_calls),
        "canvas_texture_calls": float(counts["canvas_tex"]),
        "webgl_mesh_count": float(meshes),
        "webgl_triangle_count": float(tris),
        "webgl_texture_count": float(eff_tex),
        "webgl_light_count": float(eff_lights),
        "has_ibl": 1.0 if has_ibl else 0.0,
        "has_aces": 1.0 if has_aces else 0.0,
        "has_shadows": 1.0 if has_shadows else 0.0,
        "hero_clipped": 1.0 if hero_clipped else 0.0,
        "hero_fill_ratio": float(hero_fill) if hero_fill is not None else -1.0,
        "hud_coverage_ratio": float(hud_cov) if hud_cov is not None else -1.0,
        "js_errors": float(total_runtime_errors),
    }
    for pk, pv in px.items():
        metrics[pk] = float(pv)

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return AestheticReport(
        kind=ArtifactKind.SCENE_3D,
        overall_score=score_10,
        channels=channels,
        feature_vector=fv,
        hard_fails=hard_fails,
        diagnostics=elevation_hints,
        slop_hits=[d for d in hard_defects if d.startswith("PRIMITIVE_SLOP")],
        metrics=metrics,
        elapsed_ms=elapsed_ms,
        details={
            "craft_3d_100": craft_3d_100,
            "score_10": score_10,
            "hard_defects": hard_defects,
            "elevation_hints": elevation_hints,
            "subscores": channels,
            "static_signals": counts,
            "pixel_stats": px,
            "telemetry_used": bool(tel),
            "hook_captured": hook_captured,
        },
    )


# ---------------------------------------------------------------------------
# GDPO Per-Channel Normalized Composite Scoring
# ---------------------------------------------------------------------------

_GDPO_SPECS: dict[ArtifactKind, dict[str, tuple[float, float, float]]] = {
    ArtifactKind.PROSE: {
        "anti_slop": (0.65, 0.22, 0.22),
        "lexical": (0.62, 0.18, 0.14),
        "cadence": (0.58, 0.20, 0.15),
        "wundt": (0.65, 0.20, 0.10),
        "compression_progress": (0.62, 0.18, 0.08),
        "structural": (0.65, 0.18, 0.07),
        "specificity": (0.58, 0.20, 0.10),
        "conciseness": (0.68, 0.20, 0.07),
        "originality": (0.60, 0.20, 0.07),
    },
    ArtifactKind.ARCHITECTURE: {
        "anti_slop": (0.68, 0.20, 0.16),
        "structural": (0.62, 0.20, 0.20),
        "specificity": (0.60, 0.20, 0.22),
        "conciseness": (0.65, 0.20, 0.12),
        "lexical": (0.60, 0.18, 0.07),
        "cadence": (0.55, 0.20, 0.05),
        "wundt": (0.65, 0.20, 0.06),
        "compression_progress": (0.62, 0.18, 0.06),
        "originality": (0.58, 0.20, 0.06),
    },
    ArtifactKind.HTML_UI: {
        "contrast": (0.62, 0.22, 0.20),
        "color_harmony": (0.62, 0.20, 0.13),
        "palette_restraint": (0.65, 0.22, 0.10),
        "typography": (0.58, 0.22, 0.13),
        "whitespace": (0.60, 0.20, 0.11),
        "structural": (0.58, 0.22, 0.11),
        "layer_depth": (0.55, 0.22, 0.07),
        "symmetry": (0.58, 0.20, 0.05),
        "wundt": (0.62, 0.20, 0.05),
        "anti_slop": (0.68, 0.20, 0.05),
    },
    ArtifactKind.SVG: {
        "layer_depth": (0.52, 0.24, 0.18),
        "structural": (0.58, 0.24, 0.17),
        "color_harmony": (0.62, 0.20, 0.14),
        "contrast": (0.60, 0.22, 0.13),
        "palette_restraint": (0.65, 0.22, 0.10),
        "whitespace": (0.58, 0.20, 0.08),
        "symmetry": (0.56, 0.20, 0.08),
        "wundt": (0.60, 0.20, 0.07),
        "anti_slop": (0.70, 0.20, 0.05),
    },
    ArtifactKind.SCENE_3D: {
        "geometric_craft": (0.62, 0.22, 0.34),
        "lighting_pbr_ibl": (0.62, 0.22, 0.28),
        "composition_framing": (0.62, 0.22, 0.22),
        "interactivity_hud": (0.65, 0.20, 0.16),
    },
}

_HARD_FAIL_PENALTIES: dict[str, tuple[float, float]] = {
    "empty_artifact": (10.0, 0.0),
    "degenerate_stub": (3.5, 4.0),
    "svg_empty_viewbox": (2.2, 5.2),
    "wcag_contrast_fail": (1.8, 6.0),
    "blank_screenshot": (4.0, 3.0),
    "length_bloat": (1.2, 7.5),
    "excessive_ai_slop": (2.0, 5.0),
    "dead_webgl_canvas": (5.5, 1.8),
    "js_runtime_error_3d": (2.5, 5.5),
    "primitive_slop_3d": (2.8, 3.8),
    "no_ibl_3d": (0.9, 7.8),
    "hero_clipped_3d": (1.0, 7.6),
    "crushed_darks_3d": (1.2, 6.5),
    "washed_out_3d": (0.8, 7.6),
    "hud_clutter_3d": (0.8, 8.0),
    "language_mismatch_3d": (1.2, 7.4),
}


def _gdpo_composite_score(
    channels: Mapping[str, float],
    kind: ArtifactKind,
    hard_fails: Sequence[str],
) -> float:
    """Compute GDPO per-channel normalized composite score in [0.0, 10.0].

    Each channel is standardized independently around its domain anchor (mu_k, sigma_k)
    into a bounded advantage z_k so no single scale/variance channel dominates, then
    blended with a soft-min bottleneck guard to prevent Goodharting one dimension
    while collapsing another.
    """
    spec = _GDPO_SPECS.get(kind, _GDPO_SPECS[ArtifactKind.PROSE])
    weighted_z = 0.0
    weighted_raw = 0.0
    total_w = 0.0
    active_vals: list[float] = []

    for ch_name, (mu, sigma, weight) in spec.items():
        if ch_name not in channels:
            continue
        val = _clamp(float(channels[ch_name]), 0.0, 1.0)
        z = _clamp((val - mu) / max(1e-4, sigma), -2.5, 2.5)
        weighted_z += weight * z
        weighted_raw += weight * val
        total_w += weight
        active_vals.append(val)

    if total_w <= 1e-9:
        return 0.0

    mean_z = weighted_z / total_w
    mean_raw = weighted_raw / total_w
    gdpo_10 = 10.0 * _sigmoid(0.45 + 0.95 * mean_z)
    raw_10 = 10.0 * mean_raw
    min_ch = min(active_vals)
    bottleneck = max(0.0, 0.35 - min_ch) * 3.0
    score = 0.55 * gdpo_10 + 0.45 * raw_10 - bottleneck

    cap = 10.0
    for hf in hard_fails:
        pen, hf_cap = _HARD_FAIL_PENALTIES.get(hf, (1.0, 7.0))
        score -= pen
        if hf_cap < cap:
            cap = hf_cap

    return round(_clamp(min(score, cap), 0.0, 10.0), 3)


def extract_feature_vector(
    content: str,
    *,
    kind: ArtifactKind = ArtifactKind.AUTO,
    reference_len: int | None = None,
    screenshot_path: str | None = None,
    token_logprobs: Sequence[float] | None = None,
) -> dict[str, float]:
    """Extract the canonical 16-D signed feature vector in [-1, 1] for an artifact."""
    return score_artifact(
        content,
        kind=kind,
        reference_len=reference_len,
        screenshot_path=screenshot_path,
        token_logprobs=token_logprobs,
    ).feature_vector


def score_artifact(
    content: str,
    *,
    kind: ArtifactKind = ArtifactKind.AUTO,
    reference_len: int | None = None,
    screenshot_path: str | None = None,
    taste_profile: PersonalTasteOracle | None = None,
    token_logprobs: Sequence[float] | None = None,
    use_taste_prior: bool = False,
    scene_telemetry: Mapping[str, Any] | None = None,
    screenshot_bytes: bytes | None = None,
    prompt: str = "",
) -> AestheticReport:
    """Unified Layer-1 + Layer-4 aesthetic scoring entry point.

    Runs deterministic Layer-1 evaluation with GDPO per-channel normalization, and
    optionally blends Layer-4 taste_profile when taste_profile.num_pairs >= 5
    (or immediately when use_taste_prior=True).
    """
    t0 = time.perf_counter()
    eff_kind = detect_artifact_kind(content) if kind == ArtifactKind.AUTO else kind

    if eff_kind == ArtifactKind.SCENE_3D:
        eff_bytes = screenshot_bytes
        if eff_bytes is None and screenshot_path:
            try:
                eff_bytes = Path(screenshot_path).read_bytes()
            except OSError:
                eff_bytes = None
        report = evaluate_3d_scene_aesthetics(
            content,
            scene_telemetry=scene_telemetry,
            screenshot_bytes=eff_bytes,
            prompt=prompt,
        )
    elif eff_kind in (ArtifactKind.HTML_UI, ArtifactKind.SVG):
        report = evaluate_visual_code_aesthetics(
            content,
            kind=eff_kind,
            screenshot_path=screenshot_path,
        )
    else:
        report = evaluate_prose_aesthetics(
            content,
            reference_len=reference_len,
            token_logprobs=token_logprobs,
            kind=eff_kind,
        )

    if taste_profile is not None:
        raw_u = taste_profile.score_features(report.feature_vector)
        w_norm = math.sqrt(sum(v * v for v in taste_profile.weights.values()))
        temp = max(1.0, 0.45 * w_norm)
        taste_10 = round(10.0 * _sigmoid(raw_u / temp), 3)
        report.metrics["taste_raw_score"] = round(raw_u, 4)
        report.metrics["taste_score_10"] = taste_10
        report.metrics["taste_num_pairs"] = float(taste_profile.num_pairs)

        if taste_profile.num_pairs >= 5 or use_taste_prior:
            alpha = (
                min(0.35, 0.15 + 0.01 * taste_profile.num_pairs)
                if taste_profile.num_pairs >= 5
                else 0.20
            )
            blended = (1.0 - alpha) * report.overall_score + alpha * taste_10
            cap = 10.0
            for hf in report.hard_fails:
                cap = min(cap, _HARD_FAIL_PENALTIES.get(hf, (1.0, 7.0))[1])
            report.overall_score = round(_clamp(min(blended, cap), 0.0, 10.0), 3)
            report.metrics["taste_blend_alpha"] = round(alpha, 4)

    report.elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
    return report


# ---------------------------------------------------------------------------
# Layer 2: AesCode Visual Graph Rubrics (12-Item Binary YES/NO Checklists)
# ---------------------------------------------------------------------------

def _infer_kind_from_prompt(prompt: str) -> ArtifactKind:
    low = (prompt or "").lower()
    if any(
        k in low
        for k in (
            "three.js",
            "threejs",
            "webgl",
            "escena 3d",
            "3d scene",
            "diorama",
            "orrery",
            "orbitcontrols",
        )
    ) or re.search(r"\b3d\b", low):
        return ArtifactKind.SCENE_3D
    if any(k in low for k in ("svg", "vector", "icon", "illustration", "logo", "badge")):
        return ArtifactKind.SVG
    if any(k in low for k in ("html", "css", "landing", "dashboard", "web app", "ui", "webpage", "website")):
        return ArtifactKind.HTML_UI
    if any(k in low for k in ("architecture", "system design", "arquitectura", "rfc", "adr", "strategy", "unit economics")):
        return ArtifactKind.ARCHITECTURE
    return ArtifactKind.PROSE


def build_3d_vgr_binary_checklist(prompt: str) -> list[dict[str, str]]:
    """Build the 10-item binary YES/NO 3D Art-Director VGR verification checklist."""
    prompt_snippet = re.sub(r"\s+", " ", (prompt or "").strip())[:160]
    is_es = bool(_3D_SPANISH_PROMPT_RE.search(prompt or ""))
    lang_clause = (
        "100% natural Spanish matching the Spanish prompt (zero English drift like 'Day/Sunset/Night/Storm/Studio/Observatory')"
        if is_es
        else "100% faithful to the user's exact prompt language (zero untranslated labels or meta-prompt leaks)"
    )
    items: list[tuple[str, str]] = [
        (
            "silhouette_authenticity",
            f"Does the hero 3D silhouette immediately read as the authentic subject requested ({prompt_snippet or 'prompt subject'}), "
            "with every key architectural, mechanical, or organic feature recognizable at first glance?",
        ),
        (
            "non_primitive_curved_craft",
            "Is the 3D geometry built with genuine curved/procedural craft (sweeping eaves, lofted hulls, toothed gears, branched trunks, "
            "instanced foliage/details) rather than primitive box-slop, cone roofs, lollipop spheres, or mushroom-cap sails?",
        ),
        (
            "pbr_ibl_lighting_depth",
            "Do materials and lighting show realistic PBR specular/IBL depth, rich tonal dynamic range, and soft grounded shadows "
            "(neither crushed pitch-black unlit metal nor flat washed-out plastic)?",
        ),
        (
            "zero_floating_or_clipping",
            "Are all structures, trees, props, gears, and accessories physically grounded with zero floating air gaps, "
            "zero absurd mesh interpenetration/clipping, and zero z-fighting artifacts?",
        ),
        (
            "framing_breathing_room",
            "Is the entire 3D hero (including finials, masts, plinth/island underside) completely framed inside the viewport "
            "with ~10–15% clean breathing margin and zero cropped edges?",
        ),
        (
            "atmosphere_sky_water_depth",
            "Does the scene exhibit atmospheric depth (gradient sky dome/celestial backdrop or moody lit studio, animated water/caustics, "
            "clouds, volumetric glow, or drifting particles) rather than a flat monochrome background?",
        ),
        (
            "multi_angle_completeness",
            "Across orbit/oblique angles (back, sides, top-down), is the 3D artifact cleanly sculpted from all sides with no hollow missing back faces "
            "or floating camera-blocking debris?",
        ),
        (
            "preset_transformation_live",
            "Do the interactive lighting/weather/view mode presets visibly and cohesively transform mood, sky, shaders, and lights "
            "(not an inert button or broken zoom-into-bar view)?",
        ),
        (
            "minimalist_spanish_hud",
            f"Is the HUD ultra-minimalist and translucent (>=84–88% unobstructed 3D viewport, high APCA contrast, custom sliders, zero overlaps) "
            f"with labels in {lang_clause}?",
        ),
        (
            "museum_wonder_parity",
            "Honestly, does this rendered 3D scene achieve museum-exhibition / Awwwards SOTD craft parity rather than looking like a rough prototype?",
        ),
    ]
    return [
        {"id": f"VGR3D_{i:02d}", "key": key, "channel": key, "question": question}
        for i, (key, question) in enumerate(items, start=1)
    ]


def build_vgr_binary_checklist(kind: ArtifactKind, prompt: str) -> list[dict[str, str]]:
    """Build a crisp domain-specific binary YES/NO verification checklist."""
    eff = _infer_kind_from_prompt(prompt) if kind == ArtifactKind.AUTO else kind
    if eff == ArtifactKind.SCENE_3D:
        return build_3d_vgr_binary_checklist(prompt)
    prompt_snippet = re.sub(r"\s+", " ", (prompt or "").strip())[:140]
    p_low = prompt_snippet.lower()

    if eff == ArtifactKind.HTML_UI:
        theme_hint = (
            "respects the requested dark/light theme and aesthetic tone"
            if any(w in p_low for w in ("dark", "light", "minimal", "editorial", "retro", "brutalist", "glass"))
            else "uses a cohesive, non-generic visual palette (not default AI purple-blue slop)"
        )
        items = [
            ("contrast", "Do all body text, labels, and interactive controls maintain clear APCA/WCAG legibility against their backgrounds?"),
            ("hierarchy", "Is there an unmistakable visual hierarchy distinguishing primary headline, secondary metadata, and body copy?"),
            ("palette", f"Does the color system show intentional restraint (<=4 chromatic hues) and {theme_hint}?"),
            ("whitespace", "Does the layout maintain balanced breathing room and padding without cramped boxes or vast dead voids?"),
            ("layout", "Are grids, cards, headers, and controls cleanly aligned with zero clipped, overlapping, or overflowing elements?"),
            ("typography", "Are font pairings, sizes, weights, and line heights purposeful and comfortably readable?"),
            ("craft", "Do borders, surfaces, spacing rhythm, and interactive hover/focus states look crafted rather than unstyled boilerplate?"),
            ("anti_slop", "Is the UI copy authentic and domain-grounded, free of lorem ipsum, placeholder metrics, and AI buzzword clichés?"),
            ("originality", "Does the design feel like a bespoke, memorable interface rather than a generic SaaS template?"),
            ("responsiveness", "Are layout containers sized fluidly (max-width, flex/grid, responsive rules) without broken horizontal scroll?"),
            ("completeness", "Are all core interactive controls, sections, or data views implied by the prompt actually implemented?"),
            ("prompt_alignment", f"Does the artifact faithfully satisfy the user's explicit requirements ({prompt_snippet or 'prompt intent'})?"),
        ]
    elif eff == ArtifactKind.SVG:
        items = [
            ("viewbox", "Does the SVG declare a valid positive viewBox with the subject properly framed inside its bounds?"),
            ("layer_depth", "Is the illustration organized into clean semantic <g> layers with clear foreground, midground, and background depth?"),
            ("geometry", "Are curves, paths, and silhouettes smooth, intentional, and well-proportioned rather than crude primitive stubs?"),
            ("palette", "Is the color palette harmonious and restrained in OKLCH space without muddy washes or clashing neon noise?"),
            ("contrast", "Is the focal silhouette immediately readable with strong figure-ground value separation?"),
            ("lighting", "Do gradients, shadows, highlights, or stroke weights create convincing depth and polish?"),
            ("symmetry", "Is the visual mass intentionally balanced across quadrants without accidental awkward lopsidedness?"),
            ("whitespace", "Is negative space used deliberately so the composition breathes without feeling empty or cluttered?"),
            ("typography", "If text labels appear, are they crisp, unclipped, high-contrast, and properly aligned (or cleanly omitted when unnecessary)?"),
            ("anti_slop", "Does the SVG avoid degenerate 2-shape placeholders and sloppy unclosed/overlapping artifact glitches?"),
            ("originality", "Does the artwork show distinctive artistic direction and crafted fine details?"),
            ("prompt_alignment", f"Does the SVG accurately depict every subject and constraint requested ({prompt_snippet or 'prompt intent'})?"),
        ]
    elif eff == ArtifactKind.ARCHITECTURE:
        items = [
            ("specificity", "Are key claims grounded in concrete numbers (latencies, throughput, storage, SLAs, capacities, or cost bounds)?"),
            ("failure_modes", "Does the design explicitly identify realistic failure modes, bottlenecks, and concrete recovery mechanisms?"),
            ("tradeoffs", "Are major architectural trade-offs stated honestly instead of claiming every property simultaneously?"),
            ("clarity", "Are system boundaries, data flows, and component responsibilities unambiguous and cleanly structured?"),
            ("anti_slop", "Is the document free of corporate/AI filler buzzwords ('tapestry', 'pivotal', 'holistic', 'synergy', 'cabe destacar')?"),
            ("conciseness", "Is every section high-signal and concise without padding or repetitive restatements?"),
            ("consistency", "Are data consistency, concurrency, idempotency, or security invariants internally coherent?"),
            ("operability", "Does the plan include realistic observability, rollout/migration, or operational guardrails?"),
            ("hierarchy", "Do headings, lists, diagrams, or tables make the specification rapidly scannable?"),
            ("economics", "Are resource, compute, or unit-economics constraints treated realistically rather than hand-waved?"),
            ("originality", "Does the design propose concrete non-trivial mechanisms tailored to the problem instead of generic textbook boilerplate?"),
            ("prompt_alignment", f"Does the architecture directly answer every constraint and goal in the prompt ({prompt_snippet or 'prompt intent'})?"),
        ]
    else:
        items = [
            ("anti_slop", "Is the writing free of AI-slop clichés ('tapestry', 'delve', 'beacon', 'testament', 'not just X it's Y', 'cabe destacar')?"),
            ("cadence", "Does sentence length vary naturally between crisp punchy lines and fuller sentences rather than a monotone 16-22 word plateau?"),
            ("specificity", "Are ideas anchored in vivid concrete details, sensory images, or exact facts rather than vague abstractions?"),
            ("originality", "Does the voice feel genuinely distinct and surprising rather than generic assistant prose?"),
            ("opening", "Does the opening line immediately earn attention without throat-clearing ('In today's fast-paced world...')?"),
            ("arc", "Does the piece build genuine progression, tension, or insight from paragraph to paragraph?"),
            ("conciseness", "Is every sentence earning its keep with zero filler transitions or padded verbosity?"),
            ("ending", "Does the ending land cleanly without a preachy moralizing summary ('In conclusion, this reminds us...')?"),
            ("lexical", "Is word choice sharp, exact, and varied without awkward repetition or thesaurus bloat?"),
            ("structure", "Are paragraph breaks and pacing well-judged for effortless reading?"),
            ("clarity", "Is the meaning immediately clear without convoluted syntax or muddled logic?"),
            ("prompt_alignment", f"Does the prose fulfill the requested topic, tone, language, and constraints ({prompt_snippet or 'prompt intent'})?"),
        ]

    return [
        {"id": f"VGR{i:02d}", "channel": channel, "question": question}
        for i, (channel, question) in enumerate(items, start=1)
    ]


def _coerce_bool_verdict(val: Any) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return bool(val)
    if isinstance(val, str):
        low = val.strip().lower()
        if low in {"yes", "true", "pass", "passed", "1", "si", "sí", "ok"}:
            return True
        if low in {"no", "false", "fail", "failed", "0"}:
            return False
    return None


def _extract_json_candidates(raw: str) -> list[Any]:
    out: list[Any] = []
    text = (raw or "").strip()
    if not text:
        return out
    try:
        out.append(json.loads(text))
        return out
    except Exception:
        pass
    for m in re.finditer(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.S | re.I):
        try:
            out.append(json.loads(m.group(1).strip()))
        except Exception:
            continue
    if out:
        return out
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end > start:
            try:
                out.append(json.loads(text[start : end + 1]))
            except Exception:
                continue
    return out


def parse_vgr_json_response(
    raw: str,
    checklist: Sequence[dict[str, str]],
) -> dict[str, Any]:
    """Robustly parse a VGR binary checklist LLM response into structured pass/fail metrics."""
    verdicts: dict[str, tuple[bool, str]] = {}
    parsed_objs = _extract_json_candidates(raw)
    parse_ok = False

    for obj in parsed_objs:
        if isinstance(obj, dict):
            seq = None
            for key in ("checks", "results", "items", "rubric", "verdicts"):
                if isinstance(obj.get(key), list):
                    seq = obj[key]
                    break
            if seq is not None:
                for entry in seq:
                    if not isinstance(entry, dict):
                        continue
                    cid = str(entry.get("id") or entry.get("check_id") or "").strip().upper()
                    raw_v = entry.get("pass")
                    if raw_v is None:
                        raw_v = entry.get("passed")
                    if raw_v is None:
                        raw_v = entry.get("verdict")
                    if raw_v is None:
                        raw_v = entry.get("answer")
                    b = _coerce_bool_verdict(raw_v)
                    if cid and b is not None:
                        verdicts[cid] = (b, str(entry.get("reason") or entry.get("note") or "").strip())
                if verdicts:
                    parse_ok = True
                    break
            for k, v in obj.items():
                cid = str(k).strip().upper()
                if isinstance(v, dict):
                    b = _coerce_bool_verdict(v.get("pass", v.get("verdict", v.get("answer"))))
                    reason = str(v.get("reason") or "").strip()
                else:
                    b = _coerce_bool_verdict(v)
                    reason = ""
                if b is not None:
                    verdicts[cid] = (b, reason)
            if verdicts:
                parse_ok = True
                break
        elif isinstance(obj, list):
            for idx, entry in enumerate(obj):
                if isinstance(entry, dict):
                    cid = str(entry.get("id") or f"VGR{idx + 1:02d}").strip().upper()
                    b = _coerce_bool_verdict(
                        entry.get("pass", entry.get("passed", entry.get("verdict", entry.get("answer"))))
                    )
                    if b is not None:
                        verdicts[cid] = (b, str(entry.get("reason") or "").strip())
                else:
                    b = _coerce_bool_verdict(entry)
                    if b is not None and idx < len(checklist):
                        verdicts[checklist[idx]["id"].upper()] = (b, "")
            if verdicts:
                parse_ok = True
                break

    if not verdicts and raw:
        for m in re.finditer(r"\b(VGR\d{2})\b[^\n:=-]{0,12}[:=-]\s*(YES|NO|TRUE|FALSE|PASS|FAIL)\b", raw, re.I):
            b = _coerce_bool_verdict(m.group(2))
            if b is not None:
                verdicts[m.group(1).upper()] = (b, "")
        if verdicts:
            parse_ok = True

    total = len(checklist)
    passed_count = 0
    failed_checks: list[dict[str, str]] = []
    channel_totals: dict[str, list[int]] = {}
    results: list[dict[str, Any]] = []

    for item in checklist:
        cid = item["id"].upper()
        channel = item.get("channel", "general")
        question = item.get("question", "")
        passed, reason = verdicts.get(cid, (False, "Missing verdict in judge response"))
        if passed:
            passed_count += 1
        else:
            failed_checks.append(
                {
                    "id": cid,
                    "channel": channel,
                    "question": question,
                    "reason": reason or "Failed binary check",
                }
            )
        channel_totals.setdefault(channel, []).append(1 if passed else 0)
        results.append(
            {
                "id": cid,
                "channel": channel,
                "question": question,
                "pass": passed,
                "reason": reason,
            }
        )

    channel_scores = {
        ch: round(sum(vals) / len(vals), 4)
        for ch, vals in channel_totals.items()
        if vals
    }
    pass_rate = round(passed_count / total, 4) if total > 0 else 0.0

    return {
        "pass_rate": pass_rate,
        "passed_count": passed_count,
        "total_count": total,
        "failed_checks": failed_checks,
        "channel_scores": channel_scores,
        "results": results,
        "parse_ok": parse_ok,
    }


def _extract_chat_text(resp: Any) -> str:
    if isinstance(resp, str):
        return resp
    if isinstance(resp, dict):
        choices = resp.get("choices")
        if isinstance(choices, list) and choices:
            msg = choices[0].get("message") if isinstance(choices[0], dict) else None
            if isinstance(msg, dict) and msg.get("content") is not None:
                return str(msg["content"])
            if isinstance(choices[0], dict) and choices[0].get("text") is not None:
                return str(choices[0]["text"])
        if resp.get("content") is not None:
            return str(resp["content"])
    return str(resp or "")


async def evaluate_vgr_binary(
    prompt: str,
    content: str,
    *,
    kind: ArtifactKind,
    judge_chat: Callable[..., Any],
    judge_model: str,
    screenshot_b64: str | None = None,
) -> dict[str, Any]:
    """Run Layer-2 12-item binary YES/NO VGR judge evaluation via judge_chat."""
    t0 = time.perf_counter()
    eff_kind = detect_artifact_kind(content) if kind == ArtifactKind.AUTO else kind
    checklist = build_vgr_binary_checklist(eff_kind, prompt)

    checklist_lines = "\n".join(
        f"{item['id']} [{item['channel']}]: {item['question']}" for item in checklist
    )
    sys_msg = (
        "You are a strict, calibrated Aesthetic & Craft Auditor. "
        "Evaluate the artifact against every binary YES/NO check independently. "
        "Reply ONLY with valid JSON matching: "
        '{"checks": [{"id": "VGR01", "pass": true, "reason": "<=12 words"}]}.'
    )
    user_text = (
        f"User Prompt:\n{(prompt or '')[:2000]}\n\n"
        f"Artifact ({eff_kind.value}):\n{(content or '')[:12000]}\n\n"
        f"Binary Checklist (answer ALL {len(checklist)} checks):\n{checklist_lines}"
    )

    if screenshot_b64:
        img_url = (
            screenshot_b64
            if screenshot_b64.startswith(("data:", "http://", "https://"))
            else f"data:image/png;base64,{screenshot_b64}"
        )
        user_content: Any = [
            {"type": "text", "text": user_text + "\n\nRendered Screenshot:"},
            {"type": "image_url", "image_url": {"url": img_url}},
        ]
    else:
        user_content = user_text

    payload: dict[str, Any] = {
        "model": judge_model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": user_content},
        ],
        "temperature": 0.0,
        "max_tokens": 1024,
        "chat_template_kwargs": {"enable_thinking": False},
    }

    res = judge_chat(payload)
    if inspect.isawaitable(res):
        res = await res
    raw_text = _extract_chat_text(res)

    parsed = parse_vgr_json_response(raw_text, checklist)
    parsed["kind"] = eff_kind.value
    parsed["checklist"] = checklist
    parsed["raw_response"] = raw_text
    parsed["elapsed_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
    return parsed


# ---------------------------------------------------------------------------
# Layer 3: Anti-Goodharting Length-Disentanglement Penalty
# ---------------------------------------------------------------------------

def compute_length_penalty(
    len_a: int,
    len_b: int,
    *,
    max_ratio: float = 1.25,
) -> tuple[float, float]:
    """Return score penalties (pen_a, pen_b) in [0.0, 2.5] for verbosity bloat beyond max_ratio."""
    a = max(0, int(len_a))
    b = max(0, int(len_b))
    cap_ratio = max(1.01, float(max_ratio))
    if a == 0 and b == 0:
        return (0.0, 0.0)
    if a == 0:
        return (0.0, 2.5)
    if b == 0:
        return (2.5, 0.0)

    def _pen(ratio: float) -> float:
        if ratio <= cap_ratio:
            return 0.0
        excess = ratio - cap_ratio
        return round(_clamp(2.5 * (1.0 - math.exp(-1.25 * excess)), 0.0, 2.5), 4)

    if a > b:
        return (_pen(a / b), 0.0)
    if b > a:
        return (0.0, _pen(b / a))
    return (0.0, 0.0)


# ---------------------------------------------------------------------------
# Layer 4: Few-Shot Personal Taste Oracle (MAP Bradley-Terry + Public Priors)
# ---------------------------------------------------------------------------

def _canonical_features(vec: Mapping[str, float]) -> dict[str, float]:
    return {k: _clamp(float(vec.get(k, 0.0)), -1.0, 1.0) for k in FEATURE_NAMES}


class PersonalTasteOracle:
    """Pure-Python MAP L2-regularized Bradley-Terry pairwise preference learner.

    Regularizes learned weights w toward a Bayesian public taste prior w_prior:
        min_w  sum_i log(1 + exp(-w^T (phi_win_i - phi_lose_i)))
               + 0.5 * l2_reg * ||w - w_prior||_2^2

    Zero cold-start: at num_pairs == 0, score_features() and predict_win_prob()
    operate directly on prior_weights (default: PUBLIC_TASTE_PRIORS['balanced_craft']).
    """

    SCHEMA_VERSION: int = 1

    def __init__(
        self,
        *,
        path: str | Path | None = None,
        prior_name: str = "balanced_craft",
        prior_weights: Mapping[str, float] | None = None,
        l2_reg: float = 0.5,
    ) -> None:
        self.path: Path | None = Path(path) if path is not None else None
        self.l2_reg: float = max(1e-4, float(l2_reg))

        if prior_weights is not None:
            self.prior_name: str = prior_name if prior_name else "custom"
            self.prior_weights: dict[str, float] = {
                k: float(prior_weights.get(k, 0.0)) for k in FEATURE_NAMES
            }
        else:
            self.prior_name = prior_name
            self.prior_weights = get_public_taste_prior(prior_name)

        self.weights: dict[str, float] = dict(self.prior_weights)
        self.pairs: list[dict[str, Any]] = []
        self._dirty: bool = False

    @property
    def num_pairs(self) -> int:
        return len(self.pairs)

    def record_preference(
        self,
        winner_features: Mapping[str, float],
        loser_features: Mapping[str, float],
        *,
        kind: str | ArtifactKind = "auto",
        note: str = "",
    ) -> None:
        """Record a pairwise preference (winner_features > loser_features)."""
        kind_str = kind.value if isinstance(kind, ArtifactKind) else str(kind)
        self.pairs.append(
            {
                "winner": _canonical_features(winner_features),
                "loser": _canonical_features(loser_features),
                "kind": kind_str,
                "note": str(note),
                "ts": round(time.time(), 3),
            }
        )
        self._dirty = True

    @staticmethod
    def _cholesky_solve(H: list[list[float]], g: list[float]) -> list[float]:
        d = len(g)
        L = [[0.0] * d for _ in range(d)]
        for i in range(d):
            Li = L[i]
            Hi = H[i]
            for j in range(i + 1):
                s = Hi[j]
                Lj = L[j]
                for k in range(j):
                    s -= Li[k] * Lj[k]
                if i == j:
                    Li[j] = math.sqrt(max(1e-12, s))
                else:
                    Li[j] = s / Lj[j]
        y = [0.0] * d
        for i in range(d):
            s = g[i]
            Li = L[i]
            for k in range(i):
                s -= Li[k] * y[k]
            y[i] = s / Li[i]
        x = [0.0] * d
        for i in range(d - 1, -1, -1):
            s = y[i]
            for k in range(i + 1, d):
                s -= L[k][i] * x[k]
            x[i] = s / L[i][i]
        return x

    def fit(
        self,
        l2_reg: float = 0.5,
        steps: int = 250,
        lr: float = 0.25,
    ) -> dict[str, float]:
        """Fit MAP Bradley-Terry weights regularized toward self.prior_weights (<1 ms CPU).

        Uses damped Cholesky-Newton (IRLS) for exact quadratic convergence on the
        strictly convex 16-D MAP objective:
            sum_i log(1 + exp(-w^T Delta_i)) + 0.5 * l2_reg * ||w - w_prior||_2^2
        """
        lam = max(1e-6, float(l2_reg))
        self.l2_reg = lam
        d = len(FEATURE_NAMES)
        w0 = [self.prior_weights[k] for k in FEATURE_NAMES]

        if not self.pairs:
            self.weights = dict(self.prior_weights)
            self._dirty = False
            return dict(self.weights)

        deltas: list[list[float]] = [
            [float(p["winner"].get(k, 0.0)) - float(p["loser"].get(k, 0.0)) for k in FEATURE_NAMES]
            for p in self.pairs
        ]

        def _loss(wv: list[float]) -> float:
            val = 0.5 * lam * sum((wv[j] - w0[j]) ** 2 for j in range(d))
            for diff in deltas:
                m = 0.0
                for j in range(d):
                    m += wv[j] * diff[j]
                if m > 35.0:
                    continue
                if m < -35.0:
                    val -= m
                else:
                    val += math.log1p(math.exp(-m))
            return val

        w = list(w0)
        max_iters = min(max(1, int(steps)), 30)
        init_damp = _clamp(float(lr) * 4.0, 0.25, 1.0)

        for _ in range(max_iters):
            grad = [lam * (w[j] - w0[j]) for j in range(d)]
            H = [[lam if i == j else 0.0 for j in range(d)] for i in range(d)]
            for diff in deltas:
                m = 0.0
                for j in range(d):
                    m += w[j] * diff[j]
                p_win = _sigmoid(m)
                err = p_win - 1.0
                wt = p_win * (1.0 - p_win)
                for i in range(d):
                    di = diff[i]
                    grad[i] += err * di
                    wdi = wt * di
                    Hi = H[i]
                    for j in range(i, d):
                        Hi[j] += wdi * diff[j]
            for i in range(d):
                for j in range(i + 1, d):
                    H[j][i] = H[i][j]

            max_g = max(abs(x) for x in grad)
            if max_g < 1e-7:
                break

            direction = self._cholesky_solve(H, grad)
            cur_loss = _loss(w)
            alpha = init_damp
            updated = False
            for _bt in range(12):
                cand = [w[j] - alpha * direction[j] for j in range(d)]
                if _loss(cand) <= cur_loss + 1e-9:
                    w = cand
                    updated = True
                    break
                alpha *= 0.5
            if not updated:
                break

        self.weights = {FEATURE_NAMES[j]: round(w[j], 6) for j in range(d)}
        self._dirty = False
        return dict(self.weights)

    def _ensure_fitted(self) -> None:
        if self._dirty:
            self.fit(l2_reg=self.l2_reg)

    def score_features(self, phi: Mapping[str, float]) -> float:
        """Return Bradley-Terry linear preference utility w^T phi (works at num_pairs == 0)."""
        self._ensure_fitted()
        total = 0.0
        for k in FEATURE_NAMES:
            total += self.weights[k] * _clamp(float(phi.get(k, 0.0)), -1.0, 1.0)
        return float(total)

    def predict_win_prob(
        self,
        phi_a: Mapping[str, float],
        phi_b: Mapping[str, float],
    ) -> float:
        """Return P(A preferred over B) = sigmoid(w^T (phi_a - phi_b))."""
        self._ensure_fitted()
        margin = 0.0
        for k in FEATURE_NAMES:
            a_k = _clamp(float(phi_a.get(k, 0.0)), -1.0, 1.0)
            b_k = _clamp(float(phi_b.get(k, 0.0)), -1.0, 1.0)
            margin += self.weights[k] * (a_k - b_k)
        return _sigmoid(margin)

    def explain_taste(self, top_k: int = 5) -> dict[str, list[tuple[str, float]]]:
        """Return interpretable top liked, disliked, and shifted-from-prior features."""
        self._ensure_fitted()
        k = max(1, int(top_k))
        likes = sorted(
            [(f, round(w, 4)) for f, w in self.weights.items() if w > 1e-6],
            key=lambda kv: kv[1],
            reverse=True,
        )[:k]
        dislikes = sorted(
            [(f, round(w, 4)) for f, w in self.weights.items() if w < -1e-6],
            key=lambda kv: kv[1],
        )[:k]
        shifts = sorted(
            [
                (f, round(self.weights[f] - self.prior_weights[f], 4))
                for f in FEATURE_NAMES
                if abs(self.weights[f] - self.prior_weights[f]) > 1e-6
            ],
            key=lambda kv: abs(kv[1]),
            reverse=True,
        )[:k]
        return {
            "likes": likes,
            "dislikes": dislikes,
            "shifts_from_prior": shifts,
        }

    def to_dict(self, *, include_pairs: bool = True) -> dict[str, Any]:
        self._ensure_fitted()
        payload: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "feature_names": list(FEATURE_NAMES),
            "prior_name": self.prior_name,
            "prior_weights": {k: round(float(self.prior_weights[k]), 6) for k in FEATURE_NAMES},
            "weights": {k: round(float(self.weights[k]), 6) for k in FEATURE_NAMES},
            "l2_reg": self.l2_reg,
            "num_pairs": len(self.pairs),
        }
        if include_pairs:
            payload["pairs"] = self.pairs
        return payload

    def save(self, path: str | Path | None = None, *, include_pairs: bool = True) -> Path:
        """Atomically persist taste oracle state (and empirical prior) to JSON."""
        target = Path(path) if path is not None else self.path
        if target is None:
            raise ValueError("No save path specified on PersonalTasteOracle.")
        target.parent.mkdir(parents=True, exist_ok=True)
        self.path = target

        data = json.dumps(self.to_dict(include_pairs=include_pairs), indent=2, sort_keys=False)
        tmp_path = target.with_name(f".{target.name}.tmp.{os.getpid()}")
        with open(tmp_path, "w", encoding="utf-8") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, target)
        return target

    @classmethod
    def load(cls, path: str | Path) -> PersonalTasteOracle:
        """Load a persisted PersonalTasteOracle (or empirical prior JSON) from disk."""
        p = Path(path)
        with open(p, "r", encoding="utf-8") as f:
            raw = json.load(f)
        prior_name = str(raw.get("prior_name") or "balanced_craft")
        prior_weights = raw.get("prior_weights")
        if not isinstance(prior_weights, dict):
            try:
                prior_weights = get_public_taste_prior(prior_name)
            except ValueError:
                prior_weights = dict(PUBLIC_TASTE_PRIORS["balanced_craft"])
        oracle = cls(
            path=p,
            prior_name=prior_name,
            prior_weights=prior_weights,
            l2_reg=float(raw.get("l2_reg", 0.5)),
        )
        raw_pairs = raw.get("pairs")
        if isinstance(raw_pairs, list):
            oracle.pairs = raw_pairs
        raw_weights = raw.get("weights")
        if isinstance(raw_weights, dict):
            oracle.weights = {
                k: float(raw_weights.get(k, oracle.prior_weights[k])) for k in FEATURE_NAMES
            }
            oracle._dirty = False
        elif oracle.pairs:
            oracle.fit(l2_reg=oracle.l2_reg)
        return oracle

    @classmethod
    def from_public_prior(
        cls,
        name: str,
        *,
        path: str | Path | None = None,
        l2_reg: float = 0.5,
        empirical_path: str | Path | None = None,
    ) -> PersonalTasteOracle:
        """Construct a cold-start PersonalTasteOracle from a hand-crafted or empirical public prior."""
        weights = get_public_taste_prior(name, empirical_path=empirical_path)
        return cls(
            path=path,
            prior_name=name,
            prior_weights=weights,
            l2_reg=l2_reg,
        )

    @classmethod
    def fit_from_corpus(
        cls,
        pairs: Sequence[tuple[str, str]],
        *,
        kind: ArtifactKind = ArtifactKind.AUTO,
        prior_name: str = "balanced_craft",
        prior_weights: Mapping[str, float] | None = None,
        l2_reg: float = 0.5,
        steps: int = 250,
        lr: float = 0.25,
        save_path: str | Path | None = None,
    ) -> PersonalTasteOracle:
        """Fit an empirical public taste prior directly from raw (winner_text, loser_text) pairs.

        Enables distilling public human-preference datasets (e.g., LitBench, WebDev Arena,
        Pick-a-Pic) into a compact, reusable 16-D Bradley-Terry JSON prior vector.
        """
        oracle = cls(
            path=save_path,
            prior_name=prior_name,
            prior_weights=prior_weights,
            l2_reg=l2_reg,
        )
        for idx, (winner_text, loser_text) in enumerate(pairs):
            rep_w = score_artifact(winner_text, kind=kind)
            rep_l = score_artifact(loser_text, kind=kind)
            oracle.record_preference(
                rep_w.feature_vector,
                rep_l.feature_vector,
                kind=rep_w.kind,
                note=f"corpus_pair_{idx}",
            )
        oracle.fit(l2_reg=l2_reg, steps=steps, lr=lr)
        if save_path is not None:
            oracle.save(save_path)
        return oracle
