"""Multi-model visual reference & 2x2 chroma-key sprite generator via MFLUX.

Bridges ApexSwarm to a persistent localhost `scripts/mflux_server.py` running inside
the isolated `.venv-flux` environment on port 18077 (configurable via `APEX_FLUX_URL`,
`APEX_FLUX_PORT`, `APEX_FLUX_ENABLED`, and `APEX_IMAGE_MODEL`).

Supports late-2026 SOTA `mflux 0.24+` image generation families (`flux3-image-klein`,
`flux2-klein-9b`, `flux2-klein-4b`, `z-image-turbo`, `z-image`,
`qwen-image-2.1-turbo`, `qwen-image-2.1`, `qwen-image`, `ideogram-4-fp8`, `krea2`,
`fibo2`, `fibo`, `ernie-image-turbo`, `iris-3b`, `ming-image-design`) with RAM-aware
automatic local HuggingFace Hub cache discovery.
"""

from __future__ import annotations

import asyncio
import atexit
import base64
from collections import deque
from dataclasses import dataclass
import io
import os
from pathlib import Path
import struct
import subprocess
import tempfile
import time
from typing import Any
import urllib.parse
import weakref

DEFAULT_FLUX_HOST = "127.0.0.1"
DEFAULT_FLUX_PORT = 18077
DEFAULT_STARTUP_TIMEOUT_SEC = 45.0
DEFAULT_REQUEST_TIMEOUT_SEC = 180.0

_DISABLED_VALUES = frozenset({"0", "false", "no", "off", "disabled"})
_PREQUANT_TAGS = (
    "8bit",
    "4bit",
    "6bit",
    "5bit",
    "3bit",
    "fp8",
    "-q3",
    "-q4",
    "-q5",
    "-q6",
    "-q8",
    "mflux-q",
)


@dataclass
class ReferenceAsset:
    """Generated visual reference image or transparent RGBA game sprite."""

    role: str
    kind: str  # "concept_sheet" | "sprite"
    mime: str
    data_b64: str
    width: int
    height: int
    prompt: str
    elapsed_sec: float
    provider: str  # e.g. "flux2-klein" | "flux3-klein" | "z-image-turbo" | "procedural_fallback"

    @property
    def data_url(self) -> str:
        """Return RFC 2397 data URL ready for Vision LLM multimodal messages or HTML."""
        return f"data:{self.mime};base64,{self.data_b64}"


@dataclass(frozen=True)
class ImageModelSpec:
    """Metadata and recommended operating profile for an `mflux` SOTA image model."""

    family: str
    mflux_model: str
    hf_repo: str
    cached_hf_variants: tuple[str, ...]
    cli_command: str
    model_class: str
    provider_tag: str
    recommended_steps: int
    recommended_quantize: int | None
    default_guidance: float | None
    supports_negative_prompt: bool
    ram_tier_gb: float
    strengths: tuple[str, ...]
    aliases: tuple[str, ...] = ()
    companion_repos: tuple[str, ...] = ()


@dataclass(frozen=True)
class ResolvedImageModel:
    """Concrete resolved model specification and optional local cached checkpoint."""

    spec: ImageModelSpec
    model_path: str | None
    quantize: int | None
    from_local_cache: bool


SUPPORTED_IMAGE_MODELS: dict[str, ImageModelSpec] = {
    "flux3-image-klein": ImageModelSpec(
        family="flux3-image-klein",
        mflux_model="flux3-image-klein",
        hf_repo="black-forest-labs/flux-3-image-klein",
        cached_hf_variants=(
            "mlx-community/flux-3-image-klein-8bit",
            "mlx-community/flux-3-image-klein-4bit",
            "mlx-community/flux-3-image-klein-bf16",
            "mlx-community/flux-3-image-klein-pup-8bit",
            "mlx-community/flux-3-image-klein-pup-4bit",
            "black-forest-labs/flux-3-image-klein",
        ),
        cli_command="mflux-generate-flux3",
        model_class="Flux3Klein",
        provider_tag="flux3-klein",
        recommended_steps=4,
        recommended_quantize=8,
        default_guidance=None,
        supports_negative_prompt=False,
        ram_tier_gb=9.8,
        strengths=(
            "flagship FLUX.3 spatial coherence on >=48 GB Macs",
            "studio product & architectural 3D scene lighting",
        ),
        aliases=(
            "flux3-klein",
            "flux3",
            "mlx-community/flux-3-image-klein-bf16",
            "mlx-community/flux-3-image-klein-pup-8bit",
            "mlx-community/flux-3-image-klein-pup-4bit",
        ),
        companion_repos=(
            "mlx-community/flux-3-image-klein-pup-8bit",
            "mlx-community/flux-3-image-klein-pup-4bit",
        ),
    ),
    "flux2-klein-9b": ImageModelSpec(
        family="flux2-klein-9b",
        mflux_model="flux2-klein-9b",
        hf_repo="black-forest-labs/FLUX.2-klein-9B",
        cached_hf_variants=(
            "mflux-community/flux2-klein-9b-mflux-q8",
            "mlx-community/flux2-klein-9b-8bit",
            "mflux-community/flux2-klein-9b-mflux-q4",
            "mlx-community/flux2-klein-9b-4bit",
            "black-forest-labs/FLUX.2-klein-9B",
        ),
        cli_command="mflux-generate-flux2",
        model_class="Flux2Klein",
        provider_tag="flux2-klein-9b",
        recommended_steps=4,
        recommended_quantize=8,
        default_guidance=1.0,
        supports_negative_prompt=False,
        ram_tier_gb=9.5,
        strengths=(
            "high-detail 9B architectural & isometric proportions",
            "complex multi-material PBR reflections",
            "4-step distilled speed",
        ),
        aliases=(
            "klein-9b",
            "flux2-klein-9b-kv",
            "mflux-community/flux2-klein-9b-mflux-q8",
            "mflux-community/flux2-klein-9b-mflux-q4",
        ),
    ),
    "z-image-turbo": ImageModelSpec(
        family="z-image-turbo",
        mflux_model="z-image-turbo",
        hf_repo="Tongyi-MAI/Z-Image-Turbo",
        cached_hf_variants=(
            "mflux-community/z-image-turbo-mflux-q8",
            "mflux-community/z-image-turbo-mflux-q4",
            "filipstrand/Z-Image-Turbo-mflux-4bit",
            "Tongyi-MAI/Z-Image-Turbo",
        ),
        cli_command="mflux-generate-z-image-turbo",
        model_class="ZImageTurbo",
        provider_tag="z-image-turbo",
        recommended_steps=4,
        recommended_quantize=8,
        default_guidance=None,
        supports_negative_prompt=True,
        ram_tier_gb=5.5,
        strengths=(
            "ultra-fast 4-step aesthetic turbo",
            "sharp character silhouettes & stylized game art",
            "native negative-prompt support",
        ),
        aliases=(
            "zimage-turbo",
            "filipstrand/Z-Image-Turbo-mflux-4bit",
            "mflux-community/z-image-turbo-mflux-q8",
            "mflux-community/z-image-turbo-mflux-q4",
        ),
    ),
    "qwen-image-2.1": ImageModelSpec(
        family="qwen-image-2.1",
        mflux_model="qwen-image-2.1",
        hf_repo="Qwen/Qwen-Image-2.1",
        cached_hf_variants=(
            "mlx-community/Qwen-Image-2.1-mflux-q4",
            "Qwen/Qwen-Image-2.1",
        ),
        cli_command="mflux-generate-qwen-2.1",
        model_class="QwenImage21",
        provider_tag="qwen-image",
        recommended_steps=16,
        recommended_quantize=4,
        default_guidance=1.0,
        supports_negative_prompt=True,
        ram_tier_gb=9.0,
        strengths=(
            "dense multi-quadrant prompt following",
            "accurate spatial layout & embedded UI labels",
        ),
        aliases=(
            "qwen-image-21",
            "qwen-2.1",
            "mlx-community/Qwen-Image-2.1-mflux-q4",
        ),
    ),
    "qwen-image-2.1-turbo": ImageModelSpec(
        family="qwen-image-2.1-turbo",
        mflux_model="qwen-image-2.1-turbo",
        hf_repo="Qwen/Qwen-Image-2.1-Turbo",
        cached_hf_variants=("Qwen/Qwen-Image-2.1-Turbo",),
        cli_command="mflux-generate-qwen-2.1",
        model_class="QwenImage21",
        provider_tag="qwen-image",
        recommended_steps=6,
        recommended_quantize=4,
        default_guidance=1.0,
        supports_negative_prompt=True,
        ram_tier_gb=12.0,
        strengths=(
            "fast 6-step Qwen-Image 2.1 Turbo layout adherence",
            "clean multi-object spatial grounding",
        ),
        aliases=("qwen-image-21-turbo", "qwen-2.1-turbo"),
    ),
    "flux2-klein-4b": ImageModelSpec(
        family="flux2-klein-4b",
        mflux_model="flux2-klein-4b",
        hf_repo="black-forest-labs/FLUX.2-klein-4B",
        cached_hf_variants=(
            "mlx-community/flux2-klein-4b-8bit",
            "mflux-community/flux2-klein-4b-mflux-q8",
            "mlx-community/flux2-klein-4b-4bit",
            "mflux-community/flux2-klein-4b-mflux-q4",
            "black-forest-labs/FLUX.2-klein-4B",
        ),
        cli_command="mflux-generate-flux2",
        model_class="Flux2Klein",
        provider_tag="flux2-klein",
        recommended_steps=4,
        recommended_quantize=8,
        default_guidance=1.0,
        supports_negative_prompt=False,
        ram_tier_gb=4.5,
        strengths=(
            "sub-1.2s warm 512x512 generation on Apple Silicon",
            "3D diorama concept sheets & PBR material lighting",
            "clean 2x2 sprite grid separation",
        ),
        aliases=(
            "flux2-klein",
            "klein-4b",
            "mlx-community/flux2-klein-4b-8bit",
            "mflux-community/flux2-klein-4b-mflux-q8",
        ),
    ),
    "ideogram-4-fp8": ImageModelSpec(
        family="ideogram-4-fp8",
        mflux_model="ideogram-4-fp8",
        hf_repo="ideogram-ai/ideogram-4-fp8",
        cached_hf_variants=(
            "mflux-community/ideogram-4-mflux-q8",
            "mflux-community/ideogram-4-mflux-q4",
            "ideogram-ai/ideogram-4-fp8",
        ),
        cli_command="mflux-generate-ideogram4",
        model_class="Ideogram4",
        provider_tag="ideogram",
        recommended_steps=12,
        recommended_quantize=None,
        default_guidance=None,
        supports_negative_prompt=False,
        ram_tier_gb=14.0,
        strengths=(
            "vector-clean graphic design, icons, and emblems",
            "UI layout & poster composition",
            "native FP8 precision",
        ),
        aliases=(
            "ideogram",
            "ideogram4",
            "ideogram4-fp8",
            "ideogram-4",
            "mflux-community/ideogram-4-mflux-q8",
        ),
    ),
    "krea2": ImageModelSpec(
        family="krea2",
        mflux_model="krea2",
        hf_repo="krea/Krea-2-Turbo",
        cached_hf_variants=(
            "mflux-community/krea-2-turbo-mflux-q8",
            "mflux-community/krea-2-turbo-mflux-q4",
            "krea/Krea-2-Turbo",
        ),
        cli_command="mflux-generate-krea2",
        model_class="Krea2",
        provider_tag="krea",
        recommended_steps=8,
        recommended_quantize=8,
        default_guidance=1.0,
        supports_negative_prompt=True,
        ram_tier_gb=8.5,
        strengths=(
            "cinematic keyframe art & dramatic lighting",
            "rich organic & painterly surface textures",
        ),
        aliases=("krea", "krea-2", "mflux-community/krea-2-turbo-mflux-q8"),
    ),
    "fibo2": ImageModelSpec(
        family="fibo2",
        mflux_model="fibo2",
        hf_repo="briaai/Fibo-2.0-dev",
        cached_hf_variants=(
            "mflux-community/fibo-2-0-dev-mflux-q8",
            "briaai/Fibo-2.0-dev",
        ),
        cli_command="mflux-generate-fibo2",
        model_class="Fibo2",
        provider_tag="fibo",
        recommended_steps=12,
        recommended_quantize=8,
        default_guidance=None,
        supports_negative_prompt=True,
        ram_tier_gb=10.0,
        strengths=(
            "structured studio product & asset isolation",
            "clean flat-background separation for sprites",
        ),
        aliases=(
            "fibo-2",
            "fibo-2.0-dev",
            "mflux-community/fibo-2-0-dev-mflux-q8",
        ),
    ),
    "fibo": ImageModelSpec(
        family="fibo",
        mflux_model="fibo",
        hf_repo="briaai/FIBO",
        cached_hf_variants=("briaai/FIBO",),
        cli_command="mflux-generate-fibo",
        model_class="FIBO",
        provider_tag="fibo",
        recommended_steps=24,
        recommended_quantize=8,
        default_guidance=4.0,
        supports_negative_prompt=True,
        ram_tier_gb=10.0,
        strengths=("commercially licensed studio reference synthesis",),
        aliases=(),
    ),
    "ernie-image-turbo": ImageModelSpec(
        family="ernie-image-turbo",
        mflux_model="ernie-image-turbo",
        hf_repo="baidu/ERNIE-Image-Turbo",
        cached_hf_variants=(
            "mflux-community/ernie-image-turbo-mflux-q8",
            "mflux-community/ernie-image-turbo-mflux-q4",
            "baidu/ERNIE-Image-Turbo",
            "baidu/ERNIE-Image",
        ),
        cli_command="mflux-generate-ernie-image-turbo",
        model_class="ErnieImage",
        provider_tag="ernie-image",
        recommended_steps=8,
        recommended_quantize=8,
        default_guidance=1.0,
        supports_negative_prompt=True,
        ram_tier_gb=8.0,
        strengths=(
            "strong multi-grid & positional instruction grounding",
            "fast 8-step turbo inference",
        ),
        aliases=(
            "ernie-image",
            "mflux-community/ernie-image-turbo-mflux-q8",
        ),
    ),
    "qwen-image": ImageModelSpec(
        family="qwen-image",
        mflux_model="qwen-image",
        hf_repo="Qwen/Qwen-Image-2512",
        cached_hf_variants=(
            "filipstrand/Qwen-Image-mflux-6bit",
            "Qwen/Qwen-Image-2512",
        ),
        cli_command="mflux-generate-qwen",
        model_class="QwenImage",
        provider_tag="qwen-image",
        recommended_steps=20,
        recommended_quantize=4,
        default_guidance=4.0,
        supports_negative_prompt=True,
        ram_tier_gb=12.0,
        strengths=(
            "high-precision compositional & text rendering",
            "fine-grained prompt adherence",
        ),
        aliases=("qwen", "qwen-image-2512", "filipstrand/Qwen-Image-mflux-6bit"),
    ),
    "iris-3b": ImageModelSpec(
        family="iris-3b",
        mflux_model="iris-3b",
        hf_repo="speridlabs/iris-3b",
        cached_hf_variants=("speridlabs/iris-3b",),
        cli_command="mflux-generate-iris",
        model_class="Iris",
        provider_tag="iris",
        recommended_steps=4,
        recommended_quantize=8,
        default_guidance=None,
        supports_negative_prompt=True,
        ram_tier_gb=3.5,
        strengths=("ultra-compact 3B RAM footprint", "4-step rapid draft generation"),
        aliases=("iris", "iris-turbo"),
    ),
    "ming-image-design": ImageModelSpec(
        family="ming-image-design",
        mflux_model="ming-image-design",
        hf_repo="inclusionAI/Ming-Image-0.1-Design",
        cached_hf_variants=("inclusionAI/Ming-Image-0.1-Design",),
        cli_command="mflux-generate-ming",
        model_class="MingImage",
        provider_tag="ming-image",
        recommended_steps=12,
        recommended_quantize=8,
        default_guidance=1.0,
        supports_negative_prompt=False,
        ram_tier_gb=8.0,
        strengths=("UI layout, badges, HUD elements, and graphic design",),
        aliases=("ming", "ming-image", "ming-design"),
    ),
    "z-image": ImageModelSpec(
        family="z-image",
        mflux_model="z-image",
        hf_repo="Tongyi-MAI/Z-Image",
        cached_hf_variants=(
            "mflux-community/z-image-base-mflux-q8",
            "mflux-community/z-image-base-mflux-q4",
            "Tongyi-MAI/Z-Image",
        ),
        cli_command="mflux-generate-z-image",
        model_class="ZImage",
        provider_tag="z-image",
        recommended_steps=20,
        recommended_quantize=8,
        default_guidance=4.0,
        supports_negative_prompt=True,
        ram_tier_gb=7.0,
        strengths=("full CFG Z-Image base model with strong negative prompting",),
        aliases=("zimage",),
    ),
}

# Priority order on >= 48 GB Apple Silicon Macs: flagship SOTA models first when cached
_HIGH_RAM_AUTO_ORDER: tuple[str, ...] = (
    "flux3-image-klein",
    "flux2-klein-9b",
    "z-image-turbo",
    "qwen-image-2.1-turbo",
    "qwen-image-2.1",
    "ideogram-4-fp8",
    "krea2",
    "fibo2",
    "ernie-image-turbo",
    "flux2-klein-4b",
    "iris-3b",
    "ming-image-design",
    "qwen-image",
    "z-image",
    "fibo",
)

# Priority order on < 48 GB Macs: compact < 8 GB turbo models first
_COMPACT_RAM_AUTO_ORDER: tuple[str, ...] = (
    "flux2-klein-4b",
    "z-image-turbo",
    "iris-3b",
    "flux3-image-klein",
    "ernie-image-turbo",
    "krea2",
    "flux2-klein-9b",
    "qwen-image-2.1",
    "fibo2",
    "ideogram-4-fp8",
    "ming-image-design",
    "qwen-image-2.1-turbo",
    "qwen-image",
    "z-image",
    "fibo",
)

_ALIAS_INDEX: dict[str, str] = {}
for _canonical, _spec in SUPPORTED_IMAGE_MODELS.items():
    _ALIAS_INDEX[_canonical.lower()] = _canonical
    _ALIAS_INDEX[_spec.mflux_model.lower()] = _canonical
    _ALIAS_INDEX[_spec.hf_repo.lower()] = _canonical
    for _alias in _spec.aliases:
        _ALIAS_INDEX[_alias.lower()] = _canonical


def _detect_system_ram_gb() -> float:
    """Return physical system RAM in GiB via POSIX sysconf (fallback 64.0 GiB)."""
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if isinstance(pages, int) and isinstance(page_size, int) and pages > 0 and page_size > 0:
            return (pages * page_size) / float(1024**3)
    except (ValueError, OSError, AttributeError):
        pass
    return 64.0


def _default_hf_cache_dir() -> Path:
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return Path(os.environ["HUGGINGFACE_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _is_repo_cached(repo_id: str, hf_cache_dir: Path) -> bool:
    """Return True if `repo_id` has a complete, non-VLM-only diffusion snapshot in cache."""
    model_root = hf_cache_dir / f"models--{repo_id.replace('/', '--')}"
    blobs = model_root / "blobs"
    if blobs.is_dir():
        try:
            if any(p.name.endswith(".incomplete") for p in blobs.iterdir()):
                return False
        except OSError:
            return False

    snapshots = model_root / "snapshots"
    if not snapshots.is_dir():
        return False
    try:
        for sub in snapshots.iterdir():
            if not sub.is_dir() or not any(sub.iterdir()):
                continue
            # Guard against VLM-only prompt-upsampler (`-pup`) repos lacking `transformer/`
            # when real VLM processor configs are present without diffusion weights.
            if "-pup" in repo_id.lower():
                if (sub / "processor_config.json").exists() and not (
                    sub / "transformer"
                ).is_dir():
                    continue
            return True
    except OSError:
        return False
    return False


def _is_prequantized_repo(repo_id: str) -> bool:
    low = repo_id.lower()
    return any(tag in low for tag in _PREQUANT_TAGS)


def resolve_image_model(
    model_family: str | None = None,
    *,
    hf_cache_dir: Path | None = None,
    system_ram_gb: float | None = None,
    strict: bool = False,
) -> ResolvedImageModel:
    """Resolve `model_family` (or `APEX_IMAGE_MODEL` / `'auto'`) against local HF cache."""
    raw = (
        model_family
        if model_family is not None
        else os.environ.get("APEX_IMAGE_MODEL", "auto")
    )
    key = (raw or "auto").strip().lower()
    cache_root = hf_cache_dir if hf_cache_dir is not None else _default_hf_cache_dir()
    ram_gb = system_ram_gb if system_ram_gb is not None else _detect_system_ram_gb()

    if key in {"", "auto", "default"}:
        priority = (
            _HIGH_RAM_AUTO_ORDER if ram_gb >= 48.0 else _COMPACT_RAM_AUTO_ORDER
        )
        for candidate_key in priority:
            spec = SUPPORTED_IMAGE_MODELS[candidate_key]
            for repo_variant in spec.cached_hf_variants:
                if _is_repo_cached(repo_variant, cache_root):
                    use_path = None if repo_variant == spec.hf_repo else repo_variant
                    quant = (
                        None
                        if _is_prequantized_repo(repo_variant)
                        else spec.recommended_quantize
                    )
                    return ResolvedImageModel(
                        spec=spec,
                        model_path=use_path,
                        quantize=quant,
                        from_local_cache=True,
                    )
        fallback = SUPPORTED_IMAGE_MODELS["flux2-klein-4b"]
        return ResolvedImageModel(
            spec=fallback,
            model_path=None,
            quantize=fallback.recommended_quantize,
            from_local_cache=False,
        )

    canonical = _ALIAS_INDEX.get(key)
    if canonical is None:
        if strict:
            valid = ", ".join(sorted(SUPPORTED_IMAGE_MODELS))
            raise ValueError(
                f"Unknown image model family {raw!r}; supported: auto, {valid}"
            )
        fallback = SUPPORTED_IMAGE_MODELS["flux2-klein-4b"]
        return ResolvedImageModel(
            spec=fallback,
            model_path=None,
            quantize=fallback.recommended_quantize,
            from_local_cache=False,
        )

    spec = SUPPORTED_IMAGE_MODELS[canonical]
    for repo_variant in spec.cached_hf_variants:
        if _is_repo_cached(repo_variant, cache_root):
            use_path = None if repo_variant == spec.hf_repo else repo_variant
            quant = (
                None
                if _is_prequantized_repo(repo_variant)
                else spec.recommended_quantize
            )
            return ResolvedImageModel(
                spec=spec,
                model_path=use_path,
                quantize=quant,
                from_local_cache=True,
            )

    return ResolvedImageModel(
        spec=spec,
        model_path=None,
        quantize=spec.recommended_quantize,
        from_local_cache=False,
    )


def _load_pil() -> tuple[Any, Any] | None:
    """Lazily import `(PIL.Image, PIL.ImageOps)` or return `None` if unavailable."""
    try:
        from PIL import Image, ImageOps

        return Image, ImageOps
    except Exception:
        return None


def _load_aiohttp() -> Any | None:
    """Lazily import `aiohttp` or return `None` if unavailable."""
    try:
        import aiohttp

        return aiohttp
    except Exception:
        return None


def _png_dimensions(png_bytes: bytes) -> tuple[int, int]:
    """Extract `(width, height)` from a PNG IHDR chunk without Pillow."""
    if len(png_bytes) >= 24 and png_bytes[:8] == b"\x89PNG\r\n\x1a\n":
        w, h = struct.unpack(">II", png_bytes[16:24])
        return int(w), int(h)
    return 0, 0


def _join_prompt_clauses(clauses: list[str]) -> str:
    cleaned = [c.strip().strip(",") for c in clauses if c and c.strip().strip(",")]
    return ", ".join(cleaned)


def build_concept_sheet_prompt(
    subject_prompt: str,
    domain: str = "3d_scene",
    palette_hint: str = "",
) -> str:
    """Craft a studio-grade visual reference prompt tailored to `domain`."""
    subj = subject_prompt.strip()
    pal = palette_hint.strip()
    dom = domain.strip().lower()
    if dom in {"3d_scene", "3d", "threejs", "webgl", "diorama"}:
        return _join_prompt_clauses(
            [
                f"2x2 technical 3D turnaround & architectural diorama reference sheet of {subj}",
                "top-left panel full 3/4 hero isometric diorama view with complete closed silhouette",
                "top-right panel crisp side elevation profile showing exact lengthwise proportions and clean non-overlapping vertical spacing",
                "bottom-left panel front 3/4 bow/facade close-up showing closed seamless front geometry and symmetry",
                "bottom-right panel rear/upper detail, craftsmanship props, and lighting material palette study",
                "crisp architectural proportions, coherent 3D geometry across all four panels",
                pal,
                "no text watermark",
            ]
        )
    if dom in {"game_2d", "2d_game", "canvas_2d", "arcade", "platformer"}:
        return _join_prompt_clauses(
            [
                f"clean 2D game art keyframe & sprite style sheet for {subj}",
                pal,
                "crisp silhouette",
                "readable game shapes",
                "high contrast",
                "no text watermark",
            ]
        )
    return _join_prompt_clauses(
        [
            f"clean studio visual reference & layout concept sheet for {subj}",
            pal,
            "crisp geometry",
            "balanced composition",
            "high contrast",
            "no text watermark",
        ]
    )


def _normalize_role_entries(roles: list[dict[str, str]]) -> list[tuple[str, str]]:
    """Extract up to 4 `(role_id, description)` pairs from caller role dicts."""
    normalized: list[tuple[str, str]] = []
    seen: set[str] = set()
    for idx, entry in enumerate(roles[:4]):
        raw_id = (
            entry.get("role")
            or entry.get("id")
            or entry.get("name")
            or f"sprite_{idx}"
        ).strip()
        role_id = raw_id or f"sprite_{idx}"
        if role_id in seen:
            role_id = f"{role_id}_{idx}"
        seen.add(role_id)
        desc = (
            entry.get("description")
            or entry.get("prompt")
            or entry.get("label")
            or role_id
        ).strip()
        normalized.append((role_id, desc))
    return normalized


def build_sprite_grid_prompt(
    roles: list[dict[str, str]],
    style_hint: str = "crisp 2D arcade sprite",
) -> tuple[str, list[tuple[str, str]]]:
    """Craft a single-shot 2x2 chroma-key sprite grid prompt for up to 4 game roles."""
    entries = _normalize_role_entries(roles)
    if not entries:
        return "", []

    filler_defaults = [
        ("player", "main playable hero character"),
        ("enemy", "hostile arcade enemy creature"),
        ("collectible", "glowing collectible power-up gem"),
        ("obstacle", "solid hazard obstacle prop"),
    ]
    padded = list(entries)
    while len(padded) < 4:
        padded.append(filler_defaults[len(padded)])

    quad_labels = ("top-left", "top-right", "bottom-left", "bottom-right")
    quad_clauses = [
        f"{pos} quadrant shows a single isolated {desc}"
        for pos, (_rid, desc) in zip(quad_labels, padded, strict=True)
    ]
    style = style_hint.strip() or "crisp 2D arcade sprite"
    prompt = (
        f"2x2 grid of 4 separate isolated game sprites on a completely flat uniform "
        f"bright magenta (#FF00FF) chroma-key background, {style}; "
        + "; ".join(quad_clauses)
        + ". Wide empty magenta margin around every sprite, no grid lines, no borders, "
        "no drop shadows, no background scenery, no text, crisp clean edges"
    )
    return prompt, entries


def encode_png_to_jpeg_b64(
    png_bytes: bytes,
    *,
    quality: int = 82,
) -> tuple[str, str, int, int]:
    """Convert PNG bytes to compact RGB JPEG base64 (~25-45 KB at 512x512)."""
    pil = _load_pil()
    if pil is None:
        w, h = _png_dimensions(png_bytes)
        return "image/png", base64.b64encode(png_bytes).decode("ascii"), w, h

    Image, _ = pil
    with Image.open(io.BytesIO(png_bytes)) as im:
        rgb = im.convert("RGB")
        w, h = rgb.size
        buf = io.BytesIO()
        rgb.save(buf, format="JPEG", quality=quality, optimize=True)
        return "image/jpeg", base64.b64encode(buf.getvalue()).decode("ascii"), w, h


def _sample_corner_bg_rgb(
    rgb_pixels: Any,
    width: int,
    height: int,
) -> tuple[float, float, float]:
    """Estimate uniform background color from the 4 quadrant corners (3x3 patches)."""
    patch = min(3, width, height)
    coords: list[tuple[int, int]] = []
    for cy in (0, max(0, height - patch)):
        for cx in (0, max(0, width - patch)):
            for dy in range(patch):
                for dx in range(patch):
                    coords.append((cx + dx, cy + dy))

    rs = sorted(float(rgb_pixels[x, y][0]) for x, y in coords)
    gs = sorted(float(rgb_pixels[x, y][1]) for x, y in coords)
    bs = sorted(float(rgb_pixels[x, y][2]) for x, y in coords)
    mid = len(coords) // 2
    return rs[mid], gs[mid], bs[mid]


def remove_corner_background_rgba(
    image: Any,
    *,
    flood_tolerance: float = 44.0,
    chroma_tolerance: float = 54.0,
    feather_band: float = 16.0,
) -> Any:
    """Remove uniform corner background color into clean RGBA alpha transparency."""
    pil = _load_pil()
    if pil is None:
        return image
    Image, _ = pil

    rgba = image.convert("RGBA")
    width, height = rgba.size
    if width < 2 or height < 2:
        return rgba

    rgb = rgba.convert("RGB")
    px = rgb.load()
    bg_r, bg_g, bg_b = _sample_corner_bg_rgb(px, width, height)

    flood_sq = flood_tolerance * flood_tolerance
    chroma_sq = chroma_tolerance * chroma_tolerance
    outer_band = chroma_tolerance + max(1.0, feather_band)
    outer_sq = outer_band * outer_band

    def dist_sq_at(x: int, y: int) -> float:
        r, g, b = px[x, y]
        dr = r - bg_r
        dg = g - bg_g
        db = b - bg_b
        return dr * dr + dg * dg + db * db

    visited = bytearray(width * height)
    queue: deque[tuple[int, int]] = deque()

    def try_seed(sx: int, sy: int) -> None:
        idx = sy * width + sx
        if not visited[idx] and dist_sq_at(sx, sy) <= flood_sq:
            visited[idx] = 1
            queue.append((sx, sy))

    for x in range(width):
        try_seed(x, 0)
        try_seed(x, height - 1)
    for y in range(height):
        try_seed(0, y)
        try_seed(width - 1, y)

    while queue:
        cx, cy = queue.popleft()
        if cx > 0:
            try_seed(cx - 1, cy)
        if cx + 1 < width:
            try_seed(cx + 1, cy)
        if cy > 0:
            try_seed(cx, cy - 1)
        if cy + 1 < height:
            try_seed(cx, cy + 1)

    out = rgba.copy()
    out_px = out.load()
    opaque_count = 0

    for y in range(height):
        row_off = y * width
        for x in range(width):
            if visited[row_off + x]:
                r, g, b, _ = out_px[x, y]
                out_px[x, y] = (r, g, b, 0)
                continue

            d2 = dist_sq_at(x, y)
            if d2 <= chroma_sq:
                r, g, b, _ = out_px[x, y]
                out_px[x, y] = (r, g, b, 0)
                continue

            r, g, b, orig_a = out_px[x, y]
            if d2 < outer_sq and orig_a > 0:
                dist = d2**0.5
                frac = max(0.0, min(1.0, (dist - chroma_tolerance) / feather_band))
                new_a = int(round(orig_a * frac))
                if new_a <= 4:
                    out_px[x, y] = (r, g, b, 0)
                    continue
                af = new_a / 255.0
                inv = 1.0 - af
                ur = int(max(0.0, min(255.0, (r - inv * bg_r) / af)))
                ug = int(max(0.0, min(255.0, (g - inv * bg_g) / af)))
                ub = int(max(0.0, min(255.0, (b - inv * bg_b) / af)))
                out_px[x, y] = (ur, ug, ub, new_a)
                opaque_count += 1
            elif orig_a > 0:
                opaque_count += 1

    bbox = out.getbbox()
    if (
        opaque_count == 0
        or bbox is None
        or (bbox[2] - bbox[0]) < 2
        or (bbox[3] - bbox[1]) < 2
    ):
        return rgba
    return out


def slice_sprite_sheet_2x2(
    png_bytes: bytes,
    role_entries: list[tuple[str, str]],
    *,
    size: int = 128,
    inset: int = 2,
) -> dict[str, tuple[str, int, int]]:
    """Slice a 2x2 grid PNG into keyed, autocropped, centered `size x size` RGBA PNGs."""
    pil = _load_pil()
    if pil is None or not role_entries:
        return {}
    Image, _ = pil

    target = max(16, int(size))
    content_span = max(8, round(target * 0.88))

    with Image.open(io.BytesIO(png_bytes)) as sheet:
        rgba_sheet = sheet.convert("RGBA")
        w, h = rgba_sheet.size
        mid_x, mid_y = w // 2, h // 2
        pad_x = min(inset, max(0, mid_x // 8))
        pad_y = min(inset, max(0, mid_y // 8))

        boxes = [
            (pad_x, pad_y, mid_x - pad_x, mid_y - pad_y),
            (mid_x + pad_x, pad_y, w - pad_x, mid_y - pad_y),
            (pad_x, mid_y + pad_y, mid_x - pad_x, h - pad_y),
            (mid_x + pad_x, mid_y + pad_y, w - pad_x, h - pad_y),
        ]

        results: dict[str, tuple[str, int, int]] = {}
        for (role_id, _desc), box in zip(role_entries[:4], boxes, strict=False):
            quad = rgba_sheet.crop(box)
            keyed = remove_corner_background_rgba(quad)
            bbox = keyed.getbbox() or (0, 0, keyed.width, keyed.height)
            cropped = keyed.crop(bbox)

            scale = min(
                content_span / max(1, cropped.width),
                content_span / max(1, cropped.height),
            )
            new_w = max(1, round(cropped.width * scale))
            new_h = max(1, round(cropped.height * scale))
            resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

            canvas = Image.new("RGBA", (target, target), (0, 0, 0, 0))
            off_x = (target - new_w) // 2
            off_y = (target - new_h) // 2
            canvas.alpha_composite(resized, (off_x, off_y))

            buf = io.BytesIO()
            canvas.save(buf, format="PNG", optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            results[role_id] = (b64, target, target)

        return results


def _discover_repo_root() -> Path:
    """Locate repository root housing `.venv-flux` and `scripts/mflux_server.py`."""
    here = Path(__file__).resolve()
    candidates = [
        here.parents[2],
        here.parents[1],
        Path.cwd(),
    ]
    for cand in candidates:
        if (cand / "scripts" / "mflux_server.py").exists() or (
            cand / ".venv-flux" / "bin" / "python"
        ).exists():
            return cand
    return here.parents[2]


_SPAWNED_PROCS: list[subprocess.Popen[Any]] = []


def _cleanup_spawned_servers() -> None:
    for proc in list(_SPAWNED_PROCS):
        if proc is not None and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3.0)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
    _SPAWNED_PROCS.clear()


atexit.register(_cleanup_spawned_servers)


class VisualRefGenerator:
    """Async client & lifecycle manager for persistent multi-model `mflux_server.py`."""

    def __init__(
        self,
        *,
        model_family: str | None = None,
        server_url: str | None = None,
        host: str = DEFAULT_FLUX_HOST,
        port: int | None = None,
        repo_root: Path | str | None = None,
        hf_cache_dir: Path | str | None = None,
        startup_timeout_sec: float = DEFAULT_STARTUP_TIMEOUT_SEC,
        request_timeout_sec: float = DEFAULT_REQUEST_TIMEOUT_SEC,
    ) -> None:
        self._explicit_model_family = model_family
        self._explicit_server_url = server_url
        self.host = host
        self._explicit_port = port
        self._explicit_repo_root = repo_root is not None
        self.repo_root = (
            Path(repo_root).resolve() if repo_root is not None else _discover_repo_root()
        )
        self._hf_cache_dir = (
            Path(hf_cache_dir).expanduser() if hf_cache_dir is not None else None
        )
        self.startup_timeout_sec = startup_timeout_sec
        self.request_timeout_sec = request_timeout_sec

        self._server_lock = asyncio.Lock()
        self._gen_lock = asyncio.Lock()
        self._proc: subprocess.Popen[Any] | None = None
        self._log_handle: Any = None
        self._ever_connected: bool = False

    @property
    def resolved_model(self) -> ResolvedImageModel:
        """Resolve active `ImageModelSpec` and cached HF checkpoint dynamically."""
        return resolve_image_model(
            self._explicit_model_family,
            hf_cache_dir=self._hf_cache_dir,
            strict=False,
        )

    @property
    def provider_tag(self) -> str:
        """Short provider label stored in `ReferenceAsset.provider`."""
        return self.resolved_model.spec.provider_tag

    @property
    def port(self) -> int:
        if self._explicit_port is not None:
            return int(self._explicit_port)
        env_url = self._explicit_server_url or os.environ.get("APEX_FLUX_URL", "").strip()
        if env_url:
            parsed = urllib.parse.urlparse(env_url)
            if parsed.port:
                return int(parsed.port)
        return int(os.environ.get("APEX_FLUX_PORT", str(DEFAULT_FLUX_PORT)))

    @property
    def base_url(self) -> str:
        url = (
            self._explicit_server_url
            if self._explicit_server_url is not None
            else os.environ.get("APEX_FLUX_URL", "").strip()
        )
        if url:
            return url.rstrip("/")
        return f"http://{self.host}:{self.port}"

    def _has_explicit_url(self) -> bool:
        return bool(
            (self._explicit_server_url and self._explicit_server_url.strip())
            or os.environ.get("APEX_FLUX_URL", "").strip()
        )

    def _is_local_endpoint(self) -> bool:
        parsed = urllib.parse.urlparse(self.base_url)
        return (parsed.hostname or "").lower() in {"127.0.0.1", "localhost", "::1"}

    def _shared_flux_venv_dir(self) -> Path:
        return Path.home() / "Library" / "Application Support" / "ApexSwarm" / ".venv-flux"

    def _flux_python_path(self) -> Path:
        override = os.environ.get("NEXTLM_FLUX_PYTHON", "").strip()
        if override:
            return Path(override).expanduser()
        primary = self.repo_root / ".venv-flux" / "bin" / "python"
        if getattr(self, "_explicit_repo_root", False):
            return primary
        candidates = [
            primary,
            self._shared_flux_venv_dir() / "bin" / "python",
            Path.home() / "Documents" / "next-lm_v1.0" / ".venv-flux" / "bin" / "python",
            Path.home() / "next-lm_v1.0" / ".venv-flux" / "bin" / "python",
        ]
        for cand in candidates:
            if cand.exists():
                return cand
        return primary

    def _server_script_path(self) -> Path:
        primary = self.repo_root / "scripts" / "mflux_server.py"
        if getattr(self, "_explicit_repo_root", False):
            return primary
        here = Path(__file__).resolve()
        candidates = [
            primary,
            here.parents[1] / "scripts" / "mflux_server.py",
            here.parents[2] / "scripts" / "mflux_server.py",
            Path.home() / "Documents" / "next-lm_v1.0" / "ApexSwarm" / "scripts" / "mflux_server.py",
            Path.home() / "next-lm_v1.0" / "ApexSwarm" / "scripts" / "mflux_server.py",
        ]
        for cand in candidates:
            if cand.exists():
                return cand
        return primary

    async def ensure_flux_installed(
        self,
        on_progress: Any = None,
        min_free_gb: float | None = None,
    ) -> tuple[bool, str]:
        """Auto-install isolated `.venv-flux` (`mflux` + `Pillow`) on Apple Silicon if free disk space allows."""
        import platform
        import shutil
        import sys as _sys

        if self.is_available():
            return True, "already_available"
        if not self._is_enabled():
            return False, "flux_disabled"
        if os.environ.get("APEX_FLUX_AUTO_INSTALL", "1").strip().lower() in _DISABLED_VALUES:
            return False, "auto_install_disabled"
        if os.environ.get("PYTEST_CURRENT_TEST"):
            return False, "skipped_in_pytest"
        if _sys.platform != "darwin" or platform.machine().lower() not in ("arm64", "aarch64"):
            return False, "apple_silicon_required"
        if not self._server_script_path().exists():
            return False, "mflux_server_script_missing"

        req_gb = float(min_free_gb if min_free_gb is not None else os.environ.get("APEX_FLUX_MIN_FREE_GB", "12"))
        venv_dir = self._shared_flux_venv_dir()
        venv_dir.parent.mkdir(parents=True, exist_ok=True)
        free_gb = shutil.disk_usage(str(venv_dir.parent)).free / (1024 ** 3)
        if free_gb < req_gb:
            return False, f"Espacio libre insuficiente ({free_gb:.1f} GB < {req_gb:.0f} GB requeridos para mflux + modelo)."

        if not hasattr(self, "_install_lock") or self._install_lock is None:
            self._install_lock = asyncio.Lock()

        async with self._install_lock:
            if self.is_available():
                return True, "already_available"
            if callable(on_progress):
                msg = (
                    f"[ApexSwarm · Auto-Install] Generador de imágenes local (mflux) no encontrado. "
                    f"Espacio libre: {free_gb:.1f} GB — instalando automáticamente en {venv_dir} (solo la primera vez)...\n"
                )
                r = on_progress(msg)
                if asyncio.iscoroutine(r):
                    await r

            sys_py = _sys.executable if _sys.version_info >= (3, 10) else (shutil.which("python3.12") or shutil.which("python3.11") or shutil.which("python3") or _sys.executable)
            try:
                p1 = await asyncio.create_subprocess_exec(
                    sys_py, "-m", "venv", str(venv_dir),
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                )
                _, err1 = await asyncio.wait_for(p1.communicate(), timeout=120)
                if p1.returncode != 0:
                    return False, f"venv creation failed: {err1.decode(errors='ignore')[:200]}"

                vpy = str(venv_dir / "bin" / "python")
                p2 = await asyncio.create_subprocess_exec(
                    vpy, "-m", "pip", "install", "--quiet", "--upgrade", "pip", "wheel", "mflux>=0.16", "Pillow",
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE,
                )
                _, err2 = await asyncio.wait_for(p2.communicate(), timeout=420)
                if p2.returncode != 0:
                    return False, f"mflux pip install failed: {err2.decode(errors='ignore')[:260]}"

                if callable(on_progress):
                    r2 = on_progress("[ApexSwarm · Auto-Install] ✓ mflux instalado correctamente. Generando imagen...\n")
                    if asyncio.iscoroutine(r2):
                        await r2
                return self.is_available(), ("installed" if self.is_available() else "install_verify_failed")
            except Exception as exc:
                return False, f"auto-install error: {exc}"

    def _is_enabled(self) -> bool:
        flag = os.environ.get("APEX_FLUX_ENABLED", "1").strip().lower()
        return flag not in _DISABLED_VALUES

    def is_available(self) -> bool:
        """Return True if enabled and either `APEX_FLUX_URL` or `.venv-flux` exists."""
        if not self._is_enabled():
            return False
        if _load_aiohttp() is None:
            return False
        if self._has_explicit_url():
            return True
        return self._flux_python_path().exists() and self._server_script_path().exists()

    def _warm_daemon_enabled(self) -> bool:
        flag = os.environ.get("APEX_FLUX_WARM_DAEMON", "1").strip().lower()
        return flag not in _DISABLED_VALUES

    async def _probe_health(self, timeout_sec: float = 2.0) -> bool:
        aiohttp = _load_aiohttp()
        if aiohttp is None:
            return False
        timeout = aiohttp.ClientTimeout(total=timeout_sec)
        try:
            async with aiohttp.ClientSession(timeout=timeout) as session:
                async with session.get(f"{self.base_url}/health") as resp:
                    if resp.status != 200:
                        return False
                    payload = await resp.json()
                    healthy = bool(
                        payload.get("status") == "ok"
                        or (payload.get("ok") and payload.get("ready"))
                    )
                    if healthy:
                        self._ever_connected = True
                    return healthy
        except Exception:
            return False

    async def ensure_server(self) -> bool:
        """Ensure `mflux_server.py` is healthy on `base_url`, spawning lazily if local."""
        if not self.is_available():
            return False

        async with self._server_lock:
            if await self._probe_health(timeout_sec=1.5):
                return True

            flux_py = self._flux_python_path()
            server_script = self._server_script_path()
            if not (
                self._is_local_endpoint()
                and flux_py.exists()
                and server_script.exists()
            ):
                return False

            if self._proc is None or self._proc.poll() is not None:
                resolved = self.resolved_model
                cmd = [
                    str(flux_py),
                    str(server_script),
                    "--model",
                    resolved.spec.mflux_model,
                    "--quantize",
                    str(resolved.quantize if resolved.quantize is not None else 0),
                    "--host",
                    self.host,
                    "--port",
                    str(self.port),
                ]
                if resolved.model_path:
                    cmd.extend(["--model-path", resolved.model_path])

                mlx_cache = os.environ.get("NEXTLM_FLUX_MLX_CACHE_GB", "").strip()
                if mlx_cache:
                    cmd.extend(["--mlx-cache-limit-gb", mlx_cache])

                log_path = (
                    Path(tempfile.gettempdir()) / f"apex_mflux_server_{self.port}.log"
                )
                try:
                    if self._log_handle is not None:
                        try:
                            self._log_handle.close()
                        except Exception:
                            pass
                    self._log_handle = log_path.open("ab")
                    env = os.environ.copy()
                    if resolved.from_local_cache:
                        env.setdefault("HF_HUB_OFFLINE", "1")
                    self._proc = subprocess.Popen(
                        cmd,
                        stdout=self._log_handle,
                        stderr=subprocess.STDOUT,
                        env=env,
                    )
                    _SPAWNED_PROCS.append(self._proc)
                    self._ever_connected = True
                except OSError:
                    self._proc = None
                    return False

            eff_startup_timeout = self.startup_timeout_sec
            if (
                not self.resolved_model.from_local_cache
                and not os.environ.get("PYTEST_CURRENT_TEST")
                and eff_startup_timeout >= DEFAULT_STARTUP_TIMEOUT_SEC
            ):
                eff_startup_timeout = max(eff_startup_timeout, 600.0)
            deadline = time.monotonic() + eff_startup_timeout
            while time.monotonic() < deadline:
                if self._proc is not None and self._proc.poll() is not None:
                    return False
                if await self._probe_health(timeout_sec=1.5):
                    return True
                await asyncio.sleep(0.25)

            return False

    async def _request_image_png(
        self,
        *,
        prompt: str,
        width: int,
        height: int,
        steps: int,
        seed: int,
        negative_prompt: str | None = None,
    ) -> tuple[bytes, float] | None:
        """Serialize a single `/generate` request and return `(png_bytes, elapsed_sec)`."""
        if not await self.ensure_server():
            return None
        aiohttp = _load_aiohttp()
        if aiohttp is None:
            return None

        resolved = self.resolved_model
        eff_steps = steps if steps > 0 else resolved.spec.recommended_steps

        async with self._gen_lock:
            t0 = time.perf_counter()
            with tempfile.TemporaryDirectory(prefix="apex_flux_") as tmp_dir:
                out_file = Path(tmp_dir) / "gen.png"
                is_local = self._is_local_endpoint()
                payload: dict[str, Any] = {
                    "prompt": prompt,
                    "seed": int(seed),
                    "steps": int(eff_steps),
                    "width": int(width),
                    "height": int(height),
                    "model": resolved.spec.mflux_model,
                }
                if resolved.model_path:
                    payload["model_path"] = resolved.model_path
                if resolved.spec.default_guidance is not None:
                    payload["guidance"] = resolved.spec.default_guidance
                if negative_prompt and resolved.spec.supports_negative_prompt:
                    payload["negative_prompt"] = negative_prompt
                if is_local:
                    payload["output"] = str(out_file)
                else:
                    payload["return_b64"] = True

                timeout = aiohttp.ClientTimeout(total=self.request_timeout_sec)
                try:
                    async with aiohttp.ClientSession(timeout=timeout) as session:
                        async with session.post(
                            f"{self.base_url}/generate",
                            json=payload,
                        ) as resp:
                            if resp.status != 200:
                                return None
                            data = await resp.json()
                except Exception:
                    return None

                if not data.get("ok"):
                    return None

                png_bytes: bytes | None = None
                if data.get("png_b64"):
                    try:
                        png_bytes = base64.b64decode(data["png_b64"])
                    except Exception:
                        png_bytes = None
                elif out_file.exists():
                    png_bytes = out_file.read_bytes()
                elif data.get("output") and Path(str(data["output"])).exists():
                    png_bytes = Path(str(data["output"])).read_bytes()

                if not png_bytes:
                    return None
                elapsed = time.perf_counter() - t0
                return png_bytes, elapsed

    async def generate_svg_grid_reference(
        self,
        subject_prompt: str,
        viewbox_w: int = 1000,
        viewbox_h: int = 700,
        width: int = 768,
        height: int = 544,
        steps: int = 4,
        seed: int = 42,
    ) -> dict[str, Any] | None:
        """Synthesize a single-frame vector-style reference + 0..1000x0..700 coordinate ruler grid, then free Metal RAM."""
        if not subject_prompt or not subject_prompt.strip() or not self.is_available():
            return None
        clean_subj = " ".join(subject_prompt.strip().split())[:420]
        art_prompt = (
            f"Full-bleed edge-to-edge flat vector illustration of {clean_subj}, filling 100% of the canvas from edge to edge with NO border, NO margin, and NO rounded frame. "
            "Single unified scene (NOT a split grid or multi-panel sheet), crisp clean flat color shapes, sharp silhouette separation, "
            "natural lifelike daylight colors, zero text or labels."
        )
        try:
            res = await self._request_image_png(
                prompt=art_prompt,
                width=width,
                height=height,
                steps=steps,
                seed=seed,
                negative_prompt="split screen, 2x2 grid, multiple panels, text, watermark, blurry, muddy brown monochrome",
            )
            await self.release_metal_memory()
            if res is None:
                return None
            png_bytes, elapsed = res
            try:
                from PIL import Image, ImageDraw
            except Exception:
                mime, b64, _, _ = encode_png_to_jpeg_b64(png_bytes, quality=84)
                return {"clean_data_url": f"data:{mime};base64,{b64}", "grid_data_url": f"data:{mime};base64,{b64}", "png_bytes": png_bytes, "samples": [], "elapsed_sec": elapsed}
            import io as _io, base64 as _b64
            with Image.open(_io.BytesIO(png_bytes)) as raw_im:
                rgb_im = raw_im.convert("RGB")
                im_w, im_h = rgb_im.size
                # Sample a 5x3 grid of natural hex colors across the image
                samples: list[str] = []
                for gy in (0.15, 0.50, 0.85):
                    row_s = []
                    for gx in (0.18, 0.38, 0.50, 0.65, 0.82):
                        px_r, px_g, px_b = rgb_im.getpixel((min(im_w - 1, int(gx * im_w)), min(im_h - 1, int(gy * im_h))))
                        row_s.append(f"({int(gx*viewbox_w)},{int(gy*viewbox_h)})=#{px_r:02x}{px_g:02x}{px_b:02x}")
                    samples.append(", ".join(row_s))
                clean_buf = _io.BytesIO()
                rgb_im.save(clean_buf, format="JPEG", quality=85)
                clean_b64 = _b64.b64encode(clean_buf.getvalue()).decode("ascii")

                grid_im = rgb_im.copy().convert("RGBA")
                overlay = Image.new("RGBA", grid_im.size, (0, 0, 0, 0))
                draw = ImageDraw.Draw(overlay)
                for vx in range(100, viewbox_w, 100):
                    x_px = int(round(vx / viewbox_w * im_w))
                    draw.line([(x_px, 0), (x_px, im_h)], fill=(255, 255, 255, 92), width=1)
                    draw.line([(x_px + 1, 0), (x_px + 1, im_h)], fill=(0, 0, 0, 72), width=1)
                    draw.rectangle([x_px + 2, 2, x_px + 28, 14], fill=(0, 0, 0, 155))
                    draw.text((x_px + 4, 3), str(vx), fill=(255, 255, 255, 235))
                for vy in range(100, viewbox_h, 100):
                    y_px = int(round(vy / viewbox_h * im_h))
                    draw.line([(0, y_px), (im_w, y_px)], fill=(255, 255, 255, 92), width=1)
                    draw.line([(0, y_px + 1), (im_w, y_px + 1)], fill=(0, 0, 0, 72), width=1)
                    draw.rectangle([2, y_px + 2, 28, y_px + 14], fill=(0, 0, 0, 155))
                    draw.text((4, y_px + 3), str(vy), fill=(255, 255, 255, 235))
                comp = Image.alpha_composite(grid_im, overlay).convert("RGB")
                grid_buf = _io.BytesIO()
                comp.save(grid_buf, format="JPEG", quality=86)
                grid_b64 = _b64.b64encode(grid_buf.getvalue()).decode("ascii")
                return {
                    "clean_data_url": f"data:image/jpeg;base64,{clean_b64}",
                    "grid_data_url": f"data:image/jpeg;base64,{grid_b64}",
                    "png_bytes": png_bytes,
                    "samples": samples,
                    "elapsed_sec": round(float(elapsed), 3),
                }
        except Exception:
            try:
                await self.release_metal_memory()
            except Exception:
                pass
            return None

    async def generate_concept_sheet(
        self,
        subject_prompt: str,
        domain: str = "3d_scene",
        palette_hint: str = "",
        width: int = 512,
        height: int = 512,
        steps: int = 4,
        seed: int = 42,
    ) -> ReferenceAsset | None:
        """Generate a compact JPEG reference concept sheet (~25-45 KB base64)."""
        if not subject_prompt or not subject_prompt.strip():
            return None
        if not self.is_available():
            return None
        try:
            crafted = build_concept_sheet_prompt(
                subject_prompt=subject_prompt,
                domain=domain,
                palette_hint=palette_hint,
            )
            res = await self._request_image_png(
                prompt=crafted,
                width=width,
                height=height,
                steps=steps,
                seed=seed,
            )
            if res is None:
                return None
            png_bytes, elapsed = res
            mime, b64, out_w, out_h = encode_png_to_jpeg_b64(png_bytes, quality=82)
            return ReferenceAsset(
                role="concept_sheet",
                kind="concept_sheet",
                mime=mime,
                data_b64=b64,
                width=out_w or width,
                height=out_h or height,
                prompt=crafted,
                elapsed_sec=round(elapsed, 3),
                provider=self.provider_tag,
            )
        except Exception:
            return None

    async def generate_sprite_pack(
        self,
        roles: list[dict[str, str]],
        style_hint: str = "crisp 2D arcade sprite",
        size: int = 128,
        steps: int = 4,
        seed: int = 100,
    ) -> dict[str, ReferenceAsset]:
        """Generate up to 4 transparent RGBA sprites in ONE 512x512 2x2 grid call."""
        if not roles or not self.is_available() or _load_pil() is None:
            return {}
        try:
            grid_prompt, entries = build_sprite_grid_prompt(
                roles=roles,
                style_hint=style_hint,
            )
            if not entries:
                return {}
            res = await self._request_image_png(
                prompt=grid_prompt,
                width=512,
                height=512,
                steps=steps,
                seed=seed,
                negative_prompt="grid lines, borders, picture frame, text, watermark, drop shadow",
            )
            if res is None:
                return {}
            png_bytes, elapsed = res
            sliced = slice_sprite_sheet_2x2(png_bytes, entries, size=size)
            per_sprite_sec = round(elapsed / max(1, len(sliced)), 3)
            provider = self.provider_tag

            assets: dict[str, ReferenceAsset] = {}
            for role_id, desc in entries:
                if role_id not in sliced:
                    continue
                b64, out_w, out_h = sliced[role_id]
                assets[role_id] = ReferenceAsset(
                    role=role_id,
                    kind="sprite",
                    mime="image/png",
                    data_b64=b64,
                    width=out_w,
                    height=out_h,
                    prompt=f"{style_hint}: {desc}",
                    elapsed_sec=per_sprite_sec,
                    provider=provider,
                )
            return assets
        except Exception:
            return {}

    async def generate_image(
        self,
        prompt: str,
        *,
        width: int = 1024,
        height: int = 1024,
        steps: int = 0,
        seed: int | None = None,
        negative_prompt: str | None = None,
        release_after: bool = True,
    ) -> ReferenceAsset | None:
        """Generate a standalone raster PNG image via `mflux_server.py` and optionally unload Metal RAM."""
        clean_prompt = str(prompt or "").strip()
        if not clean_prompt or not self.is_available():
            return None
        resolved = self.resolved_model
        w = max(256, min(2048, int(width)))
        h = max(256, min(2048, int(height)))
        eff_seed = int(seed) if seed is not None else int(time.time() * 1000) % 2_147_483_647
        try:
            res = await self._request_image_png(
                prompt=clean_prompt,
                width=w,
                height=h,
                steps=int(steps),
                seed=eff_seed,
                negative_prompt=negative_prompt,
            )
            if res is None:
                return None
            png_bytes, elapsed = res
            out_w, out_h = _png_dimensions(png_bytes)
            b64 = base64.b64encode(png_bytes).decode("ascii")
            return ReferenceAsset(
                role="generated_image",
                kind="image",
                mime="image/png",
                data_b64=b64,
                width=out_w or w,
                height=out_h or h,
                prompt=clean_prompt,
                elapsed_sec=elapsed,
                provider=resolved.spec.provider_tag,
            )
        except Exception:
            return None
        finally:
            if release_after and os.environ.get("APEX_FLUX_RELEASE_AFTER_GEN", "1").strip().lower() not in (
                "0",
                "false",
                "no",
                "off",
            ):
                await self.release_metal_memory()

    async def release_metal_memory(self, timeout_sec: float = 3.0) -> bool:
        """Unload Metal weights via `POST /unload` keeping Python warm; fallback to `aclose(force_kill=True)`."""
        aiohttp = _load_aiohttp()
        if aiohttp is not None:
            timeout = aiohttp.ClientTimeout(total=timeout_sec)
            try:
                async with self._gen_lock:
                    async with aiohttp.ClientSession(timeout=timeout) as session:
                        async with session.post(
                            f"{self.base_url}/unload",
                            json={},
                        ) as resp:
                            if resp.status == 200:
                                data = await resp.json()
                                if (
                                    data.get("status") == "unloaded"
                                    or data.get("loaded") is False
                                ):
                                    return True
            except Exception:
                pass
        await self.aclose(force_kill=True)
        return False

    def close(self) -> None:
        """Terminate any child `mflux_server.py` spawned by this instance."""
        proc, self._proc = self._proc, None
        if proc is not None:
            try:
                _SPAWNED_PROCS.remove(proc)
            except ValueError:
                pass
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5.0)
                except subprocess.TimeoutExpired:
                    proc.kill()
        if self._log_handle is not None:
            try:
                self._log_handle.close()
            except Exception:
                pass
            self._log_handle = None

    async def aclose(
        self,
        *,
        force_kill: bool = False,
        terminate: bool = False,
    ) -> None:
        """Release Metal weights (keeping warm daemon when `APEX_FLUX_WARM_DAEMON=1`) or terminate child server."""
        if (
            not force_kill
            and not terminate
            and self._warm_daemon_enabled()
            and (
                self._ever_connected
                or self._has_explicit_url()
                or (self._proc is not None and self._proc.poll() is None)
            )
        ):
            await self.release_metal_memory()
            return
        await asyncio.to_thread(self.close)
