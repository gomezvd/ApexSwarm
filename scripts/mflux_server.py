#!/usr/bin/env python3
"""Persistent multi-model MFLUX generation server (runs inside .venv-flux).

Supports mflux 0.24+ late-2026 SOTA image models:
  - flux3-image-klein (Flux3Klein)
  - flux2-klein-4b / flux2-klein-9b / flux2-klein-9b-kv (Flux2Klein)
  - z-image-turbo / z-image (ZImageTurbo / ZImage)
  - qwen-image-2.1-turbo / qwen-image-2.1 / qwen-image (QwenImage21 / QwenImage)
  - ideogram-4-fp8 (Ideogram4)
  - krea2 (Krea2)
  - fibo2 / fibo (Fibo2 / FIBO)
  - ernie-image-turbo / ernie-image (ErnieImage)
  - iris-3b (Iris)
  - ming-image-design (MingImage)
  - schnell / dev (Flux1)

Loads the active model ONCE and serves generation requests serially over localhost HTTP
(MLX Metal generation is single-GPU serial). Automatically prefers already-cached local
HuggingFace Hub pre-quantized checkpoints (ignoring mid-download `.incomplete` blobs
and VLM-only `-pup` prompt upsamplers).
"""
from __future__ import annotations

import argparse
import base64
import gc
import io
import json
import os
from pathlib import Path
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

_MODEL: Any = None
_MODEL_NAME: str | None = None
_MODEL_FAMILY: str | None = None
_MODEL_PATH: str | None = None
_MODEL_QUANTIZE: int | None = None
_CONFIGURED_MODEL_NAME: str = "flux2-klein-4b"
_CONFIGURED_MODEL_PATH: str | None = None
_CONFIGURED_QUANTIZE: int | None = 8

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

# Canonical alias -> (family_driver, mflux_config_alias, cached_variant_repos)
_FAMILY_ALIASES: dict[str, tuple[str, str, tuple[str, ...]]] = {
    # FLUX.3 Image Klein
    "flux3-image-klein": (
        "flux3",
        "flux3-image-klein",
        (
            "mlx-community/flux-3-image-klein-8bit",
            "mlx-community/flux-3-image-klein-4bit",
            "mlx-community/flux-3-image-klein-bf16",
        ),
    ),
    "flux3-klein": (
        "flux3",
        "flux3-image-klein",
        (
            "mlx-community/flux-3-image-klein-8bit",
            "mlx-community/flux-3-image-klein-4bit",
            "mlx-community/flux-3-image-klein-bf16",
        ),
    ),
    "flux3": (
        "flux3",
        "flux3-image-klein",
        (
            "mlx-community/flux-3-image-klein-8bit",
            "mlx-community/flux-3-image-klein-4bit",
            "mlx-community/flux-3-image-klein-bf16",
        ),
    ),
    "mlx-community/flux-3-image-klein-bf16": (
        "flux3",
        "flux3-image-klein",
        ("mlx-community/flux-3-image-klein-bf16",),
    ),
    # FLUX.2 Klein 4B / 9B
    "flux2-klein-4b": (
        "flux2",
        "flux2-klein-4b",
        (
            "mlx-community/flux2-klein-4b-8bit",
            "mflux-community/flux2-klein-4b-mflux-q8",
            "mlx-community/flux2-klein-4b-4bit",
            "mflux-community/flux2-klein-4b-mflux-q4",
        ),
    ),
    "flux2-klein": (
        "flux2",
        "flux2-klein-4b",
        (
            "mlx-community/flux2-klein-4b-8bit",
            "mflux-community/flux2-klein-4b-mflux-q8",
            "mlx-community/flux2-klein-4b-4bit",
        ),
    ),
    "klein-4b": ("flux2", "flux2-klein-4b", ("mlx-community/flux2-klein-4b-8bit",)),
    "mlx-community/flux2-klein-4b-8bit": (
        "flux2",
        "flux2-klein-4b",
        ("mlx-community/flux2-klein-4b-8bit",),
    ),
    "flux2-klein-9b": (
        "flux2",
        "flux2-klein-9b",
        (
            "mflux-community/flux2-klein-9b-mflux-q8",
            "mlx-community/flux2-klein-9b-8bit",
            "mflux-community/flux2-klein-9b-mflux-q4",
            "mlx-community/flux2-klein-9b-4bit",
        ),
    ),
    "klein-9b": (
        "flux2",
        "flux2-klein-9b",
        (
            "mflux-community/flux2-klein-9b-mflux-q8",
            "mlx-community/flux2-klein-9b-8bit",
        ),
    ),
    "flux2-klein-9b-kv": (
        "flux2",
        "flux2-klein-9b-kv",
        (
            "mflux-community/flux2-klein-9b-kv-mflux-q8",
            "mflux-community/flux2-klein-9b-kv-mflux-q4",
        ),
    ),
    # Tongyi Z-Image
    "z-image-turbo": (
        "z_image_turbo",
        "z-image-turbo",
        (
            "mflux-community/z-image-turbo-mflux-q8",
            "mflux-community/z-image-turbo-mflux-q4",
            "filipstrand/Z-Image-Turbo-mflux-4bit",
        ),
    ),
    "zimage-turbo": (
        "z_image_turbo",
        "z-image-turbo",
        (
            "mflux-community/z-image-turbo-mflux-q8",
            "filipstrand/Z-Image-Turbo-mflux-4bit",
        ),
    ),
    "filipstrand/z-image-turbo-mflux-4bit": (
        "z_image_turbo",
        "z-image-turbo",
        ("filipstrand/Z-Image-Turbo-mflux-4bit",),
    ),
    "z-image": (
        "z_image",
        "z-image",
        (
            "mflux-community/z-image-base-mflux-q8",
            "mflux-community/z-image-base-mflux-q4",
        ),
    ),
    "zimage": ("z_image", "z-image", ()),
    # Qwen Image 2.1 & 2512
    "qwen-image-2.1-turbo": ("qwen21", "qwen-image-2.1-turbo", ()),
    "qwen-image-21-turbo": ("qwen21", "qwen-image-2.1-turbo", ()),
    "qwen-2.1-turbo": ("qwen21", "qwen-image-2.1-turbo", ()),
    "qwen-image-2.1": (
        "qwen21",
        "qwen-image-2.1",
        ("mlx-community/Qwen-Image-2.1-mflux-q4",),
    ),
    "qwen-image-21": (
        "qwen21",
        "qwen-image-2.1",
        ("mlx-community/Qwen-Image-2.1-mflux-q4",),
    ),
    "mlx-community/qwen-image-2.1-mflux-q4": (
        "qwen21",
        "qwen-image-2.1",
        ("mlx-community/Qwen-Image-2.1-mflux-q4",),
    ),
    "qwen-image": (
        "qwen",
        "qwen-image",
        ("filipstrand/Qwen-Image-mflux-6bit",),
    ),
    "qwen-image-2512": ("qwen", "qwen-image", ()),
    # Ideogram 4
    "ideogram-4-fp8": (
        "ideogram4",
        "ideogram-4-fp8",
        (
            "mflux-community/ideogram-4-mflux-q8",
            "mflux-community/ideogram-4-mflux-q4",
        ),
    ),
    "ideogram4-fp8": (
        "ideogram4",
        "ideogram-4-fp8",
        ("mflux-community/ideogram-4-mflux-q8",),
    ),
    "ideogram4": (
        "ideogram4",
        "ideogram-4-fp8",
        ("mflux-community/ideogram-4-mflux-q8",),
    ),
    "ideogram": (
        "ideogram4",
        "ideogram-4-fp8",
        ("mflux-community/ideogram-4-mflux-q8",),
    ),
    # Krea 2
    "krea2": (
        "krea2",
        "krea2",
        (
            "mflux-community/krea-2-turbo-mflux-q8",
            "mflux-community/krea-2-turbo-mflux-q4",
        ),
    ),
    "krea-2": ("krea2", "krea2", ("mflux-community/krea-2-turbo-mflux-q8",)),
    "krea": ("krea2", "krea2", ("mflux-community/krea-2-turbo-mflux-q8",)),
    # Bria Fibo 2 & FIBO
    "fibo2": ("fibo2", "fibo2", ("mflux-community/fibo-2-0-dev-mflux-q8",)),
    "fibo-2.0-dev": ("fibo2", "fibo2", ("mflux-community/fibo-2-0-dev-mflux-q8",)),
    "fibo": ("fibo", "fibo", ()),
    # Baidu ERNIE-Image
    "ernie-image-turbo": (
        "ernie_image",
        "ernie-image-turbo",
        (
            "mflux-community/ernie-image-turbo-mflux-q8",
            "mflux-community/ernie-image-turbo-mflux-q4",
        ),
    ),
    "ernie-image": (
        "ernie_image",
        "ernie-image",
        ("mflux-community/ernie-image-base-mflux-q8",),
    ),
    # Iris 3B
    "iris-3b": ("iris", "iris-3b", ()),
    "iris": ("iris", "iris-3b", ()),
    # Ming Image Design
    "ming-image-design": ("ming_image", "ming-image-design", ()),
    "ming-image": ("ming_image", "ming-image-design", ()),
    "ming": ("ming_image", "ming-image-design", ()),
    # FLUX.1 Schnell / Dev
    "schnell": ("flux1", "schnell", ()),
    "dev": ("flux1", "dev", ()),
}


def _hf_cache_root() -> Path:
    if os.environ.get("HUGGINGFACE_HUB_CACHE"):
        return Path(os.environ["HUGGINGFACE_HUB_CACHE"]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def _is_prequantized(repo_id: str) -> bool:
    low = repo_id.lower()
    return any(tag in low for tag in _PREQUANT_TAGS)


def _is_hf_repo_cached(repo_id: str) -> bool:
    model_root = _hf_cache_root() / f"models--{repo_id.replace('/', '--')}"
    blobs = model_root / "blobs"
    if blobs.is_dir():
        try:
            if any(p.name.endswith(".incomplete") for p in blobs.iterdir()):
                return False
        except OSError:
            return False
    folder = model_root / "snapshots"
    if not folder.is_dir():
        return False
    for child in folder.iterdir():
        if not child.is_dir() or not any(child.iterdir()):
            continue
        if "-pup" in repo_id.lower() and not (child / "transformer").is_dir():
            continue
        return True
    return False


def _resolve_model_target(
    model_name: str,
    quantize: int | None,
    model_path: str | None = None,
) -> tuple[str, str, str | None, int | None]:
    """Return `(driver, mflux_config_name, resolved_model_path, resolved_quantize)`."""
    key = model_name.strip().lower()
    driver, cfg_name, prequant_candidates = _FAMILY_ALIASES.get(
        key, ("flux2", model_name, ())
    )
    eff_q = None if (quantize is not None and quantize <= 0) else quantize

    if "/" in model_name and model_path is None and key in _FAMILY_ALIASES:
        model_path = model_name
        if _is_prequantized(key):
            eff_q = None

    if driver == "ideogram4" and model_path is None:
        eff_q = None

    if model_path is None and prequant_candidates:
        from mflux.models.common.config import ModelConfig

        cfg = ModelConfig.from_name(model_name=cfg_name)
        if not _is_hf_repo_cached(cfg.model_name):
            for candidate in prequant_candidates:
                if _is_hf_repo_cached(candidate):
                    cand_q = None if _is_prequantized(candidate) else eff_q
                    return driver, cfg_name, candidate, cand_q

    if model_path and _is_prequantized(model_path):
        eff_q = None

    return driver, cfg_name, model_path, eff_q


def _build_model(
    model_name: str,
    quantize: int | None,
    model_path: str | None = None,
) -> tuple[Any, str, str | None, int | None]:
    from mflux.models.common.config import ModelConfig

    driver, cfg_name, resolved_path, eff_q = _resolve_model_target(
        model_name, quantize, model_path
    )
    config = ModelConfig.from_name(model_name=cfg_name)

    if driver == "flux2":
        from mflux.models.flux2.variants import Flux2Klein

        inst = Flux2Klein(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
            lora_paths=None,
            lora_scales=None,
        )
    elif driver == "flux3":
        from mflux.models.flux3.variants import Flux3Klein

        inst = Flux3Klein(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    elif driver == "z_image_turbo":
        from mflux.models.z_image.variants import ZImageTurbo

        inst = ZImageTurbo(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    elif driver == "z_image":
        from mflux.models.z_image.variants import ZImage

        inst = ZImage(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    elif driver == "qwen21":
        from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21

        inst = QwenImage21(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    elif driver == "qwen":
        from mflux.models.qwen.variants.txt2img.qwen_image import QwenImage

        inst = QwenImage(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    elif driver == "ideogram4":
        from mflux.models.ideogram4.variants import Ideogram4

        inst = Ideogram4(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    elif driver == "krea2":
        from mflux.models.krea2.variants import Krea2

        inst = Krea2(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    elif driver == "fibo2":
        from mflux.models.fibo2.variants import Fibo2

        inst = Fibo2(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    elif driver == "fibo":
        from mflux.models.fibo.variants.txt2img.fibo import FIBO

        inst = FIBO(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    elif driver == "ernie_image":
        from mflux.models.ernie_image.variants import ErnieImage

        inst = ErnieImage(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    elif driver == "iris":
        from mflux.models.iris.variants import Iris

        inst = Iris(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    elif driver == "ming_image":
        from mflux.models.ming_image.variants.ming_image import MingImage

        inst = MingImage(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    elif driver == "flux1":
        from mflux.models.flux.variants.txt2img.flux import Flux1

        inst = Flux1(
            model_config=config,
            quantize=eff_q,
            model_path=resolved_path,
        )
    else:
        raise ValueError(f"Unsupported mflux model driver: {driver!r} ({model_name!r})")

    return inst, driver, resolved_path, eff_q


def _run_generation(
    model: Any,
    driver: str,
    *,
    seed: int,
    prompt: str,
    width: int,
    height: int,
    steps: int,
    guidance: float | None,
    negative_prompt: str | None = None,
) -> Any:
    common: dict[str, Any] = {
        "seed": seed,
        "prompt": prompt,
        "width": width,
        "height": height,
        "num_inference_steps": steps,
    }
    if driver == "flux2":
        return model.generate_image(
            **common,
            guidance=1.0 if guidance is None else guidance,
            image_path=None,
            image_strength=None,
            scheduler="flow_match_euler_discrete",
        )
    if driver in {"flux3", "ming_image", "ideogram4"}:
        if guidance is not None:
            common["guidance"] = guidance
        return model.generate_image(**common)
    if driver in {
        "z_image_turbo",
        "z_image",
        "krea2",
        "ernie_image",
        "flux1",
        "qwen21",
        "qwen",
        "fibo2",
        "fibo",
        "iris",
    }:
        if guidance is not None:
            common["guidance"] = guidance
        if negative_prompt:
            common["negative_prompt"] = negative_prompt
        return model.generate_image(**common)
    return model.generate_image(**common)


def _save_generated(
    generated: Any, output_path: str | None, return_b64: bool
) -> str | None:
    pil_img = getattr(generated, "image", generated)
    if output_path:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        if hasattr(generated, "save"):
            try:
                generated.save(path=out, export_json_metadata=False, overwrite=True)
            except TypeError:
                generated.save(path=str(out), export_json_metadata=False)
        else:
            from mflux.utils.image_util import ImageUtil

            ImageUtil.save_image(
                image=pil_img, path=out, export_json_metadata=False, overwrite=True
            )
    if return_b64:
        buf = io.BytesIO()
        pil_img.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("ascii")
    return None


def _ensure_loaded(
    model_name: str,
    quantize: int | None,
    model_path: str | None = None,
) -> None:
    global _MODEL, _MODEL_NAME, _MODEL_FAMILY, _MODEL_PATH, _MODEL_QUANTIZE
    if (
        _MODEL is not None
        and _MODEL_NAME == model_name
        and (model_path is None or model_path == _MODEL_PATH)
    ):
        return
    print(
        f"[mflux-server] loading model={model_name} path={model_path} q={quantize} …",
        flush=True,
    )
    started = time.time()
    _MODEL, _MODEL_FAMILY, _MODEL_PATH, _MODEL_QUANTIZE = _build_model(
        model_name, quantize, model_path
    )
    _MODEL_NAME = model_name
    print(
        f"[mflux-server] ready ({_MODEL_FAMILY}, path={_MODEL_PATH or 'default'}, "
        f"q={_MODEL_QUANTIZE}) in {time.time() - started:.2f}s",
        flush=True,
    )


def _unload_model() -> dict[str, Any]:
    """Drop in-memory MFLUX weights and flush MLX Metal cache while keeping Python warm."""
    global _MODEL
    was_loaded = _MODEL is not None
    _MODEL = None
    gc.collect()
    try:
        import mlx.core as mx

        if hasattr(mx, "clear_cache"):
            mx.clear_cache()
        else:
            metal_mod = getattr(mx, "metal", None)
            if metal_mod is not None and hasattr(metal_mod, "clear_cache"):
                metal_mod.clear_cache()
    except Exception:  # noqa: BLE001
        pass
    if was_loaded:
        print(
            "[mflux-server] unloaded model weights and cleared Metal cache",
            flush=True,
        )
    return {"ok": True, "status": "unloaded", "loaded": False}


class _Handler(BaseHTTPRequestHandler):
    def _reply(self, code: int, obj: dict[str, Any]) -> None:
        body = json.dumps(obj).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):  # noqa: N802
        if self.path == "/health":
            self._reply(
                200,
                {
                    "ok": True,
                    "status": "ok",
                    "loaded": _MODEL is not None,
                    "ready": True,
                    "model": _MODEL_NAME or _CONFIGURED_MODEL_NAME,
                    "family": _MODEL_FAMILY,
                    "model_path": _MODEL_PATH or _CONFIGURED_MODEL_PATH,
                    "quantize": (
                        _MODEL_QUANTIZE
                        if _MODEL_QUANTIZE is not None
                        else _CONFIGURED_QUANTIZE
                    ),
                },
            )
        else:
            self._reply(404, {"ok": False, "error": "not found"})

    def do_POST(self):  # noqa: N802
        if self.path == "/unload":
            length = int(self.headers.get("Content-Length") or 0)
            if length > 0:
                try:
                    _ = self.rfile.read(length)
                except Exception:  # noqa: BLE001
                    pass
            self._reply(200, _unload_model())
            return
        if self.path != "/generate":
            self._reply(404, {"ok": False, "error": "not found"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        try:
            request = json.loads(self.rfile.read(length) or b"{}")
        except Exception as error:  # noqa: BLE001
            self._reply(400, {"ok": False, "error": f"bad json: {error}"})
            return
        try:
            req_model = request.get("model")
            target_model = (
                str(req_model)
                if req_model
                else (_MODEL_NAME or _CONFIGURED_MODEL_NAME)
            )
            raw_req_path = request.get("model_path")
            if raw_req_path:
                target_path: str | None = str(raw_req_path)
            elif target_model == _MODEL_NAME and _MODEL_PATH is not None:
                target_path = _MODEL_PATH
            elif target_model == _CONFIGURED_MODEL_NAME:
                target_path = _CONFIGURED_MODEL_PATH
            else:
                target_path = None

            if "quantize" in request:
                raw_q = request.get("quantize")
                target_q: int | None = int(raw_q) if raw_q is not None else None
            elif target_model == _MODEL_NAME and _MODEL_QUANTIZE is not None:
                target_q = _MODEL_QUANTIZE
            else:
                target_q = _CONFIGURED_QUANTIZE

            if (
                _MODEL is None
                or target_model != _MODEL_NAME
                or (raw_req_path and str(raw_req_path) != _MODEL_PATH)
            ):
                _ensure_loaded(target_model, target_q, target_path)

            t0 = time.perf_counter()
            raw_guidance = request.get("guidance")
            guidance = float(raw_guidance) if raw_guidance is not None else None
            generated = _run_generation(
                _MODEL,
                _MODEL_FAMILY or "flux2",
                seed=int(request.get("seed", 42)),
                prompt=str(request["prompt"]),
                width=int(request.get("width", 512)),
                height=int(request.get("height", 512)),
                steps=int(request.get("steps", 4)),
                guidance=guidance,
                negative_prompt=request.get("negative_prompt"),
            )
            output_path = str(request["output"]) if request.get("output") else None
            return_b64 = bool(request.get("return_b64", False))
            if not output_path and not return_b64:
                self._reply(
                    400, {"ok": False, "error": "missing output or return_b64"}
                )
                return
            png_b64 = _save_generated(generated, output_path, return_b64)
            elapsed = round(time.perf_counter() - t0, 3)
            resp: dict[str, Any] = {
                "ok": True,
                "model": _MODEL_NAME,
                "family": _MODEL_FAMILY,
                "elapsed_sec": elapsed,
            }
            if output_path:
                resp["output"] = output_path
            if png_b64 is not None:
                resp["png_b64"] = png_b64
            self._reply(200, resp)
        except Exception as error:  # noqa: BLE001
            self._reply(500, {"ok": False, "error": f"{type(error).__name__}: {error}"})

    def log_message(self, *_args):  # silence default access logging
        return


def main() -> int:
    global _CONFIGURED_MODEL_NAME, _CONFIGURED_MODEL_PATH, _CONFIGURED_QUANTIZE
    global _MODEL_NAME, _MODEL_FAMILY, _MODEL_PATH, _MODEL_QUANTIZE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="flux2-klein-4b")
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--quantize", type=int, default=8)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8077)
    parser.add_argument("--mlx-cache-limit-gb", type=int, default=0)
    parser.add_argument(
        "--lazy",
        action="store_true",
        help="Start HTTP server immediately and load weights on first /generate request",
    )
    args = parser.parse_args()

    _CONFIGURED_MODEL_NAME = args.model
    _CONFIGURED_MODEL_PATH = args.model_path
    _CONFIGURED_QUANTIZE = args.quantize

    if args.mlx_cache_limit_gb:
        try:
            import mlx.core as mx

            mx.set_cache_limit(args.mlx_cache_limit_gb * (1024**3))
        except Exception:  # noqa: BLE001
            pass

    if args.lazy:
        driver, _cfg, resolved_path, eff_q = _resolve_model_target(
            args.model, args.quantize, args.model_path
        )
        _MODEL_NAME = args.model
        _MODEL_FAMILY = driver
        _MODEL_PATH = resolved_path
        _MODEL_QUANTIZE = eff_q
    else:
        _ensure_loaded(args.model, args.quantize, args.model_path)
    print(f"[mflux-server] serving on {args.host}:{args.port}", flush=True)
    HTTPServer((args.host, args.port), _Handler).serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
