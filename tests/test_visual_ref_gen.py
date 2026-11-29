"""Unit and live MFLUX integration tests for ApexSwarm/inkling_lab/visual_ref_gen.py."""

from __future__ import annotations

import asyncio
import base64
import io
from pathlib import Path
import socket
import sys
import time
from typing import Any

from aiohttp import web
from PIL import Image, ImageDraw
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inkling_lab.visual_ref_gen import (
    DEFAULT_FLUX_PORT,
    SUPPORTED_IMAGE_MODELS,
    ReferenceAsset,
    VisualRefGenerator,
    build_concept_sheet_prompt,
    build_sprite_grid_prompt,
    encode_png_to_jpeg_b64,
    remove_corner_background_rgba,
    resolve_image_model,
    slice_sprite_sheet_2x2,
)


def _make_synthetic_2x2_sheet(
    size: int = 512,
    bg: tuple[int, int, int] = (255, 0, 255),
) -> bytes:
    """Create a 512x512 RGB PNG with 4 distinct quadrant shapes on flat chroma background."""
    img = Image.new("RGB", (size, size), bg)
    draw = ImageDraw.Draw(img)
    q = size // 2
    margin = q // 5

    # Top-left (player): bright cyan circle
    draw.ellipse(
        (margin, margin, q - margin, q - margin),
        fill=(20, 210, 245),
        outline=(10, 120, 160),
        width=6,
    )
    # Top-right (enemy): bright red/orange rectangle
    draw.rectangle(
        (q + margin, margin, size - margin, q - margin),
        fill=(235, 65, 35),
        outline=(140, 25, 15),
        width=6,
    )
    # Bottom-left (collectible): bright emerald diamond
    cx3, cy3 = q // 2, q + q // 2
    r3 = q // 2 - margin
    draw.polygon(
        [(cx3, cy3 - r3), (cx3 + r3, cy3), (cx3, cy3 + r3), (cx3 - r3, cy3)],
        fill=(30, 225, 95),
    )
    # Bottom-right (boss): golden yellow triangle
    cx4, cy4 = q + q // 2, q + q // 2
    r4 = q // 2 - margin
    draw.polygon(
        [(cx4, cy4 - r4), (cx4 + r4, cy4 + r4), (cx4 - r4, cy4 + r4)],
        fill=(250, 205, 30),
    )

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_synthetic_concept_png(width: int = 512, height: int = 512) -> bytes:
    """Create a detailed synthetic 512x512 PNG to exercise JPEG compression."""
    img = Image.new("RGB", (width, height), (24, 28, 38))
    draw = ImageDraw.Draw(img)
    for step in range(0, width, 32):
        draw.line([(step, 0), (width - step, height)], fill=(65, 140, 220), width=2)
    draw.rectangle(
        (60, 60, 230, 230), fill=(220, 140, 55), outline=(255, 220, 160), width=4
    )
    draw.ellipse(
        (280, 70, 450, 240), fill=(50, 195, 175), outline=(180, 255, 245), width=4
    )
    draw.rectangle(
        (60, 280, 450, 450), fill=(95, 75, 165), outline=(210, 190, 255), width=4
    )
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_reference_asset_data_url_formatting() -> None:
    raw = b"hello-flux"
    b64 = base64.b64encode(raw).decode("ascii")
    asset = ReferenceAsset(
        role="player",
        kind="sprite",
        mime="image/png",
        data_b64=b64,
        width=128,
        height=128,
        prompt="arcade hero",
        elapsed_sec=0.42,
        provider="flux2-klein",
    )
    assert asset.data_url == f"data:image/png;base64,{b64}"
    assert asset.role == "player"
    assert asset.kind == "sprite"
    assert asset.provider == "flux2-klein"


def test_supported_sota_models_registry_and_resolution(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_families = {
        "flux3-image-klein",
        "flux2-klein-9b",
        "flux2-klein-4b",
        "z-image-turbo",
        "z-image",
        "qwen-image-2.1-turbo",
        "qwen-image-2.1",
        "qwen-image",
        "ideogram-4-fp8",
        "krea2",
        "fibo2",
        "fibo",
        "ernie-image-turbo",
        "iris-3b",
        "ming-image-design",
    }
    assert expected_families.issubset(set(SUPPORTED_IMAGE_MODELS.keys()))

    # Verify all 5 required HuggingFace SOTA repo IDs are wired into SUPPORTED_IMAGE_MODELS
    all_variants = {
        repo
        for spec in SUPPORTED_IMAGE_MODELS.values()
        for repo in spec.cached_hf_variants
    }
    for required_repo in (
        "mlx-community/flux-3-image-klein-pup-8bit",
        "mlx-community/flux-3-image-klein-pup-4bit",
        "mlx-community/Qwen-Image-2.1-mflux-q4",
        "filipstrand/Z-Image-Turbo-mflux-4bit",
        "mlx-community/flux2-klein-4b-8bit",
    ):
        assert required_repo in all_variants

    for key, spec in SUPPORTED_IMAGE_MODELS.items():
        assert spec.family == key
        assert spec.recommended_steps >= 1
        assert spec.ram_tier_gb > 0
        assert len(spec.strengths) >= 1
        assert spec.cli_command.startswith("mflux-generate")

    # Alias lookup
    assert (
        resolve_image_model("ideogram", hf_cache_dir=tmp_path).spec.family
        == "ideogram-4-fp8"
    )
    assert resolve_image_model("krea", hf_cache_dir=tmp_path).spec.family == "krea2"
    assert (
        resolve_image_model("ernie-image", hf_cache_dir=tmp_path).spec.family
        == "ernie-image-turbo"
    )
    assert (
        resolve_image_model(
            "mlx-community/Qwen-Image-2.1-mflux-q4", hf_cache_dir=tmp_path
        ).spec.family
        == "qwen-image-2.1"
    )
    assert (
        resolve_image_model(
            "filipstrand/Z-Image-Turbo-mflux-4bit", hf_cache_dir=tmp_path
        ).spec.family
        == "z-image-turbo"
    )

    with pytest.raises(ValueError, match="Unknown image model family"):
        resolve_image_model(
            "nonexistent-diffusion-99b", hf_cache_dir=tmp_path, strict=True
        )

    # Seed cached flux2-klein-4b-8bit
    f2_snap = (
        tmp_path / "models--mlx-community--flux2-klein-4b-8bit" / "snapshots" / "rev1"
    )
    f2_snap.mkdir(parents=True)
    (f2_snap / "0.safetensors").write_bytes(b"ok")
    auto_f2 = resolve_image_model(
        "auto", hf_cache_dir=tmp_path, system_ram_gb=128.0
    )
    assert auto_f2.spec.family == "flux2-klein-4b"
    assert auto_f2.model_path == "mlx-community/flux2-klein-4b-8bit"
    assert auto_f2.quantize is None
    assert auto_f2.from_local_cache is True

    # In-flight download with .incomplete blob MUST be skipped cleanly
    z_root = tmp_path / "models--filipstrand--Z-Image-Turbo-mflux-4bit"
    (z_root / "blobs").mkdir(parents=True)
    (z_root / "blobs" / "part.incomplete").write_bytes(b"partial")
    (z_root / "snapshots" / "rev1").mkdir(parents=True)
    (z_root / "snapshots" / "rev1" / "0.safetensors").write_bytes(b"ok")
    still_f2 = resolve_image_model(
        "auto", hf_cache_dir=tmp_path, system_ram_gb=128.0
    )
    assert still_f2.spec.family == "flux2-klein-4b"

    # Once .incomplete blob finishes, >=48 GB auto-promotes Z-Image-Turbo over 4B
    (z_root / "blobs" / "part.incomplete").unlink()
    auto_z = resolve_image_model(
        "auto", hf_cache_dir=tmp_path, system_ram_gb=128.0
    )
    assert auto_z.spec.family == "z-image-turbo"
    assert auto_z.model_path == "filipstrand/Z-Image-Turbo-mflux-4bit"
    assert auto_z.quantize is None

    # Whereas on <48 GB Macs (24 GB), compact flux2-klein-4b stays top priority
    compact_choice = resolve_image_model(
        "auto", hf_cache_dir=tmp_path, system_ram_gb=24.0
    )
    assert compact_choice.spec.family == "flux2-klein-4b"

    # VLM-only -pup snapshot (with processor_config.json and no transformer/) is skipped,
    # while a complete FLUX 3 diffusion snapshot wins #1 priority on >=48 GB Macs
    pup_snap = (
        tmp_path
        / "models--mlx-community--flux-3-image-klein-pup-8bit"
        / "snapshots"
        / "rev1"
    )
    pup_snap.mkdir(parents=True)
    (pup_snap / "processor_config.json").write_text("{}", encoding="utf-8")
    assert (
        resolve_image_model(
            "auto", hf_cache_dir=tmp_path, system_ram_gb=128.0
        ).spec.family
        == "z-image-turbo"
    )

    f3_snap = (
        tmp_path
        / "models--mlx-community--flux-3-image-klein-8bit"
        / "snapshots"
        / "rev1"
    )
    f3_snap.mkdir(parents=True)
    (f3_snap / "0.safetensors").write_bytes(b"ok")
    auto_f3 = resolve_image_model(
        "auto", hf_cache_dir=tmp_path, system_ram_gb=128.0
    )
    assert auto_f3.spec.family == "flux3-image-klein"
    assert auto_f3.model_path == "mlx-community/flux-3-image-klein-8bit"
    assert auto_f3.quantize is None

    monkeypatch.setenv("APEX_IMAGE_MODEL", "z-image-turbo")
    gen = VisualRefGenerator(hf_cache_dir=tmp_path)
    assert gen.resolved_model.spec.family == "z-image-turbo"
    assert gen.provider_tag == "z-image-turbo"


def test_concept_and_sprite_prompt_builders() -> None:
    p_3d = build_concept_sheet_prompt(
        "clockwork observatory", domain="3d_scene", palette_hint=""
    )
    assert "2x2 orthographic & isometric architectural/3D diorama concept sheet" in p_3d
    assert ", ," not in p_3d
    assert "no text watermark" in p_3d

    p_2d = build_concept_sheet_prompt(
        "neon cyber ninja",
        domain="game_2d",
        palette_hint="electric cyan and magenta",
    )
    assert "clean 2D game art keyframe & sprite style sheet" in p_2d
    assert "electric cyan and magenta" in p_2d
    assert "readable game shapes" in p_2d

    grid_prompt, entries = build_sprite_grid_prompt(
        [
            {"role": "player", "description": "armored knight"},
            {"role": "enemy", "description": "slime monster"},
        ],
        style_hint="16-bit pixel art",
    )
    assert len(entries) == 2
    assert entries[0] == ("player", "armored knight")
    assert "top-left quadrant" in grid_prompt
    assert "bottom-right quadrant" in grid_prompt
    assert "#FF00FF" in grid_prompt


def test_corner_chroma_key_removes_outer_and_interior_background() -> None:
    bg = (18, 22, 30)
    img = Image.new("RGB", (160, 160), bg)
    draw = ImageDraw.Draw(img)
    draw.ellipse((28, 28, 132, 132), fill=(240, 185, 45))
    draw.ellipse((62, 62, 98, 98), fill=bg)

    rgba = remove_corner_background_rgba(img)
    assert rgba.mode == "RGBA"
    for corner in ((0, 0), (159, 0), (0, 159), (159, 159)):
        assert rgba.getpixel(corner)[3] == 0
    assert rgba.getpixel((80, 80))[3] == 0
    ring_px = rgba.getpixel((45, 80))
    assert ring_px[3] == 255
    assert ring_px[0] > 200 and ring_px[1] > 150


def test_slice_sprite_sheet_2x2_quadrant_order_and_alpha() -> None:
    sheet_bytes = _make_synthetic_2x2_sheet(512, bg=(255, 0, 255))
    roles = [
        ("player", "cyan orb"),
        ("enemy", "red block"),
        ("collectible", "green gem"),
        ("boss", "gold pyramid"),
    ]
    sliced = slice_sprite_sheet_2x2(sheet_bytes, roles, size=128)
    assert set(sliced.keys()) == {"player", "enemy", "collectible", "boss"}

    decoded: dict[str, Image.Image] = {}
    for role_id, (b64, w, h) in sliced.items():
        assert (w, h) == (128, 128)
        im = Image.open(io.BytesIO(base64.b64decode(b64)))
        assert im.mode == "RGBA"
        assert im.size == (128, 128)
        for cx, cy in ((0, 0), (127, 0), (0, 127), (127, 127)):
            assert im.getpixel((cx, cy))[3] == 0
        decoded[role_id] = im

    p_r, p_g, p_b, p_a = decoded["player"].getpixel((64, 64))
    assert p_a == 255 and p_b > 200 and p_g > 180 and p_r < 60

    e_r, e_g, e_b, e_a = decoded["enemy"].getpixel((64, 64))
    assert e_a == 255 and e_r > 200 and e_g < 100 and e_b < 80

    c_r, c_g, c_b, c_a = decoded["collectible"].getpixel((64, 64))
    assert c_a == 255 and c_g > 190 and c_r < 80

    b_r, b_g, b_b, b_a = decoded["boss"].getpixel((64, 72))
    assert b_a == 255 and b_r > 210 and b_g > 170 and b_b < 80


def test_encode_png_to_jpeg_b64_compact_size() -> None:
    png_bytes = _make_synthetic_concept_png(512, 512)
    mime, b64, w, h = encode_png_to_jpeg_b64(png_bytes, quality=82)
    assert mime == "image/jpeg"
    assert (w, h) == (512, 512)
    assert 2_000 < len(b64) < 60_000


def test_graceful_fallback_when_disabled_or_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def _run() -> None:
        monkeypatch.setenv("APEX_FLUX_ENABLED", "0")
        monkeypatch.delenv("APEX_FLUX_URL", raising=False)
        gen_disabled = VisualRefGenerator(repo_root=tmp_path)
        assert gen_disabled.is_available() is False
        assert await gen_disabled.generate_concept_sheet("castle") is None
        assert await gen_disabled.generate_sprite_pack([{"role": "player"}]) == {}

        monkeypatch.setenv("APEX_FLUX_ENABLED", "1")
        gen_missing = VisualRefGenerator(repo_root=tmp_path)
        assert gen_missing.is_available() is False
        assert await gen_missing.generate_concept_sheet("castle") is None
        assert await gen_missing.generate_sprite_pack([{"role": "player"}]) == {}

        gen_dead = VisualRefGenerator(
            repo_root=tmp_path,
            server_url="http://127.0.0.1:19999",
            startup_timeout_sec=0.5,
            request_timeout_sec=1.0,
        )
        assert gen_dead.is_available() is True
        assert await gen_dead.generate_concept_sheet("castle") is None
        assert await gen_dead.generate_sprite_pack([{"role": "player"}]) == {}

    asyncio.run(_run())


def test_mocked_mflux_http_server_concept_and_sprite_pack(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("APEX_FLUX_ENABLED", "1")
    monkeypatch.setenv("APEX_IMAGE_MODEL", "flux2-klein-4b")

    state: dict[str, Any] = {
        "calls": 0,
        "inflight": 0,
        "max_inflight": 0,
        "requests": [],
    }

    async def handle_health(_req: web.Request) -> web.Response:
        return web.json_response(
            {"ok": True, "model": "flux2-klein-4b", "ready": True}
        )

    async def handle_generate(req: web.Request) -> web.Response:
        payload = await req.json()
        state["calls"] += 1
        state["inflight"] += 1
        state["max_inflight"] = max(state["max_inflight"], state["inflight"])
        state["requests"].append(payload)
        await asyncio.sleep(0.03)
        try:
            prompt_text = str(payload.get("prompt", ""))
            png_bytes = (
                _make_synthetic_2x2_sheet(512)
                if "2x2 grid of 4 separate isolated game sprites" in prompt_text
                else _make_synthetic_concept_png(
                    int(payload.get("width", 512)),
                    int(payload.get("height", 512)),
                )
            )
            out_path = payload.get("output")
            if out_path:
                Path(out_path).write_bytes(png_bytes)
                return web.json_response({"ok": True, "output": out_path})
            return web.json_response(
                {"ok": True, "png_b64": base64.b64encode(png_bytes).decode("ascii")}
            )
        finally:
            state["inflight"] -= 1

    async def _run() -> None:
        app = web.Application()
        app.router.add_get("/health", handle_health)
        app.router.add_post("/generate", handle_generate)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr]

        try:
            gen = VisualRefGenerator(
                repo_root=tmp_path,
                server_url=f"http://127.0.0.1:{port}",
            )
            assert gen.port == port
            assert gen.is_available() is True

            c1, c2 = await asyncio.gather(
                gen.generate_concept_sheet("isometric sushi bar", domain="3d_scene"),
                gen.generate_concept_sheet("neon pinball table", domain="game_2d"),
            )
            assert c1 is not None and c2 is not None
            assert state["max_inflight"] == 1
            assert c1.kind == "concept_sheet"
            assert c1.mime == "image/jpeg"
            assert c1.data_url.startswith("data:image/jpeg;base64,")
            assert c1.provider == "flux2-klein"

            calls_before = state["calls"]
            pack = await gen.generate_sprite_pack(
                [
                    {"role": "player", "description": "cyan starfighter"},
                    {"role": "enemy", "description": "red invader"},
                    {"role": "collectible", "description": "emerald power crystal"},
                    {"role": "boss", "description": "golden dreadnought"},
                ],
                size=128,
            )
            assert state["calls"] - calls_before == 1
            assert set(pack.keys()) == {"player", "enemy", "collectible", "boss"}
            for rid, asset in pack.items():
                assert asset.role == rid
                assert asset.kind == "sprite"
                assert asset.mime == "image/png"
                assert (asset.width, asset.height) == (128, 128)
                assert asset.data_url.startswith("data:image/png;base64,")
        finally:
            await runner.cleanup()

    asyncio.run(_run())


def _pick_test_port(preferred: int = DEFAULT_FLUX_PORT) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        if sock.connect_ex(("127.0.0.1", preferred)) != 0:
            return preferred
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def test_live_venv_flux_end_to_end_when_cached(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Live integration test against `.venv-flux` when cached weights exist locally."""
    monkeypatch.setenv("APEX_FLUX_ENABLED", "1")
    monkeypatch.delenv("APEX_FLUX_URL", raising=False)
    monkeypatch.setenv("APEX_IMAGE_MODEL", "auto")

    gen = VisualRefGenerator(port=_pick_test_port(DEFAULT_FLUX_PORT))
    if not gen.is_available() or not gen.resolved_model.from_local_cache:
        pytest.skip(
            "Local .venv-flux or cached HF weights not available for offline live test"
        )

    async def _run() -> None:
        try:
            t_boot = time.perf_counter()
            ready = await gen.ensure_server()
            boot_sec = time.perf_counter() - t_boot
            assert ready is True, "mflux_server.py failed to start on local cached model"

            concept = await gen.generate_concept_sheet(
                "miniature Japanese lantern courtyard with koi pond",
                domain="3d_scene",
                palette_hint="warm amber lantern glow and slate stone",
                width=512,
                height=512,
                steps=4,
                seed=42,
            )
            assert concept is not None
            assert concept.kind == "concept_sheet"
            assert concept.mime == "image/jpeg"
            assert (concept.width, concept.height) == (512, 512)
            assert 4_000 <= len(concept.data_b64) <= 100_000
            assert concept.data_url.startswith("data:image/jpeg;base64,")

            t_pack0 = time.perf_counter()
            sprites = await gen.generate_sprite_pack(
                [
                    {
                        "role": "player",
                        "description": "sleek blue starfighter spacecraft",
                    },
                    {
                        "role": "enemy",
                        "description": "crimson alien interceptor drone",
                    },
                    {
                        "role": "collectible",
                        "description": "glowing golden star crystal",
                    },
                    {
                        "role": "obstacle",
                        "description": "dark metallic spiky space mine",
                    },
                ],
                style_hint="crisp top-down 2D arcade shooter sprite",
                size=128,
                steps=4,
                seed=108,
            )
            pack_wall_sec = time.perf_counter() - t_pack0
            assert set(sprites.keys()) == {
                "player",
                "enemy",
                "collectible",
                "obstacle",
            }
            for role_id, sp in sprites.items():
                assert sp.role == role_id
                assert sp.kind == "sprite"
                assert sp.mime == "image/png"
                assert (sp.width, sp.height) == (128, 128)
                with Image.open(io.BytesIO(base64.b64decode(sp.data_b64))) as im:
                    assert im.mode == "RGBA"
                    assert im.size == (128, 128)
                    transparent_corners = sum(
                        1
                        for c in ((0, 0), (127, 0), (0, 127), (127, 127))
                        if im.getpixel(c)[3] == 0
                    )
                    assert transparent_corners >= 3

            print(
                f"\n[live-mflux] model={gen.resolved_model.spec.family} "
                f"path={gen.resolved_model.model_path} boot={boot_sec:.2f}s "
                f"concept_sec={concept.elapsed_sec:.2f}s "
                f"concept_b64_kb={len(concept.data_b64)/1024:.1f}KB "
                f"sprite_pack_4x_sec={pack_wall_sec:.2f}s"
            )
        finally:
            await gen.aclose()

    asyncio.run(_run())
