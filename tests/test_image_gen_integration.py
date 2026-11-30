import asyncio
import base64
from unittest.mock import AsyncMock

from inkling_lab import jev_router, routing, visual_ref_gen, web_svg_pipeline


_TINY_PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)


def test_routing_detects_image_gen_without_hijacking_svg_html_or_vision():
    d_es = routing.classify_turn({"messages": [{"role": "user", "content": "Genera una imagen de un faro en la tormenta"}]})
    assert d_es.problem_kind == "image_gen"
    assert d_es.reason == "image_gen_turn"
    assert jev_router.should_skip_jev({}, d_es) is True

    d_slash = routing.classify_turn({"messages": [{"role": "user", "content": "/imagen un gato samurai"}]})
    assert d_slash.problem_kind == "image_gen"

    d_en = routing.classify_turn({"messages": [{"role": "user", "content": "Generate a portrait of an astronaut"}]})
    assert d_en.problem_kind == "image_gen"

    d_svg = routing.classify_turn({"messages": [{"role": "user", "content": "Crea un SVG de un faro"}]})
    assert d_svg.problem_kind == "svg"

    d_html = routing.classify_turn({"messages": [{"role": "user", "content": "Crea una página web HTML5 con una imagen de portada"}]})
    assert d_html.problem_kind == "web_app"

    d_vision = routing.classify_turn(
        {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Describe esta imagen"},
                        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    ],
                }
            ]
        }
    )
    assert d_vision.problem_kind != "image_gen"


def test_visual_ref_gen_generate_image_and_release():
    rg = visual_ref_gen.VisualRefGenerator()
    rg.is_available = lambda: True  # type: ignore[method-assign]
    rg._request_image_png = AsyncMock(return_value=(_TINY_PNG, 0.42))  # type: ignore[method-assign]
    rg.release_metal_memory = AsyncMock(return_value=True)  # type: ignore[method-assign]

    asset = asyncio.run(rg.generate_image("red lighthouse at dusk", width=512, height=512, release_after=True))
    assert asset is not None
    assert asset.kind == "image"
    assert asset.data_url.startswith("data:image/png;base64,")
    rg.release_metal_memory.assert_awaited_once()


def test_hydrate_html_generated_images_replaces_img_and_css():
    rg = visual_ref_gen.VisualRefGenerator()
    rg.is_available = lambda: True  # type: ignore[method-assign]
    rg._request_image_png = AsyncMock(return_value=(_TINY_PNG, 0.25))  # type: ignore[method-assign]
    rg.release_metal_memory = AsyncMock(return_value=True)  # type: ignore[method-assign]

    raw_html = """<!DOCTYPE html><html><head><style>.hero{background:url("apex-gen://misty mountain")}</style></head>
<body><img data-apex-prompt="cyberpunk cafe" src="" alt="cafe"></body></html>"""

    hydrated, refs = asyncio.run(web_svg_pipeline.hydrate_html_generated_images(raw_html, ref_gen=rg))
    assert "data:image/png;base64," in hydrated
    assert 'url("data:image/png;base64,' in hydrated
    assert 'data-apex-generated="1"' in hydrated
    assert len(refs) == 2
    rg.release_metal_memory.assert_awaited_once()


def test_run_image_gen_pipeline_returns_markdown_and_ref_asset():
    rg = visual_ref_gen.VisualRefGenerator()
    rg.is_available = lambda: True  # type: ignore[method-assign]
    rg._request_image_png = AsyncMock(return_value=(_TINY_PNG, 0.33))  # type: ignore[method-assign]
    rg.release_metal_memory = AsyncMock(return_value=True)  # type: ignore[method-assign]

    orig_shared = web_svg_pipeline._SHARED_REF_GEN
    web_svg_pipeline._SHARED_REF_GEN = rg
    try:
        async def _noop(_msg: str) -> None:
            return None

        msg, finish, _usage = asyncio.run(
            web_svg_pipeline.run_image_gen_pipeline(None, "/imagen un robot amigable", {}, _noop)
        )
        assert finish == "stop"
        assert "![Imagen generada](data:image/png;base64," in msg["content"]
        assert len(msg["x_reference_assets"]) == 1
    finally:
        web_svg_pipeline._SHARED_REF_GEN = orig_shared
