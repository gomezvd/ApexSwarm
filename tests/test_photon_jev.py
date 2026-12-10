"""Unit, integration, and real-checkpoint tests for PHOTON-JEV hierarchical MLX router."""

from __future__ import annotations

import asyncio
import json
import math
from pathlib import Path
import sys
import time

from aiohttp import web
import aiohttp
import mlx.core as mx
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from inkling_lab import jev_router, routing
from inkling_lab.photon_jev import (
    APEXFORGE_LABELS,
    FlatTransformerJevBaseline,
    INTENT_LABELS,
    PAD_ID,
    PHOTONJevEncoder,
    PhotonJevClassifier,
    PhotonJevConfig,
    PhotonJevTokenizer,
    ROUTE_LABELS,
    format_messages_for_photon,
)

TRAINED_CKPT_DIR = ROOT / "output" / "photon_jev"
PROD_V1_CKPT_DIR = ROOT / "output" / "photon_jev_v1_backup"
STAGING_V2_CKPT_DIR = ROOT / "assets" / "photon_jev"


def test_photon_encoder_shapes_l1_and_l2_and_compression_ratio():
    # L=1, C=(4,) -> compression = 4x
    cfg1 = PhotonJevConfig(
        vocab_size=256,
        embed_dim=64,
        num_levels=1,
        chunk_sizes=(4,),
        level_dims=(64,),
        level_layers=(1,),
        level_heads=(2,),
        level_kv_heads=(2,),
        level_local_windows=(0,),
    )
    m1 = PHOTONJevEncoder(cfg1)
    for T in (16, 37, 64):
        ids = mx.ones((2, T), dtype=mx.int32)
        out = m1(ids)
        mx.eval(out["route_logits"], out["intent_logits"], out["spiral_logit"])
        expected_padded = math.ceil(T / 4) * 4
        expected_units = expected_padded // 4
        assert out["padded_tokens"] == expected_padded
        assert out["compressed_units"] == expected_units
        assert out["level_shapes"] == [(2, expected_units, 64)]
        assert out["route_logits"].shape == (2, len(ROUTE_LABELS))
        assert out["intent_logits"].shape == (2, len(INTENT_LABELS))
        assert out["spiral_logit"].shape == (2,)

    # L=2, C=(4, 4) -> compression = 16x
    cfg2 = PhotonJevConfig(
        vocab_size=256,
        embed_dim=64,
        num_levels=2,
        chunk_sizes=(4, 4),
        level_dims=(64, 128),
        level_layers=(1, 2),
        level_heads=(2, 4),
        level_kv_heads=(2, 2),
        level_local_windows=(16, 0),
    )
    m2 = PHOTONJevEncoder(cfg2)
    for T in (32, 50, 128):
        ids = mx.ones((2, T), dtype=mx.int32)
        out = m2(ids)
        mx.eval(out["route_logits"], out["intent_logits"], out["spiral_logit"])
        expected_padded = math.ceil(T / 16) * 16
        assert out["padded_tokens"] == expected_padded
        assert out["compressed_units"] == expected_padded // 16
        assert out["level_shapes"] == [
            (2, expected_padded // 4, 64),
            (2, expected_padded // 16, 128),
        ]
        assert out["route_logits"].shape == (2, len(ROUTE_LABELS))
        assert out["intent_logits"].shape == (2, len(INTENT_LABELS))
        assert out["spiral_logit"].shape == (2,)


def test_photon_padding_invariance_and_kv_compression():
    mx.random.seed(7)
    cfg = PhotonJevConfig(
        vocab_size=256,
        embed_dim=64,
        num_levels=2,
        chunk_sizes=(4, 4),
        level_dims=(64, 128),
        level_layers=(1, 2),
        level_heads=(2, 4),
        level_kv_heads=(2, 2),
        level_local_windows=(32, 0),
    )
    model = PHOTONJevEncoder(cfg)
    model.eval()
    mx.eval(model.parameters())

    seq = list(range(10, 47))  # 37 non-pad tokens
    x_short = mx.array([seq], dtype=mx.int32)
    x_long = mx.array([seq + [PAD_ID] * 43], dtype=mx.int32)  # right-padded to 80

    o1 = model(x_short)
    o2 = model(x_long)
    mx.eval(o1["route_logits"], o2["route_logits"], o1["spiral_logit"], o2["spiral_logit"])

    diff_r = float(mx.max(mx.abs(o1["route_logits"] - o2["route_logits"])).item())
    diff_s = float(mx.max(mx.abs(o1["spiral_logit"] - o2["spiral_logit"])).item())
    assert diff_r < 1e-4, f"Padding perturbed route logits by {diff_r}"
    assert diff_s < 1e-4, f"Padding perturbed spiral logit by {diff_s}"

    # Verify persistent top-level KV cache compression vs parameter-matched flat baseline
    full_cfg = PhotonJevConfig()
    photon_full = PHOTONJevEncoder(full_cfg)
    flat_full = FlatTransformerJevBaseline()
    kv_ratio = flat_full.kv_cache_bytes(16384) / photon_full.top_level_kv_cache_bytes(16384)
    assert kv_ratio >= 16.0, f"Expected >=16x KV compression, got {kv_ratio:.2f}x"


def test_checkpoint_save_load_roundtrip(tmp_path: Path):
    mx.random.seed(11)
    cfg = PhotonJevConfig(
        vocab_size=256,
        embed_dim=64,
        num_levels=2,
        chunk_sizes=(4, 4),
        level_dims=(64, 128),
        level_layers=(1, 2),
        level_heads=(2, 4),
        level_kv_heads=(2, 2),
        level_local_windows=(16, 0),
        route_temp=1.15,
        intent_temp=0.92,
        spiral_temp=1.08,
        death_spiral_threshold=0.53,
    )
    tok = PhotonJevTokenizer(vocab_size=256)
    model = PHOTONJevEncoder(cfg)
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())

    clf = PhotonJevClassifier(model=model, tokenizer=tok, config=cfg, dtype="bfloat16")
    msgs = [
        {"role": "system", "content": "You are a coding assistant."},
        {"role": "user", "content": "Implement an LRU cache in Python with unit tests."},
    ]
    out_before = clf.classify_messages(msgs)

    ckpt_dir = tmp_path / "photon_ckpt"
    clf.save(ckpt_dir, save_dtype="bfloat16")
    assert (ckpt_dir / "config.json").is_file()
    assert (ckpt_dir / "model.safetensors").is_file()

    reloaded = PhotonJevClassifier.load(ckpt_dir, dtype="bfloat16", warmup=False)
    out_after = reloaded.classify_messages(msgs)

    assert reloaded.config.route_temp == pytest.approx(1.15)
    assert reloaded.config.death_spiral_threshold == pytest.approx(0.53)
    assert out_after["route"] == out_before["route"]
    assert out_after["intent"] == out_before["intent"]
    assert out_after["death_spiral_prob"] == pytest.approx(out_before["death_spiral_prob"], abs=1e-4)
    assert out_after["compressed_units"] == math.ceil(out_after["input_tokens"] / 16)
    for k in ("route", "route_probs", "intent", "intent_probs", "death_spiral", "death_spiral_prob", "latency_ms", "compressed_units"):
        assert k in out_after


def test_jev_router_photon_mode_env_and_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    assert "photon" in jev_router.VALID_MODES

    # 1) decide_jev_route with jev_mode="photon" across policies and death-spiral rescue
    probs_fast = {
        "photon_route": {"fast_direct": 0.60, "hybrid_cascade": 0.25, "strong_direct": 0.12, "specialist_rescue": 0.03},
        "intent": {"general": 0.90, "code_hard": 0.05},
        "death_spiral": {"prob": 0.04, "threshold": 0.50},
    }
    assert jev_router.decide_jev_route(probs_fast, policy="balanced", jev_mode="photon")[0] == "fast_direct"
    # Conservative requires p_fast >= 0.65 -> escalates to hybrid/strong
    assert jev_router.decide_jev_route(probs_fast, policy="conservative", jev_mode="photon")[0] != "fast_direct"

    probs_spiral = {
        "photon_route": {"fast_direct": 0.10, "hybrid_cascade": 0.20, "strong_direct": 0.30, "specialist_rescue": 0.40},
        "intent": {"code_hard": 0.85},
        "death_spiral": {"prob": 0.82, "threshold": 0.50},
    }
    route_sp, e_sp, _ = jev_router.decide_jev_route(probs_spiral, policy="balanced", jev_mode="photon")
    assert route_sp == "specialist_rescue"
    assert e_sp > 2.5

    # 2) apply_jev_override maps specialist_rescue cleanly
    body_tools = {
        "model": "apex-swarm-auto",
        "tools": [{"type": "function", "function": {"name": "bash"}}],
        "messages": [{"role": "user", "content": "Fix failing test"}],
    }
    heur = routing.classify_turn(body_tools)
    res_sp = jev_router.JevRouteResult(
        route="specialist_rescue",
        e_diff=3.85,
        p_verifiable=0.60,
        latency_ms=2.1,
        policy="balanced",
        mode="photon",
        intent="code_hard",
        death_spiral_prob=0.91,
        compressed_units=12,
    )
    dec_sp = jev_router.apply_jev_override(
        heur,
        res_sp,
        body_tools,
        is_hybrid=True,
        fast_backend_model="qwen35-4b",
        default_deep_lanes=12,
        default_tool_lanes=6,
        route_decision_cls=routing.RouteDecision,
    )
    assert dec_sp.tier == "tool_swarm"
    assert dec_sp.route_mode == "specialist_rescue"
    assert dec_sp.use_fast_wave1a is False
    assert "spiral=0.91" in dec_sp.reason

    # 3) Save mini checkpoint and verify JevRouterClient(mode="photon") + APEX_PHOTON_JEV_DIR
    cfg = PhotonJevConfig(
        vocab_size=256,
        embed_dim=64,
        num_levels=2,
        chunk_sizes=(4, 4),
        level_dims=(64, 128),
        level_layers=(1, 2),
        level_heads=(2, 4),
        level_kv_heads=(2, 2),
        level_local_windows=(16, 0),
    )
    clf = PhotonJevClassifier(PHOTONJevEncoder(cfg), PhotonJevTokenizer(256), cfg, dtype="bfloat16")
    ckpt = tmp_path / "mini_photon"
    clf.save(ckpt)

    monkeypatch.setenv("APEX_PHOTON_JEV_DIR", str(ckpt))

    async def _run() -> None:
        # Auto-detects photon mode from APEX_PHOTON_JEV_DIR when endpoint is None!
        client = jev_router.JevRouterClient(endpoint=None, mode="photon")
        assert client.enabled is True
        assert client.mode == "photon"

        body = {"messages": [{"role": "user", "content": "Hello there!"}]}
        r1 = await client.classify(body)
        assert r1 is not None
        assert r1.mode == "photon"
        assert r1.route in ROUTE_LABELS
        assert r1.intent in INTENT_LABELS
        assert 0.0 <= r1.death_spiral_prob <= 1.0
        assert r1.compressed_units >= 1
        assert r1.cached is False

        # Second identical call hits LRU cache
        r2 = await client.classify(body)
        assert r2 is not None
        assert r2.cached is True
        assert r2.route == r1.route

        intent = await client.classify_intent(body)
        assert intent in INTENT_LABELS

        # Unconfigured / missing dir without HTTP endpoint fails open cleanly
        monkeypatch.delenv("APEX_PHOTON_JEV_DIR", raising=False)
        client_missing = jev_router.JevRouterClient(endpoint=None, mode="photon", photon_dir=tmp_path / "does_not_exist")
        assert client_missing.enabled is False
        assert await client_missing.classify(body) is None

        # Unconfigured photon_dir WITH HTTP endpoint falls back cleanly to openai_1tok!
        async def handle_1tok(request: web.Request) -> web.Response:
            return web.json_response({
                "id": "fallback-1",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "A"}, "finish_reason": "stop"}],
            })

        app = web.Application()
        app.router.add_route("*", "/{tail:.*}", handle_1tok)
        runner = web.AppRunner(app)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        url = f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"
        try:
            client_fb = jev_router.JevRouterClient(endpoint=url, mode="photon", photon_dir=tmp_path / "missing")
            async with aiohttp.ClientSession() as sess:
                rfb = await client_fb.classify(body, sess)
            assert rfb is not None
            assert rfb.mode == "openai_1tok"
            assert rfb.route == "fast_direct"
        finally:
            await runner.cleanup()

    asyncio.run(_run())


@pytest.mark.skipif(
    not (TRAINED_CKPT_DIR / "model.safetensors").is_file(),
    reason="Real trained PHOTON-JEV checkpoint not yet generated",
)
def test_trained_checkpoint_death_spiral_routing_and_latency():
    clf = PhotonJevClassifier.load(TRAINED_CKPT_DIR, dtype="bfloat16", warmup=True)

    # 1) Death-spiral transcripts MUST score high death_spiral_prob and trigger specialist_rescue
    web_thrash_msgs = [
        {"role": "system", "content": "Research agent with web_search and webfetch tools."},
        {"role": "user", "content": "Investigate 2026 GPU inference benchmarks from primary papers."},
    ]
    for k in range(6):
        web_thrash_msgs.append({
            "role": "assistant",
            "content": "Retrying fetch on source URL.",
            "tool_calls": [{"function": {"name": "webfetch", "arguments": json.dumps({"url": "https://paywall.example.org/report-2026"})}}],
        })
        web_thrash_msgs.append({
            "role": "tool",
            "name": "webfetch",
            "content": f"ERROR: HTTP 403 Forbidden: Access denied by bot protection (attempt {k+1})",
        })

    swarm_loop_msgs = [
        {"role": "system", "content": "Swarm coordinator."},
        {"role": "user", "content": "Coordinate workers @coder-1 and @tester-1 on the shared board."},
        {
            "role": "assistant",
            "content": "Spawning worker.",
            "tool_calls": [{"function": {"name": "swarm_add", "arguments": '{"name": "coder-1"}'}}],
        },
        {"role": "tool", "name": "swarm_add", "content": "OK: coder-1 started (state=working)"},
    ]
    for k in range(7):
        swarm_loop_msgs.append({
            "role": "assistant",
            "content": "Polling status again.",
            "tool_calls": [{"function": {"name": "swarm_status", "arguments": "{}"}}],
        })
        swarm_loop_msgs.append({
            "role": "tool",
            "name": "swarm_status",
            "content": f"coder-1: working (last post: none, unchanged for {(k+1)*15}s)",
        })

    edit_spiral_msgs = [
        {"role": "system", "content": "Coding agent."},
        {"role": "user", "content": "Fix failing unit test in cache.py."},
    ]
    for k in range(5):
        edit_spiral_msgs.append({
            "role": "assistant",
            "content": f"Applying retry patch #{k+1}.",
            "tool_calls": [{"function": {"name": "edit_file", "arguments": '{"path": "cache.py"}'}}],
        })
        edit_spiral_msgs.append({"role": "tool", "name": "edit_file", "content": "Patched cache.py"})
        edit_spiral_msgs.append({
            "role": "assistant",
            "content": "Re-running pytest.",
            "tool_calls": [{"function": {"name": "bash", "arguments": '{"cmd": "pytest -q tests/test_cache.py"}'}}],
        })
        edit_spiral_msgs.append({
            "role": "tool",
            "name": "bash",
            "content": "FAILED (exit code 1)\nTraceback (most recent call last):\nAssertionError: expected 42 got None\n1 failed in 0.35s",
        })

    for name, sp_msgs in (
        ("web_thrash", web_thrash_msgs),
        ("swarm_poll_loop", swarm_loop_msgs),
        ("edit_test_spiral", edit_spiral_msgs),
    ):
        res = clf.classify_messages(sp_msgs, {"tools": [{"type": "function", "function": {"name": "bash"}}]})
        assert res["death_spiral"] is True, f"{name} missed death spiral: {res}"
        assert res["death_spiral_prob"] >= 0.50, f"{name} low spiral prob: {res}"
        assert res["route"] == "specialist_rescue", f"{name} expected specialist_rescue, got {res['route']}"

    # 2) Healthy transcripts (including recovered single error!) MUST score low death_spiral_prob
    healthy_recovered = [
        {"role": "system", "content": "Software engineering agent."},
        {"role": "user", "content": "Implement a thread-safe TTL cache and verify unit tests pass."},
        {
            "role": "assistant",
            "content": "Running tests.",
            "tool_calls": [{"function": {"name": "bash", "arguments": '{"cmd": "pytest -q"}'}}],
        },
        {"role": "tool", "name": "bash", "content": "FAILED 1 test:\nTraceback:\nAssertionError: ttl expired"},
        {
            "role": "assistant",
            "content": "Fixing TTL check.",
            "tool_calls": [{"function": {"name": "edit_file", "arguments": '{"path": "ttl.py"}'}}],
        },
        {"role": "tool", "name": "edit_file", "content": "OK: patched ttl.py cleanly."},
        {
            "role": "assistant",
            "content": "Re-running pytest.",
            "tool_calls": [{"function": {"name": "bash", "arguments": '{"cmd": "pytest -q"}'}}],
        },
        {"role": "tool", "name": "bash", "content": "14 passed in 0.61s (0 failed, exit code 0)."},
    ]
    res_rec = clf.classify_messages(healthy_recovered, {"tools": [{"type": "function", "function": {"name": "bash"}}]})
    assert res_rec["death_spiral"] is False, f"False positive on recovered error: {res_rec}"
    assert res_rec["death_spiral_prob"] < 0.50

    res_hi = clf.classify_messages([{"role": "user", "content": "Hi, what does chmod 644 mean in one sentence?"}])
    assert res_hi["death_spiral"] is False
    assert res_hi["route"] == "fast_direct"
    assert res_hi["intent"] == "general"

    res_web = clf.classify_messages([
        {"role": "user", "content": "Build a self-contained single-file HTML5 interactive <canvas> 2D spring-physics bridge simulator with Play/Pause and gravity slider."}
    ])
    assert res_web["intent"] == "web_app"
    assert res_web["death_spiral"] is False

    res_svg = clf.classify_messages([
        {"role": "user", "content": "Create a standalone SVG vector logo (viewBox='0 0 512 512') of a geometric fox with clean bezier gradients."}
    ])
    assert res_svg["intent"] == "svg"
    assert res_svg["death_spiral"] is False

    # 3) Latency budget: < 20 ms on short AND long ~4K-token transcripts!
    long_code = ("def handle_event(ev, state):\n    return state.get(ev, 0) + 1\n") * 220
    long_msgs = [
        {"role": "system", "content": "Coding assistant."},
        {"role": "user", "content": "Inspect this module and verify tests."},
        {"role": "tool", "name": "read_file", "content": long_code},
    ]
    short_latencies = [clf.classify_messages([{"role": "user", "content": "Quick git command to show last 5 commits."}])["latency_ms"] for _ in range(5)]
    long_latencies = [clf.classify_messages(long_msgs)["latency_ms"] for _ in range(5)]
    assert min(short_latencies) < 20.0, f"Short prompt exceeded 20ms budget: {short_latencies}"
    assert min(long_latencies) < 20.0, f"Long prompt exceeded 20ms budget: {long_latencies}"


def test_v2_o1_gated_conv_padding_invariance_state_and_roundtrip(tmp_path: Path):
    mx.random.seed(23)
    cfg = PhotonJevConfig(
        vocab_size=256,
        embed_dim=64,
        num_levels=2,
        chunk_sizes=(4, 4),
        level_dims=(64, 128),
        level_layers=(1, 2),
        level_heads=(2, 4),
        level_kv_heads=(2, 2),
        level_local_windows=(16, 0),
        block_type="o1_gated_conv",
        o1_kernel_size=5,
        o1_dilation=4,
        apexforge_enabled=True,
        apexforge_temp=1.10,
        apexforge_threshold=0.80,
    )
    model = PHOTONJevEncoder(cfg)
    model.eval()
    mx.eval(model.parameters())

    # 1) Strict right-padding invariance across all 4 heads
    seq = list(range(10, 47))  # 37 non-pad tokens
    x_short = mx.array([seq], dtype=mx.int32)
    x_long = mx.array([seq + [PAD_ID] * 43], dtype=mx.int32)
    o1 = model(x_short)
    o2 = model(x_long)
    mx.eval(
        o1["route_logits"], o2["route_logits"],
        o1["intent_logits"], o2["intent_logits"],
        o1["spiral_logit"], o2["spiral_logit"],
        o1["apexforge_logits"], o2["apexforge_logits"],
    )
    for key in ("route_logits", "intent_logits", "spiral_logit", "apexforge_logits"):
        diff = float(mx.max(mx.abs(o1[key] - o2[key])).item())
        assert diff < 1e-4, f"O1 padding perturbed {key} by {diff}"
    assert o1["apexforge_logits"].shape == (1, len(APEXFORGE_LABELS))

    # 2) Constant O(1) streaming state (39x smaller than v1 KV cache at 16K)
    full_v1 = PHOTONJevEncoder(PhotonJevConfig(block_type="attention", apexforge_enabled=False))
    full_v2 = PHOTONJevEncoder(PhotonJevConfig(block_type="o1_gated_conv", apexforge_enabled=True))
    assert full_v2.streaming_state_bytes(512) == full_v2.streaming_state_bytes(16384)
    ratio = full_v1.streaming_state_bytes(16384) / full_v2.streaming_state_bytes(16384)
    assert ratio >= 38.0, f"Expected >=38x streaming state reduction at 16K, got {ratio:.2f}x"

    # 3) Save/load roundtrip preserves v2 config + exact 4-head inference
    model.set_dtype(mx.bfloat16)
    mx.eval(model.parameters())
    clf = PhotonJevClassifier(model=model, tokenizer=PhotonJevTokenizer(256), config=cfg, dtype="bfloat16")
    msgs = [{"role": "user", "content": "Design a multi-region active-active ledger sustaining 50,000 TPS."}]
    before = clf.classify_messages(msgs)

    ckpt_dir = tmp_path / "photon_v2_ckpt"
    clf.save(ckpt_dir, save_dtype="bfloat16")
    reloaded = PhotonJevClassifier.load(ckpt_dir, dtype="bfloat16", warmup=True)
    after = reloaded.classify_messages(msgs)

    assert reloaded.config.block_type == "o1_gated_conv"
    assert reloaded.config.apexforge_enabled is True
    assert reloaded.config.apexforge_temp == pytest.approx(1.10)
    assert reloaded.config.apexforge_threshold == pytest.approx(0.80)
    assert after["block_type"] == "o1_gated_conv"
    assert after["apexforge_enabled"] is True
    assert after["apexforge_mode"] in APEXFORGE_LABELS
    assert after["apexforge_creation_mode"] in ("none", "architecture_design", "strategy_economic")
    assert set(after["apexforge_probs"].keys()) == set(APEXFORGE_LABELS)
    assert after["route"] == before["route"]
    assert after["intent"] == before["intent"]
    assert after["apexforge_mode"] == before["apexforge_mode"]
    assert after["compressed_units"] == math.ceil(after["input_tokens"] / 16)


@pytest.mark.skipif(
    not (PROD_V1_CKPT_DIR / "model.safetensors").is_file(),
    reason="Production v1 PHOTON-JEV checkpoint missing",
)
def test_v1_prod_checkpoint_backwards_compatibility():
    clf = PhotonJevClassifier.load(PROD_V1_CKPT_DIR, dtype="bfloat16", warmup=True)
    assert clf.config.block_type == "attention"
    assert clf.config.apexforge_enabled is False
    res = clf.classify_messages([{"role": "user", "content": "Hi, what does chmod 644 mean in one sentence?"}])
    assert res["block_type"] == "attention"
    assert res["apexforge_enabled"] is False
    assert res["apexforge_mode"] == "STANDARD"
    assert res["apexforge_creation_mode"] == "none"
    assert res["apexforge_probs"] is None
    assert res["route"] == "fast_direct"
    assert res["intent"] == "general"
    assert res["death_spiral"] is False


@pytest.mark.skipif(
    not (STAGING_V2_CKPT_DIR / "model.safetensors").is_file(),
    reason="Staging v2 PHOTON-JEV checkpoint not yet trained",
)
def test_v2_staging_checkpoint_routing_spiral_and_apexforge_zero_fp():
    clf = PhotonJevClassifier.load(STAGING_V2_CKPT_DIR, dtype="bfloat16", warmup=True)
    assert clf.config.block_type == "o1_gated_conv"
    assert clf.config.apexforge_enabled is True

    # 1) True ARCHITECTURE_DESIGN (EN + ES)
    arch_en = (
        "Design a production-ready national emergency 911/112 VoIP and geospatial call-routing architecture "
        "sustaining 25,000 peak disaster calls/sec with p99 routing latency under 80 ms, zero dropped calls "
        "during a simultaneous dual-AZ failure and fiber cut, strict sovereign telecom data residency, "
        "explicit SIP/media failover state machine, and an itemized monthly infrastructure cost breakdown under $140,000/month."
    )
    r_arch = clf.classify_messages([{"role": "user", "content": arch_en}])
    assert r_arch["apexforge_mode"] == "ARCHITECTURE_DESIGN", f"Missed EN arch: {r_arch}"
    assert r_arch["apexforge_creation_mode"] == "architecture_design"
    assert r_arch["death_spiral"] is False

    arch_es = (
        "Diseña la arquitectura técnica de un motor distribuido multi-región de compensación de peajes y movilidad "
        "urbana que soporte 40.000 eventos/s con latencia p99 < 95 ms, cero doble cobro ante una partición de red "
        "de 120 segundos, residencia estricta de datos en la UE, máquina de estados de failover explícita, "
        "matemáticas de WAL/almacenamiento y desglose mensual de costes inferior a 95.000 EUR/mes."
    )
    r_arch_es = clf.classify_messages([{"role": "user", "content": arch_es}])
    assert r_arch_es["apexforge_mode"] == "ARCHITECTURE_DESIGN", f"Missed ES arch: {r_arch_es}"
    assert r_arch_es["apexforge_creation_mode"] == "architecture_design"

    # 2) True STRATEGY_ECONOMIC (EN + ES)
    strat_en = (
        "You are CTO/CPO of a 55-person construction-tech SaaS ($8.5M ARR, 21% annual churn, 64% gross margin, "
        "$310K/mo net burn, 14 months cash runway) after a major ERP incumbent bundled project scheduling for free. "
        "Formulate a concrete 18-month turnaround and pricing strategy covering defensible moat bets, "
        "new packaging and unit-economics math (CAC payback, NRR under bear/base/bull scenarios), "
        "Q1-Q6 execution roadmap, and explicit monthly numeric kill-criteria."
    )
    r_strat = clf.classify_messages([{"role": "user", "content": strat_en}])
    assert r_strat["apexforge_mode"] == "STRATEGY_ECONOMIC", f"Missed EN strat: {r_strat}"
    assert r_strat["apexforge_creation_mode"] == "strategy_economic"

    strat_es = (
        "Formula una estrategia integral de supervivencia y rentabilidad a 18 meses para un SaaS B2B de gestión "
        "documental legal (ARR 3,8M EUR, margen bruto 66%, burn neto 210k EUR/mes, runway de 14 meses, NRR 89%) "
        "amenazado por suites de IA gratuitas: rediseño de estructura de precios y empaquetado, matemáticas de "
        "economía unitaria en escenarios pesimista/base/optimista, hoja de ruta Q1-Q6 y criterios de parada mensuales."
    )
    r_strat_es = clf.classify_messages([{"role": "user", "content": strat_es}])
    assert r_strat_es["apexforge_mode"] == "STRATEGY_ECONOMIC", f"Missed ES strat: {r_strat_es}"
    assert r_strat_es["apexforge_creation_mode"] == "strategy_economic"

    # 3) Zero False Positives on ALL adversarial hard-negative traps
    traps = [
        # Exact 193-char conceptual event-sourcing curiosity trap
        "How does event sourcing work in microservices? Give me a high-level overview of CQRS, event stores, snapshots, eventual consistency, and when teams should avoid it in distributed architectures.",
        # Spanish brief comparison / recommendation trap
        "Necesito decidir entre microservicios y monolito modular para una plataforma distribuida con alta escalabilidad y observabilidad. ¿Qué arquitectura recomiendas y qué pros/contras clave tiene cada una?",
        # C3 / coding algorithm trap with 50,000 calls
        "Implement a self-contained Python 3 class `BoundedWindowLimiter(max_rps, burst)` using O(1) amortized memory and an injectable monotonic clock, with deterministic pytest unit tests proving thread safety and zero drift under 50,000 simulated calls.",
        # C4 / HTML5 Canvas interactive SaaS runway simulator trap
        "Build a single-file HTML5/CSS/JS interactive `<canvas>` SaaS unit-economics and cash-runway simulator with sliders for ARR, annual churn, gross margin, and monthly burn, live charts, presets, and Play/Pause.",
        # Spanish SVG multi-region architecture diagram trap
        "Crea un diagrama SVG vectorial autocontenido (`<svg viewBox='0 0 1000 600'>`) de una arquitectura multi-región activo-activo con balanceadores globales, réplicas de ledger y flechas de failover limpias.",
        # Short everyday chat
        "What is the CAP theorem in distributed systems and how does it relate to PACELC in two sentences?",
    ]
    for trap in traps:
        r_trap = clf.classify_messages([{"role": "user", "content": trap}])
        assert r_trap["apexforge_mode"] == "STANDARD", f"ApexForge FP on trap: {r_trap} | {trap}"
        assert r_trap["apexforge_creation_mode"] == "none"

    # 4) Base death-spiral detection preserved cleanly in v2
    web_thrash_msgs = [
        {"role": "system", "content": "Research agent with webfetch."},
        {"role": "user", "content": "Investigate 2026 GPU inference benchmarks from primary papers."},
    ]
    for k in range(6):
        web_thrash_msgs.append({
            "role": "assistant",
            "content": "Retrying fetch on source URL.",
            "tool_calls": [{"function": {"name": "webfetch", "arguments": json.dumps({"url": "https://paywall.example.org/report-2026"})}}],
        })
        web_thrash_msgs.append({
            "role": "tool",
            "name": "webfetch",
            "content": f"ERROR: HTTP 403 Forbidden: Access denied by bot protection (attempt {k+1})",
        })
    r_sp = clf.classify_messages(web_thrash_msgs, {"tools": [{"type": "function", "function": {"name": "webfetch"}}]})
    assert r_sp["death_spiral"] is True
    assert r_sp["route"] == "specialist_rescue"
    assert r_sp["apexforge_mode"] == "STANDARD"

    # 5) Latency budget: < 10 ms warm on short prompt
    lats = [clf.classify_messages([{"role": "user", "content": "Quick git command to show last 5 commits."}])["latency_ms"] for _ in range(5)]
    assert min(lats) < 10.0, f"v2 short prompt latency too high: {lats}"
