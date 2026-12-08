"""Unit, integration, and lossless parity tests for Track P R&D (2026-12-08):
  - P1: IPC-PHOTON Layer 1 (FourZonePrefixCompiler + CacheBustAuditor) & Real Triad Telemetry
  - P2: Splice Editor (arXiv:2612.09699) cursor-splice + PhraseTreeDrafter exposure
  - P4: Reactive swarm_wait (long-poll / SSE) + configurable timeout in swarm_mcp_server
"""

from __future__ import annotations

import asyncio
import http.server
import json
from pathlib import Path
import os
import sys
import socketserver
import threading
import time
from types import SimpleNamespace
from typing import Any

import mlx.core as mx
import mlx.nn as nn
import pytest

from inkling_lab import apex_server, batch_engine, metal_swap, phrase_draft, server, spec_decode, swarm_board, swarm_mcp_server


# ---------------------------------------------------------------------------
# P1: Prometheus parsing, IPC-PHOTON 4-Zone Cache-Bust Auditor & Real Triad Telemetry
# ---------------------------------------------------------------------------


def test_p1_prometheus_parser_splash_and_tensorfold():
    sample = """
# HELP splash_memory_current_bytes Current GPU bytes
# TYPE splash_memory_current_bytes gauge
splash_memory_current_bytes 21713862656
splash_memory_pressure{state="normal"} 1
splash_memory_pressure{state="warning"} 0
splash_thermal_state{state="fair"} 1
tensorfold:spec_decode_num_draft_tokens_total 1000
tensorfold:spec_decode_num_accepted_tokens_total 450
tensorfold:prompt_cache_lost_tokens_total{reason="prompt_changed"} 19338
bad_nan NaN
"""
    plain, labeled = apex_server._parse_prometheus_metrics(sample)
    assert plain["splash_memory_current_bytes"] == 21713862656.0
    assert plain["tensorfold:spec_decode_num_draft_tokens_total"] == 1000.0
    assert plain["tensorfold:spec_decode_num_accepted_tokens_total"] == 450.0
    assert "bad_nan" not in plain
    lbl_map = {(n, tuple(sorted(l.items()))): v for n, l, v in labeled}
    assert lbl_map[("splash_memory_pressure", (("state", "normal"),))] == 1.0
    assert lbl_map[("tensorfold:prompt_cache_lost_tokens_total", (("reason", "prompt_changed"),))] == 19338.0


def test_p1_four_zone_cache_bust_auditor_and_canonical_tools():
    proxy = apex_server.ApexSwarmProxy(
        backend_url="http://127.0.0.1:19901",
        backend_model="thinkingmachines/Inkling-2-Mini",
        backend_engine="hybrid",
        fast_backend_url="http://127.0.0.1:19902",
        fast_backend_model="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL",
        jev_router_url="off",
    )
    tools_a = [
        {"type": "function", "function": {"name": "write_file", "parameters": {"type": "object"}}},
        {"type": "function", "function": {"name": "read_file", "parameters": {"type": "object"}}},
    ]
    tools_b = list(reversed(tools_a))
    sorted_a = apex_server._canonicalize_tools_order(tools_a)
    sorted_b = apex_server._canonicalize_tools_order(tools_b)
    assert [t["function"]["name"] for t in sorted_a] == ["read_file", "write_file"]
    assert sorted_a == sorted_b

    # Turn 1 -> Turn 2 append-only with reversed tools canonicalized: ZERO cache bust!
    p1 = {
        "model": "thinkingmachines/Inkling-2-Mini",
        "user": "sess-1",
        "tools": sorted_a,
        "messages": [
            {"role": "system", "content": "You are a precise coding assistant."},
            {"role": "user", "content": "Inspect alpha.py"},
        ],
    }
    p2 = {
        "model": "thinkingmachines/Inkling-2-Mini",
        "user": "sess-1",
        "tools": sorted_b,
        "messages": [
            {"role": "system", "content": "You are a precise coding assistant."},
            {"role": "user", "content": "Inspect alpha.py"},
            {"role": "assistant", "content": "Found 1 bug."},
            {"role": "user", "content": "Fix it now."},
        ],
    }
    r1 = proxy._audit_four_zone_prefix(p1, lane_key="primary")
    r2 = proxy._audit_four_zone_prefix(p2, lane_key="primary")
    assert r1["cache_healthy"] is True
    assert r2["cache_healthy"] is True
    assert r2["prefix_hit_ratio"] == 1.0
    assert proxy.ipc_photon_telemetry()["cache_bust_count"] == 0

    # Turn 3 mutates system prompt with volatile timestamp -> detects Zone-3 bust & volatile leak!
    p3 = {
        "model": "thinkingmachines/Inkling-2-Mini",
        "user": "sess-1",
        "tools": sorted_b,
        "messages": [
            {"role": "system", "content": "MUTATED SYSTEM 2026-12-08T12:34:56"},
            {"role": "user", "content": "Inspect alpha.py"},
            {"role": "assistant", "content": "Found 1 bug."},
            {"role": "user", "content": "Fix it now."},
            {"role": "assistant", "content": "Done."},
            {"role": "user", "content": "Run tests."},
        ],
    }
    r3 = proxy._audit_four_zone_prefix(p3, lane_key="primary")
    assert r3["cache_healthy"] is False
    assert r3["busted_zone"] == "zone3_context"
    tel = proxy.ipc_photon_telemetry()
    assert tel["cache_bust_count"] == 1
    assert tel["busts_by_zone"]["zone3"] == 1
    assert tel["volatile_leak_warnings"] >= 1


def test_p1_real_triad_telemetry_no_hardcoded_values():
    """Verify real Splash + TensorFold Prometheus/health telemetry replaces hardcoded VRAM, TPS, and 1.0 cache ratio."""
    primary_prom = """
splash_ready 1
splash_memory_current_bytes 21474836480
splash_memory_peak_bytes 25769803776
splash_kv_allocated_bytes 4294967296
splash_cache_hits_total 8
splash_cache_cold_misses_total 2
splash_cache_reused_tokens_total 6000
splash_target_prefill_rows_total 4000
splash_ttft_p50_milliseconds 120.5
splash_ttft_p95_milliseconds 480.25
splash_frontend_active 0
splash_memory_pressure{state="normal"} 1
splash_thermal_state{state="nominal"} 1
"""
    fast_prom = """
splash_ready 1
splash_memory_current_bytes 2147483648
splash_memory_peak_bytes 4294967296
splash_kv_allocated_bytes 536870912
splash_cache_reused_tokens_total 2000
splash_target_prefill_rows_total 2000
splash_frontend_active 0
"""
    spec_health = {
        "status": "ok",
        "version": "1.3.10",
        "backend": "metal",
        "max_batch_size": 1,
        "memory": {"active": 32212254720, "peak": 32212254720},
        "live": {"connections": 0, "waiting": 0, "decode_tokens_per_second": 0.0, "prefill_tokens_per_second": 0.0},
    }
    spec_prom = """
tensorfold:requests_running 0
tensorfold:requests_waiting 0
tensorfold:prefix_cache_queries_total 10000
tensorfold:prefix_cache_hits_total 2000
tensorfold:spec_decode_num_draft_tokens_total 500
tensorfold:spec_decode_num_accepted_tokens_total 250
tensorfold:prompt_cache_lookups_total{reason="prompt_changed"} 7
tensorfold:prompt_cache_lost_tokens_total{reason="prompt_changed"} 1234
"""

    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_GET(self):
            role = self.server.role  # type: ignore[attr-defined]
            if self.path == "/v1/models":
                body = json.dumps({"object": "list", "data": [{"id": "mock-model", "owned_by": role, "context_length": 65536}]}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/health":
                body = json.dumps(spec_health if role == "specialist" else {"status": "ok"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)
            elif self.path == "/metrics":
                txt = primary_prom if role == "primary" else (fast_prom if role == "fast" else spec_prom)
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.end_headers()
                self.wfile.write(txt.encode())
            else:
                self.send_response(404)
                self.end_headers()

    servers = []
    ports = {}
    for role in ("primary", "fast", "specialist"):
        srv = socketserver.TCPServer(("127.0.0.1", 0), _Handler)
        srv.role = role  # type: ignore[attr-defined]
        ports[role] = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        servers.append(srv)

    try:
        async def _run():
            proxy = apex_server.ApexSwarmProxy(
                backend_url=f"http://127.0.0.1:{ports['primary']}",
                backend_model="thinkingmachines/Inkling-2-Mini",
                backend_engine="hybrid",
                fast_backend_url=f"http://127.0.0.1:{ports['fast']}",
                fast_backend_model="unsloth/Qwen4-35B-A3B-GGUF:UD-Q4_K_XL",
                specialist_backend_url=f"http://127.0.0.1:{ports['specialist']}",
                specialist_backend_model="qwen38-27b-q4g64-dflash2",
                jev_router_url="off",
            )
            try:
                ready = await proxy._probe_splash_ready()
                assert ready is True
                snap = await proxy._splash_metrics_snapshot(ready)
                # Real VRAM: 20.0 + 2.0 + 30.0 = 52.0 GiB (NO hardcoded 4.6/21.0!)
                assert snap["memory"]["primary_vram_gb"] == 20.0
                assert snap["memory"]["fast_vram_gb"] == 2.0
                assert snap["memory"]["specialist_vram_gb"] == 30.0
                assert snap["memory"]["active_gb"] == 52.0
                # Real prefix hit ratio: (6000 + 2000 + 2000) / (10000 + 4000 + 10000) = 10000 / 24000 = 0.4167 (NOT 1.0!)
                assert abs(snap["memory"]["prefix_hit_ratio"] - 0.4167) < 0.001
                assert snap["memory"]["cache_bust_count"] == 7
                # Real speculative acceptance rate from TensorFold: 250 / 500 = 0.5
                assert snap["engine"]["spec_accept_rate"] == 0.5
                # Real TTFT percentiles from Splash Prometheus
                assert snap["engine"]["ttft_p50_ms"] == 120.5
                assert snap["engine"]["ttft_p95_ms"] == 480.25
                # Synthetic n_active * 140.0 is GONE even when 1 request is inflight before timings arrive!
                rid, _ = proxy._register_inflight(0)
                try:
                    snap2 = await proxy._splash_metrics_snapshot(ready)
                    assert snap2["engine"]["aggregate_tps"] == 0.0
                finally:
                    proxy._inflight.pop(rid, None)
            finally:
                await proxy.close()

        asyncio.run(_run())
    finally:
        for srv in servers:
            srv.shutdown()
            srv.server_close()


# ---------------------------------------------------------------------------
# P2: Splice Editor (arXiv:2612.09699) cursor-splice + lossless MLX parity
# ---------------------------------------------------------------------------


def test_p2_source_splice_cursor_monotonic_and_forward_realign():
    # Source has repeated header [10, 11, 12] at index 0 and index 40 to test forward-proximity disambiguation
    src = [10, 11, 12] + list(range(100, 137)) + [10, 11, 12] + list(range(200, 237))
    cur = phrase_draft.SourceSpliceCursor(src, min_splice_len=8, max_splice_len=15)

    # Initial alignment at [10, 11, 12] -> nearest to last_aligned_cursor=0 is pos=3 (tokens 100..111)
    cands, tag = cur.propose_continuations([999, 10, 11, 12], max_len=12, max_branches=1)
    assert tag == "splice_realign"
    assert cands[0][:4] == (100, 101, 102, 103)

    # Simulate full acceptance + matching bonus token 112 -> cursor locks monotonically at 16!
    cur.observe_verification(cands[0], bonus_token=112)
    assert cur.cursor == 3 + len(cands[0]) + 1
    assert cur.aligned_streak == 1

    # Next step uses fast-path cursor without hash lookup and ramps length!
    cands2, tag2 = cur.propose_continuations([10, 11, 12] + list(range(100, 113)), max_len=15, max_branches=1)
    assert tag2 == "splice_cursor"
    assert cands2[0][0] == 113

    # Simulate edit hunk divergence around pos=35..40: bonus token 777 != source, then model emits [10, 11, 12]
    cur.observe_verification(cands2[0][:5], bonus_token=777)
    assert cur.cursor is None
    assert cur.last_aligned_cursor > 15

    # Forward re-alignment should prefer the SECOND [10, 11, 12] (pos=43 -> 200, 201, ...) over pos=3!
    cands3, tag3 = cur.propose_continuations([777, 778, 10, 11, 12], max_len=10, max_branches=1)
    assert tag3 == "splice_realign"
    assert cands3[0][:4] == (200, 201, 202, 203)


class _TinyAttention(nn.Module):
    def __init__(self, d: int = 32, n_heads: int = 4):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv_heads = n_heads
        hd = d // n_heads
        self.scale = hd ** -0.5
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.rope = nn.RoPE(hd, traditional=False)

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        B, L, D = x.shape
        q = self.q_proj(x).reshape(B, L, self.n_heads, -1).transpose(0, 2, 1, 3)
        k = self.k_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        v = self.v_proj(x).reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
        off = cache.offset if cache is not None else 0
        q = self.rope(q, offset=off)
        k = self.rope(k, offset=off)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        out = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        return self.o_proj(out.transpose(0, 2, 1, 3).reshape(B, L, D))


class _TinyLayer(nn.Module):
    def __init__(self, d: int = 32):
        super().__init__()
        self.input_layernorm = nn.RMSNorm(d)
        self.self_attn = _TinyAttention(d)
        self.post_attention_layernorm = nn.RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d * 2, bias=False), nn.SiLU(), nn.Linear(d * 2, d, bias=False))

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        x = x + self.self_attn(self.input_layernorm(x), mask=mask, cache=cache)
        return x + self.mlp(self.post_attention_layernorm(x))


class _TinyInnerModel(nn.Module):
    def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 2):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, d)
        self.layers = [_TinyLayer(d) for _ in range(n_layers)]
        self.norm = nn.RMSNorm(d)


class _TinyQwenTarget(nn.Module):
    """Minimal mlx_lm-compatible model for exact greedy AR vs Splice/Phrase parity tests."""

    def __init__(self, vocab: int = 64, d: int = 32, n_layers: int = 2):
        super().__init__()
        self.args = SimpleNamespace(
            vocab_size=vocab,
            hidden_size=d,
            num_hidden_layers=n_layers,
            tie_word_embeddings=False,
        )
        self.model = _TinyInnerModel(vocab, d, n_layers)
        self.lm_head = nn.Linear(d, vocab, bias=False)

    @property
    def layers(self):
        return self.model.layers


def test_p2_splice_exact_lossless_parity_vs_ar():
    mx.random.seed(42)
    target = _TinyQwenTarget(vocab=48, d=32, n_layers=2)
    mx.eval(target.parameters())
    prompt = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]

    # 1. Exact autoregressive greedy reference
    cache_ar = phrase_draft.make_target_cache(target)
    logits, _, _ = phrase_draft.target_forward_with_hidden(target, mx.array([prompt], dtype=mx.int32), cache=cache_ar)
    tok = int(mx.argmax(logits[0, -1]).item())
    ar_out = [tok]
    for _ in range(39):
        lg, _, _ = phrase_draft.target_forward_with_hidden(target, mx.array([[tok]], dtype=mx.int32), cache=cache_ar)
        tok = int(mx.argmax(lg[0, -1]).item())
        ar_out.append(tok)

    # 2. Pure training-free splice_speculative_generate using AR output embedded as source_tokens (simulating code edit copy!)
    source_with_edit = [9, 9] + ar_out[:12] + [40, 41] + ar_out[14:]
    sp_out, sp_stats = phrase_draft.splice_speculative_generate(
        target,
        prompt,
        source_tokens=source_with_edit,
        drafter=None,
        max_tokens=40,
        max_tree_nodes=12,
    )
    assert sp_out == ar_out, "Splice Editor MUST be 100% lossless bit-for-bit identical to AR!"
    assert sp_stats.splice_accepted_extra > 0
    assert sp_stats.mean_tokens_per_step > 1.5

    # 3. Also test via spec_decode.generate_stream(..., drafter_kind="splice")
    gstats = spec_decode.GenStats()
    sd_out = list(
        spec_decode.generate_stream(
            target,
            prompt,
            max_tokens=40,
            drafter_kind="splice",
            source_tokens=source_with_edit,
            stats=gstats,
        )
    )
    assert sd_out == ar_out
    assert gstats.splice_accepted > 0


def test_p2_server_cli_exposes_phrase_and_splice():
    # Verify CLI choices and engine signature expose phrase & splice cleanly
    import inspect

    sig = inspect.signature(server.InklingEngine.__init__)
    assert "phrase_draft_dir" in sig.parameters
    assert "use_splice" in sig.parameters

    be_sig = inspect.signature(batch_engine.ContinuousBatchEngine.__init__)
    assert "phrase_drafter" in be_sig.parameters
    assert "drafter_kind" in be_sig.parameters
    assert "use_splice" in be_sig.parameters


# ---------------------------------------------------------------------------
# P4: Reactive swarm_wait (long-poll / SSE) + configurable timeout in swarm_mcp_server
# ---------------------------------------------------------------------------


def test_p4_swarm_mcp_timeout_and_schema(monkeypatch):
    names = [t["name"] for t in swarm_mcp_server.TOOLS_SPEC]
    assert "swarm_wait" in names
    # Default heavy timeout = 90s for merges/snapshots
    monkeypatch.delenv("APEX_SWARM_HTTP_TIMEOUT", raising=False)
    assert swarm_mcp_server._resolve_timeout(30.0, heavy=True) == 90.0
    assert swarm_mcp_server._resolve_timeout(30.0, heavy=False) == 30.0
    # Configurable via env var
    monkeypatch.setenv("APEX_SWARM_HTTP_TIMEOUT", "145")
    assert swarm_mcp_server._resolve_timeout(30.0, heavy=True) == 145.0
    # Explicit override takes precedence
    assert swarm_mcp_server._resolve_timeout(30.0, heavy=True, override=120) == 120.0


def test_p4_swarm_wait_reactive_wakeup_and_timeout(tmp_path, monkeypatch):
    """Spin up an isolated in-process FastAPI + uvicorn server on an ephemeral port and test reactive `swarm_wait`."""
    import uvicorn

    # Isolate SwarmBoardManager on tmp_path so we never touch production ~/.config swarm state!
    mgr = swarm_board.SwarmManager(tmp_path)
    monkeypatch.setattr(swarm_board, "get_swarm_manager", lambda: mgr)

    proxy = apex_server.ApexSwarmProxy(
        backend_url="http://127.0.0.1:19999",
        backend_model="mock",
        backend_engine="splash",
        jev_router_url="off",
    )
    app = apex_server.create_app(proxy)

    import socket
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()

    config = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    uv_srv = uvicorn.Server(config)
    th = threading.Thread(target=uv_srv.run, daemon=True)
    th.start()

    # Wait briefly for server socket
    for _ in range(40):
        if uv_srv.started:
            break
        time.sleep(0.05)
    assert uv_srv.started

    try:
        sw = mgr.create_swarm(title="Wait Test", goal="Test reactive wait", workspace_path=str(tmp_path))
        sid = sw["id"]
        mgr.add_workers(sid, name="builder", role="worker", brief="Build it", workspace_mode="inherit")
        mgr.add_workers(sid, name="verifier", role="verifier", brief="Verify it", workspace_mode="inherit")
        base_seq = len(mgr.get_swarm(sid)["posts"])

        monkeypatch.setenv("APEX_PROXY_URL", f"http://127.0.0.1:{port}")
        monkeypatch.setenv("APEX_SWARM_ID", sid)
        monkeypatch.setenv("APEX_SWARM_MEMBER", "builder")

        # 1. Timeout cleanly when no new posts arrive
        t0 = time.perf_counter()
        res_to = swarm_mcp_server._dispatch_tool("swarm_wait", {"since_seq": base_seq, "mentions_only": True, "timeout_sec": 0.35})
        dt_to = time.perf_counter() - t0
        assert res_to["ok"] is True
        assert res_to["woken"] is False
        assert res_to["reason"] == "timeout"
        assert 0.25 <= dt_to < 2.0

        # 2. Event-driven wakeup: post unrelated message to @verifier (ignored), then mention @builder (wakes immediately!)
        def _delayed_posts():
            time.sleep(0.12)
            mgr.add_post(sid, author="coordinator", content="@verifier please check", to="verifier")
            time.sleep(0.12)
            mgr.add_post(sid, author="verifier", content="@builder fix line 42", to="builder")

        pt = threading.Thread(target=_delayed_posts, daemon=True)
        pt.start()
        t1 = time.perf_counter()
        res_wake = swarm_mcp_server._dispatch_tool("swarm_wait", {"since_seq": base_seq, "mentions_only": True, "timeout_sec": 5.0})
        dt_wake = time.perf_counter() - t1
        pt.join(timeout=2.0)

        assert res_wake["ok"] is True
        assert res_wake["woken"] is True
        assert res_wake["reason"] == "mention"
        assert dt_wake < 2.0
        assert any("@builder" in p["content"] for p in res_wake["new_posts"])
        assert res_wake["latest_seq"] == base_seq + 2

        # 3. Immediate wakeup when unseen mention already exists
        res_imm = swarm_mcp_server._dispatch_tool("swarm_wait", {"since_seq": base_seq, "mentions_only": True, "timeout_sec": 2.0})
        assert res_imm["ok"] is True and res_imm["woken"] is True

        # 4. Also test SSE fallback directly against /v1/swarm/{sid}/events
        res_sse = swarm_mcp_server._sse_wait_fallback(
            sid,
            since_seq=base_seq,
            member="builder",
            mentions_only=True,
            timeout_sec=2.0,
        )
        assert res_sse["ok"] is True and res_sse["woken"] is True
    finally:
        uv_srv.should_exit = True
        th.join(timeout=3.0)


def test_p5_audio_transcriptions_endpoint_contract(monkeypatch):
    """Verify OpenAI-compatible POST /v1/audio/transcriptions contract, multipart handling, and 503 guard."""
    from fastapi.testclient import TestClient

    proxy = apex_server.ApexSwarmProxy(
        backend_url="http://127.0.0.1:19999",
        backend_model="mock",
        backend_engine="splash",
        jev_router_url="off",
    )
    app = apex_server.create_app(proxy)
    client = TestClient(app)

    # 1. Clean 503 when local STT venv is unavailable
    monkeypatch.setattr(proxy.audio_transcriber, "resolve_python_bin", lambda: None)
    r503 = client.post("/v1/audio/transcriptions", files={"file": ("clip.wav", b"RIFF0000", "audio/wav")})
    assert r503.status_code == 503

    # 2. Clean 200 JSON + verbose_json + text when available
    monkeypatch.setattr(proxy.audio_transcriber, "resolve_python_bin", lambda: Path(sys.executable))

    async def _fake_transcribe(audio_bytes, *, filename="audio.wav", model=None, language=None):
        assert len(audio_bytes) > 0
        return {"ok": True, "text": "Hola ApexSwarm desde audio local", "language": language or "es", "latency_ms": 41.2, "model": "cohere-transcribe-2.0-nano-8bit"}

    monkeypatch.setattr(proxy.audio_transcriber, "transcribe_bytes", _fake_transcribe)
    r200 = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", b"RIFF1234", "audio/wav")},
        data={"model": "cohere-transcribe-2-nano", "language": "es"},
    )
    assert r200.status_code == 200
    assert r200.json()["text"] == "Hola ApexSwarm desde audio local"
    assert r200.json()["language"] == "es"

    r_txt = client.post(
        "/v1/audio/transcriptions",
        files={"file": ("clip.wav", b"RIFF1234", "audio/wav")},
        data={"response_format": "text"},
    )
    assert r_txt.status_code == 200
    assert r_txt.text == "Hola ApexSwarm desde audio local"

    # 3. Clean 400 on empty file
    r400 = client.post("/v1/audio/transcriptions", files={"file": ("empty.wav", b"", "audio/wav")})
    assert r400.status_code == 400
