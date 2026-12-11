"""Automated regression & verification suite for R&D Track A (2026-12-08).

Covers:
- A1: Deterministic Anti-LLM-UI-Smells linter (birep 2026-12-06/08) in StudioBrowserLab
      + Motivated Move rubric & OpenCode v2.4.6-style automatic Media Recovery in studio_review_agent.py
- A2: ACP schema-v1.36.1 granular permissions & SSE timeout fix verification (Swift sources)
- A3: web_ui.html DOM Element Picker (Morph Code v4.0.0), Device Viewports, FreeHand Resource Meter,
      visible localStorage QuotaExceededError guard, and local Push-to-Talk Mic client
- A4(b): Parallel offline Three.js r187 ESM/WebGPU bundle resolution in StudioBrowserLab
"""

from __future__ import annotations

import asyncio
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "inkling_lab"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from inkling_lab.studio_browser_lab import (
    StudioBrowserLab,
    _UI_SMELL_AUDIT_JS,
    get_local_three_js_bytes,
    get_local_three_r187_asset,
)
from inkling_lab.studio_review_agent import (
    REVIEW_AGENT_TOOLS,
    _MOTIVATED_MOVE_RUBRIC,
    call_chat_with_media_recovery,
    recover_media_and_payload,
)


SLOPPY_HTML = """<!doctype html><html><head><style>
body { background:#0b0f19; color:#f8fafc; font-family:Inter,sans-serif; padding:24px; }
.aurora { position:fixed; top:0; left:0; width:360px; height:360px; background:radial-gradient(circle,#6366f1,#8b5cf6); filter:blur(60px); opacity:0.5; }
.eyebrow { font-family:JetBrains Mono,monospace; font-size:11px; letter-spacing:2px; text-transform:uppercase; color:#94a3b8; }
@keyframes pulseDot { 0%,100%{opacity:1} 50%{opacity:0.3} }
.badge { display:inline-block; padding:4px 10px; border-radius:999px; animation:pulseDot 1.5s infinite; background:#10b981; }
.btn-p { background:linear-gradient(135deg,#6366f1,#8b5cf6); color:#fff; padding:10px 18px; border:0; border-radius:8px; }
.btn-s { background:linear-gradient(135deg,#4f46e5,#a855f7); color:#fff; padding:10px 18px; border:0; border-radius:8px; }
.card { border:1px solid #334155; border-radius:12px; padding:14px; margin:8px 0; min-width:200px; min-height:70px; }
</style></head><body>
<div class="aurora"></div>
<div class="eyebrow">// 01 — CORE MODULE</div>
<h1>🚀 Supercharge your workflow</h1>
<p>It's not just a dashboard — it's your next-generation platform. All files processed locally in your browser for privacy.</p>
<span class="badge">SYSTEM READY</span>
<button class="btn-p">✨ Unleash AI</button>
<button class="btn-s">💡 Pro Features</button>
<div class="card"><div class="card"><div class="card">Nested card inception</div></div></div>
</body></html>"""

CLEAN_HTML = """<!doctype html><html><head><style>
body { background:#fafafa; color:#111827; font-family:-apple-system,BlinkMacSystemFont,sans-serif; max-width:760px; margin:40px auto; padding:0 20px; }
h1 { font-size:28px; margin-bottom:8px; }
p { color:#374151; line-height:1.6; }
button { background:#111827; color:#fff; border:0; padding:10px 16px; border-radius:6px; }
</style></head><body>
<h1>Open Issues</h1>
<p>Assign bugs, track progress, and ship releases.</p>
<button>New Issue</button>
</body></html>"""


# --- A1: Anti-Slop Linter + Media Recovery ---


def test_a1_review_tools_include_ui_smell_audit_and_rubric():
    inspect_tool = next(t for t in REVIEW_AGENT_TOOLS if t["function"]["name"] == "browser_inspect")
    modes = inspect_tool["function"]["parameters"]["properties"]["mode"]["enum"]
    assert "ui_smell_audit" in modes
    assert "MOTIVATED MOVE" in _MOTIVATED_MOVE_RUBRIC


def test_a1_recover_media_and_payload_trims_oldest_images_and_recovers_on_413():
    fake_b64 = "data:image/jpeg;base64," + ("A" * 32_000)
    msgs = [{"role": "system", "content": "sys"}]
    for i in range(6):
        msgs.append({
            "role": "user",
            "content": [{"type": "text", "text": f"turn {i}"}, {"type": "image_url", "image_url": {"url": fake_b64}}],
        })

    cleaned, stats = recover_media_and_payload(msgs, max_inline_images=2)
    assert stats["trimmed_images"] == 4
    assert stats["saved_chars"] >= 120_000
    remaining = sum(
        1 for m in cleaned if isinstance(m.get("content"), list)
        for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url"
    )
    assert remaining == 2
    # Newest turns (4 & 5) kept verbatim
    assert cleaned[-1]["content"][1]["type"] == "image_url"
    assert cleaned[-2]["content"][1]["type"] == "image_url"

    attempts = []

    async def flaky_chat(req):
        imgs = sum(
            1 for m in req["messages"] if isinstance(m.get("content"), list)
            for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url"
        )
        attempts.append(imgs)
        if imgs > 1:
            raise RuntimeError("HTTP 413 Payload Too Large: too many images")
        return {"choices": [{"message": {"content": "recovered"}}]}

    resp, rstats = asyncio.run(call_chat_with_media_recovery(flaky_chat, {"messages": msgs}, max_inline_images=2))
    assert resp["choices"][0]["message"]["content"] == "recovered"
    assert attempts == [2, 1]
    assert rstats["recovery_retries"] == 1


def test_a1_playwright_ui_smell_audit_detects_all_7_smells_and_zero_false_positives():
    async def _run():
        async with StudioBrowserLab() as lab:
            if not lab.available:
                pytest.skip("Playwright unavailable")
            await lab.reload(SLOPPY_HTML, viewport="desktop", csp_mode="relaxed", settle_ms=150)
            slop = await lab.inspect("ui_smell_audit")
            await lab.reload(CLEAN_HTML, viewport="desktop", csp_mode="relaxed", settle_ms=150)
            clean = await lab.inspect("ui_smell_audit")
            return slop, clean

    slop, clean = asyncio.run(_run())
    expected_cats = {
        "monospace_eyebrow",
        "context_leakage",
        "fake_pulsing_telemetry",
        "purple_aurora_monoculture",
        "card_inception",
        "emoji_control_decoration",
        "performative_marketing_copy",
    }
    assert expected_cats.issubset(set(slop["by_category"].keys()))
    assert slop["elapsed_ms"] < 20.0
    assert clean["smell_count"] == 0
    assert clean["score"] == 10.0
    assert clean["elapsed_ms"] < 20.0


# --- A2: Static verification of ACP permission guards & SSE timeout fix ---


def test_a2_swift_acp_security_and_sse_timeout_fix():
    acp_swift = (ROOT / "macos/Packages/LocalHarnessKit/Sources/LocalHarnessKit/ACPHarnessSession.swift").read_text(encoding="utf-8")
    assert "evaluatePermissionPolicy(" in acp_swift
    assert "isPathInsideWorkspace(" in acp_swift
    assert "isDestructiveCommand(" in acp_swift
    assert "quota/status_update" in acp_swift
    assert "setSpeedOption(" in acp_swift

    stack_swift = (ROOT / "macos/ApexSwarmControlApp/Sources/ApexSwarmControlApp/StackController.swift").read_text(encoding="utf-8")
    assert "telemetrySSESession" in stack_swift
    assert "request.timeoutInterval = 300" in stack_swift
    assert "request.timeoutInterval = 3\n" not in stack_swift


# --- A3: web_ui.html Playwright E2E (Picker, Viewports, Meter, Quota Guard, Mic, 0 JS errors) ---


def test_a3_web_ui_picker_viewports_meter_quota_guard_and_mic_playwright():
    from playwright.async_api import async_playwright

    html = (ROOT / "inkling_lab" / "web_ui.html").read_text(encoding="utf-8")

    async def _run():
        console_errors: list[str] = []
        page_errors: list[str] = []
        async with async_playwright() as p:
            browser = await p.chromium.launch(headless=True)
            ctx = await browser.new_context(viewport={"width": 1440, "height": 900})
            page = await ctx.new_page()

            async def route_handler(route):
                url = route.request.url
                if url == "http://apex-ui.local/index.html":
                    await route.fulfill(status=200, content_type="text/html; charset=utf-8", body=html)
                elif "/telemetry/stream" in url or "/events" in url:
                    await route.fulfill(status=200, content_type="text/event-stream", body=": ping\n\n")
                elif "/v1/audio/transcriptions" in url:
                    await route.fulfill(status=200, content_type="application/json", body='{"text":"corrige el timeout SSE"}')
                elif "/v1/" in url or "/health" in url:
                    await route.fulfill(status=200, content_type="application/json", body='{"ok":true}')
                else:
                    await route.continue_()

            await page.route("**/*", route_handler)
            page.on("console", lambda m: console_errors.append(m.text) if m.type == "error" else None)
            page.on("pageerror", lambda e: page_errors.append(str(e)))

            await page.goto("http://apex-ui.local/index.html", wait_until="domcontentloaded")
            await page.wait_for_timeout(350)

            smells = await page.evaluate(_UI_SMELL_AUDIT_JS)

            # Inject preview artifact
            await page.evaluate("""() => {
              const ui = window.__apexUI;
              const sess = ui.state.sessions[0];
              sess.artifacts.push({
                id: 'art_rd_1', version: 1, kind: 'html', title: 'Test v1',
                code: '<!doctype html><html><body style="padding:24px;background:#111;color:#fff;"><button id="buyBtn" style="padding:10px 20px;background:#0ea5e9;color:#fff;border:0;">Checkout</button></body></html>'
              });
              sess.activeArtifactIdx = 0;
              ui.state.showArtPane = true;
              document.getElementById('artCol').classList.remove('hidden');
              document.getElementById('artReloadBtn').click();
            }""")
            await page.wait_for_timeout(300)

            # Viewports
            vps = {}
            for vp in ("tablet", "mobile", "desktop"):
                await page.click(f'#viewportPills .depth-pill[data-vp="{vp}"]')
                await page.wait_for_timeout(60)
                vps[vp] = await page.evaluate("() => document.getElementById('artFrame').style.width")

            # DOM Element Picker
            await page.click("#artPickerBtn")
            await page.wait_for_timeout(120)
            frame = page.frame_locator("#artFrame")
            await frame.locator("#buyBtn").hover()
            await frame.locator("#buyBtn").click()
            await page.wait_for_timeout(150)

            picked = await page.evaluate("""() => ({
              sel: document.getElementById('pickedElemSel').textContent,
              barHidden: document.getElementById('pickedElemBar').classList.contains('hidden'),
              iterateChecked: document.getElementById('iterateArtifactChk').checked,
              promptVal: document.getElementById('promptInput').value,
            })""")

            # Resource Meter
            await page.evaluate("""() => {
              window.__apexUI.applyTelemetrySnapshot({
                ok: true, backend_engine: 'splash',
                unified: { status: 'Motor listo', live_tps: 84.5, prefix_hit_ratio: 0.94, last_wall_sec: 3.2, context_window: 65536, active_memory_gb: 24.5, total_memory_gb: 128, active_lanes: 2, max_lanes: 8 },
                memory: { peak_gb: 26.0, weights_gb: 20.0, pool_kv_gb: 4.5 },
                detail: { recent_runs: [], lanes: [] }
              });
            }""")
            meter = await page.evaluate("""() => ({
              tps: document.getElementById('rmTpsVal').textContent,
              cache: document.getElementById('rmCacheVal').textContent,
              wall: document.getElementById('rmWallVal').textContent,
            })""")

            # localStorage Quota Guard
            quota = await page.evaluate("""() => {
              const orig = Storage.prototype.setItem;
              Storage.prototype.setItem = function() { throw new DOMException('Quota exceeded', 'QuotaExceededError'); };
              let r = null;
              try { r = window.__apexUI.safeStorageSet('apexswarm_sessions_v2', [{ id: 's1', messages: [], artifacts: [] }]); }
              finally { Storage.prototype.setItem = orig; }
              return { result: r, visible: !document.getElementById('storageQuotaBanner').classList.contains('hidden') };
            }""")

            # Mic transcription client
            mic = await page.evaluate("""async () => {
              const b = new Blob([new Uint8Array([1,2,3,4])], { type: 'audio/webm' });
              const r = await window.__apexUI.transcribeAudioBlob(b);
              return { r, promptVal: document.getElementById('promptInput').value };
            }""")

            await browser.close()
        return console_errors, page_errors, smells, vps, picked, meter, quota, mic

    console_errors, page_errors, smells, vps, picked, meter, quota, mic = asyncio.run(_run())
    assert console_errors == []
    assert page_errors == []
    assert smells["smell_count"] == 0
    assert vps == {"tablet": "768px", "mobile": "390px", "desktop": "100%"}
    assert picked["sel"] == "button#buyBtn"
    assert picked["barHidden"] is False
    assert picked["iterateChecked"] is True
    assert 'style="padding:10px 20px' in picked["promptVal"]
    assert meter == {"tps": "84.5 tok/s", "cache": "94%", "wall": "3.2s"}
    assert quota["result"]["quotaExceeded"] is True
    assert quota["visible"] is True
    assert mic["r"]["ok"] is True
    assert "corrige el timeout SSE" in mic["promptVal"]


# --- A4(b): Three.js r187 parallel offline ESM/WebGPU bundle ---


def test_a4b_three_r187_parallel_offline_assets_and_r160_preserved():
    r160 = get_local_three_js_bytes()
    assert r160 is not None and len(r160) > 400_000
    assert get_local_three_r187_asset("https://cdn.jsdelivr.net/npm/three@0.187.0/build/three.module.min.js") is not None
    assert get_local_three_r187_asset("https://cdn.jsdelivr.net/npm/three@0.187.0/build/three.webgpu.min.js") is not None
    assert get_local_three_r187_asset("https://cdn.jsdelivr.net/npm/three@0.187.0/build/three.core.js") is not None
    assert get_local_three_r187_asset("https://cdn.jsdelivr.net/npm/three@0.187.0/build/three.tsl.js") is not None
    assert get_local_three_r187_asset("https://cdn.jsdelivr.net/npm/three@0.187.0/examples/jsm/controls/OrbitControls.js") is not None
    # Classic non-module r160 UMD & legacy /examples/js/ URLs are NOT hijacked by r187 ESM resolver
    assert get_local_three_r187_asset("https://cdn.jsdelivr.net/npm/three@0.160.0/build/three.min.js") is None
    assert get_local_three_r187_asset("https://cdn.jsdelivr.net/npm/three@0.160.0/examples/js/controls/OrbitControls.js") is None
