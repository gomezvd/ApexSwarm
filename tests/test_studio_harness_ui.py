"""Regression & contract tests for Layer 4 Studio Harness UI (Web/Windows + macOS SwiftUI)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
WEB_UI_HTML = REPO_ROOT / "inkling_lab" / "web_ui.html"
SWIFT_DIR = REPO_ROOT / "macos" / "ApexSwarmControlApp" / "Sources" / "ApexSwarmControlApp"
MODELS_SWIFT = SWIFT_DIR / "Models.swift"
LIVE_PANE_SWIFT = SWIFT_DIR / "LiveArtifactPane.swift"
CHAT_STUDIO_SWIFT = SWIFT_DIR / "ChatStudioView.swift"
BUILT_MACOS_BINARY = REPO_ROOT / "macos" / "ApexSwarmControlApp" / ".build" / "release" / "ApexSwarmControlApp"


def _find_node_binary() -> str:
    """Locate node executable across standard PATH, Homebrew, and nvm installations."""
    direct = shutil.which("node")
    if direct:
        return direct
    candidates: list[Path] = [
        Path("/opt/homebrew/bin/node"),
        Path("/usr/local/bin/node"),
    ]
    nvm_dir = Path.home() / ".nvm" / "versions" / "node"
    if nvm_dir.is_dir():
        candidates.extend(sorted(nvm_dir.glob("*/bin/node"), reverse=True))
    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    raise AssertionError("node binary not found on system for syntax validation")


def _extract_web_ui_script(html: str) -> str:
    scripts = re.findall(r"<script[^>]*>([\s\S]*?)</script>", html, flags=re.IGNORECASE)
    assert len(scripts) == 1, f"Expected exactly 1 inline <script> block in web_ui.html, found {len(scripts)}"
    return scripts[0]


def test_web_ui_js_syntax_passes_node_check() -> None:
    html = WEB_UI_HTML.read_text(encoding="utf-8")
    js_source = _extract_web_ui_script(html)
    node_bin = _find_node_binary()

    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
        tf.write(js_source)
        js_path = tf.name
    try:
        proc = subprocess.run([node_bin, "--check", js_path], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"node --check failed on web_ui.html:\n{proc.stderr}"
    finally:
        if os.path.exists(js_path):
            os.unlink(js_path)


def test_web_ui_iframe_error_bridge_and_injected_script_syntax() -> None:
    html = WEB_UI_HTML.read_text(encoding="utf-8")
    assert "apex_iframe_error" in html
    assert "unhandledrejection" in html
    assert "console.error" in html
    assert "window.parent.postMessage" in html
    assert "✓ Runtime OK" in html
    assert "artRuntimeBadge" in html
    assert "iframeErrors" in html

    js_source = _extract_web_ui_script(html)
    fn_match = re.search(
        r"(function buildIframeTelemetryScript\([\s\S]*?function stripDataUrlPrefix\([\s\S]*?\n\})",
        js_source,
    )
    assert fn_match is not None, "Could not locate buildIframeTelemetryScript / injectIframeTelemetry helpers"
    helper_js = fn_match.group(1)
    node_bin = _find_node_binary()

    probe = (
        helper_js
        + r"""
const out = injectIframeTelemetry('<!doctype html><html><head><title>T</title></head><body></body></html>', 'run_test_1');
const m = out.match(/<script>([\s\S]*?)<\/script>/);
if (!m) process.exit(2);
console.log(JSON.stringify({ injected: out, innerScript: m[1], stripped: stripDataUrlPrefix('data:image/jpeg;base64,QUJD') }));
"""
    )
    proc = subprocess.run([node_bin, "-e", probe], capture_output=True, text=True, check=True)
    data = json.loads(proc.stdout.strip())
    assert data["stripped"] == "QUJD"
    assert "<head><script>" in data["injected"]
    assert "apex_iframe_error" in data["innerScript"]

    with tempfile.NamedTemporaryFile("w", suffix=".js", encoding="utf-8", delete=False) as tf:
        tf.write(data["innerScript"])
        inner_path = tf.name
    try:
        chk = subprocess.run([node_bin, "--check", inner_path], capture_output=True, text=True, check=False)
        assert chk.returncode == 0, f"Injected iframe bridge JS failed node --check:\n{chk.stderr}"
    finally:
        if os.path.exists(inner_path):
            os.unlink(inner_path)


def test_web_ui_versions_harness_controls_and_reference_assets() -> None:
    html = WEB_UI_HTML.read_text(encoding="utf-8")

    # Version history pills (v1, v2, ...)
    assert 'id="artVersionPills"' in html
    assert "artifactVersions" in html
    assert "activeVersionIdx" in html
    assert "selectArtifactVersion" in html

    # Auto-Harness selector (default Auto-Fix) + Pulir / Reparar button + /v1/apex/harness_step contract
    assert 'id="autoHarnessSel"' in html
    assert '<option value="auto_fix" selected>' in html
    assert '<option value="polish">' in html
    assert '<option value="off">' in html
    assert 'id="artHarnessBtn"' in html
    assert "⚡ Pulir / Reparar" in html
    assert "/v1/apex/harness_step" in html
    for field in ("code", "prompt", "client_errors", "snapshot_b64", "reference_b64", "mode"):
        assert field in html, f"Missing harness_step field {field!r} in web_ui.html"
    assert "1200" in html and "scheduleAutoHarnessIfNeeded" in html

    # FLUX Reference Assets strip
    assert "reference_assets" in html
    assert "Referencias Visuales" in html
    assert 'id="refAssetsWrap"' in html
    assert 'id="refAssetsList"' in html


def test_macos_swift_sources_include_error_bridge_and_harness_step() -> None:
    models_src = MODELS_SWIFT.read_text(encoding="utf-8")
    pane_src = LIVE_PANE_SWIFT.read_text(encoding="utf-8")
    chat_src = CHAT_STUDIO_SWIFT.read_text(encoding="utf-8")

    # Models.swift contract structs (9-tool Review Session or legacy Harness Step)
    assert ("StudioReviewSessionRequest" in models_src or "StudioHarnessStepRequest" in models_src)
    assert ("StudioReviewSessionResponse" in models_src or "StudioHarnessStepResponse" in models_src)
    assert ("StudioReviewStepEvent" in models_src or "StudioHarnessPlaytest" in models_src)
    assert "harnessSummary" in models_src

    # LiveArtifactPane.swift WKUserScript + WKScriptMessageHandler (apexErrorBridge)
    assert '"apexErrorBridge"' in pane_src
    assert ".atDocumentStart" in pane_src
    assert "window.onerror" in pane_src
    assert "unhandledrejection" in pane_src
    assert "console.error" in pane_src
    assert "runtimeErrors" in pane_src

    # Version pills + Runtime badge + Auto-Fix toggle + Pulir / Reparar + harness_step POST
    assert "versionPillSelector" in pane_src
    assert "err)" in pane_src or 'err"' in pane_src
    assert 'Toggle("Auto-Fix"' in pane_src
    assert "⚡ Pulir / Reparar" in pane_src
    assert "/v1/apex/review_session" in pane_src or "/v1/apex/harness_step" in pane_src
    assert "takeSnapshot" in pane_src
    assert "encodeImageToPNGBase64" in pane_src
    assert ("1_200_000_000" in pane_src or "1_500_000_000" in pane_src)
    assert "scheduleAutoFixCheckIfInitialV1" in pane_src

    # ChatStudioView.swift surfaces version history & harness status
    assert "relatedVersions" in chat_src
    assert "harnessAction" in chat_src

    # Verify compiled binary exists when built on macOS
    if os.uname().sysname == "Darwin":
        assert BUILT_MACOS_BINARY.is_file(), f"Expected compiled binary at {BUILT_MACOS_BINARY}"


def test_apex_harness_step_fastapi_endpoint(monkeypatch):
    from fastapi.testclient import TestClient
    from inkling_lab import apex_server, web_playtester

    async def _fake_harness_step(backend_chat, backend_model, **kwargs):
        return {
            "ok": True,
            "changed": True,
            "action": "visual_polish",
            "code": kwargs["code"] + "<!-- polished -->",
            "summary": "Added warm lantern glow",
            "playtest": {"ok": True, "frame_delta": 12.4},
            "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
        }

    monkeypatch.setattr(web_playtester, "run_harness_step", _fake_harness_step)
    proxy = apex_server.ApexSwarmProxy(backend_url="http://127.0.0.1:18888", backend_model="test-model")
    app = apex_server.create_app(proxy)
    client = TestClient(app)
    resp = client.post(
        "/v1/apex/harness_step",
        json={"code": "<!DOCTYPE html><html><body>ok</body></html>", "mode": "polish", "prompt": "Add glow"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert data["changed"] is True
    assert "<!-- polished -->" in data["code"]
