from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab import mcp_server  # noqa: E402


@pytest.fixture
def workspace_dir():
    ws = REPO_ROOT / ".tmp" / "pytest_mcp_workspace"
    shutil.rmtree(ws, ignore_errors=True)
    ws.mkdir(parents=True, exist_ok=True)
    old_ws = os.environ.get("APEX_WORKSPACE_DIR")
    os.environ["APEX_WORKSPACE_DIR"] = str(ws)
    try:
        yield ws
    finally:
        if old_ws is None:
            os.environ.pop("APEX_WORKSPACE_DIR", None)
        else:
            os.environ["APEX_WORKSPACE_DIR"] = old_ws
        shutil.rmtree(ws, ignore_errors=True)


def test_mcp_initialize_and_tools_list():
    init_resp = mcp_server.handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {"protocolVersion": "2024-11-05"},
        }
    )
    assert init_resp is not None
    assert init_resp["result"]["serverInfo"]["name"] == "apexswarm-mcp"
    assert init_resp["result"]["protocolVersion"] == "2024-11-05"

    # Notification returns None
    assert mcp_server.handle_rpc_message({"jsonrpc": "2.0", "method": "notifications/initialized"}) is None

    tools_resp = mcp_server.handle_rpc_message({"jsonrpc": "2.0", "id": 2, "method": "tools/list"})
    assert tools_resp is not None
    names = {t["name"] for t in tools_resp["result"]["tools"]}
    assert names == {
        "apex_synthesize_artifact",
        "apex_visual_audit",
        "apex_verify_code",
        "apex_generate_image",
    }


def test_transient_path_rejected(workspace_dir: Path):
    resp = mcp_server.handle_rpc_message(
        {
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "apex_synthesize_artifact",
                "arguments": {"prompt": "test", "output_path": "/tmp/forbidden.html"},
            },
        }
    )
    assert resp is not None
    assert resp["result"]["isError"] is True
    payload = json.loads(resp["result"]["content"][0]["text"])
    assert payload["ok"] is False
    assert "transient" in payload["error"].lower()


def test_extract_artifact_code():
    md = "Here is the app:\n```html\n<!DOCTYPE html><html><body><h1>Hi</h1></body></html>\n```\nDone."
    kind, code = mcp_server.extract_artifact_code(md)
    assert kind == "html"
    assert code.startswith("<!DOCTYPE html>")


def test_stdio_subprocess_roundtrip(workspace_dir: Path):
    proc = subprocess.Popen(
        [sys.executable, "-m", "inkling_lab.mcp_server"],
        cwd=str(REPO_ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT), "APEX_WORKSPACE_DIR": str(workspace_dir)},
    )
    assert proc.stdin and proc.stdout
    try:
        proc.stdin.write(json.dumps({"jsonrpc": "2.0", "id": 10, "method": "tools/list"}) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        data = json.loads(line)
        assert data["id"] == 10
        assert len(data["result"]["tools"]) == 4

        # Syntax error check works offline without needing backend
        bad_py = workspace_dir / "broken.py"
        bad_py.write_text("def oops(:\n    pass\n", encoding="utf-8")
        proc.stdin.write(
            json.dumps(
                {
                    "jsonrpc": "2.0",
                    "id": 11,
                    "method": "tools/call",
                    "params": {"name": "apex_verify_code", "arguments": {"file_path": "broken.py"}},
                }
            )
            + "\n"
        )
        proc.stdin.flush()
        res_line = json.loads(proc.stdout.readline())
        assert res_line["result"]["isError"] is True
        body = json.loads(res_line["result"]["content"][0]["text"])
        assert "SyntaxError" in body["stderr"]

        # If live ApexSwarm server is up on 18940, verify live sandbox execution too!
        try:
            urllib.request.urlopen("http://127.0.0.1:18940/health", timeout=1.5).read()
            live_up = True
        except Exception:
            live_up = False

        if live_up:
            good_py = workspace_dir / "ok_calc.py"
            good_py.write_text("print(6 * 7)\n", encoding="utf-8")
            proc.stdin.write(
                json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 12,
                        "method": "tools/call",
                        "params": {"name": "apex_verify_code", "arguments": {"file_path": "ok_calc.py"}},
                    }
                )
                + "\n"
            )
            proc.stdin.flush()
            ok_line = json.loads(proc.stdout.readline())
            assert ok_line["result"]["isError"] is False
            ok_body = json.loads(ok_line["result"]["content"][0]["text"])
            assert ok_body["ok"] is True
            assert ok_body["stdout"].strip() == "42"
    finally:
        proc.terminate()
        proc.wait(timeout=5)


def test_3d_scene_spanish_routes_to_web_app_not_image_gen():
    from inkling_lab import routing

    for prompt in (
        "Genera una escena 3d de un puente colgante en un acantilado en la selva",
        "Generate a 3D render scene of a suspension bridge over a jungle canyon",
        "Crea un diorama en 3D interactivo de un faro en tormenta",
    ):
        dec = routing.classify_turn({"model": "apex-swarm-auto", "messages": [{"role": "user", "content": prompt}]})
        assert dec.problem_kind == "web_app", f"{prompt!r} misrouted to {dec.problem_kind}"


def test_extract_artifact_code_rejects_image_markdown_when_html_expected(workspace_dir: Path, monkeypatch):
    fake_flux_md = "Imagen generada con `flux2-klein` (1024x1024, 27.75 s):\n\n![Imagen generada](data:image/png;base64,iVBORw0KGgo=)"
    kind, _ = mcp_server.extract_artifact_code(fake_flux_md, preferred_kind="html")
    assert kind == "text"

    def fake_post(_url, _payload, timeout=300.0):
        return {"choices": [{"message": {"content": fake_flux_md}}]}

    monkeypatch.setattr(mcp_server, "_http_post_json", fake_post)
    out_file = workspace_dir / "index.html"
    res = mcp_server.tool_synthesize_artifact(
        {"prompt": "Genera una escena 3d de un puente colgante", "output_path": str(out_file), "kind": "html"}
    )
    assert res["ok"] is False
    assert not out_file.exists()


def test_synthesize_artifact_reads_live_workspace_compute_tier(monkeypatch):
    import shutil
    from inkling_lab import mcp_server

    ws = Path(__file__).resolve().parents[1] / "output" / "_pytest_mcp_tier_ws"
    ws.mkdir(parents=True, exist_ok=True)
    monkeypatch.setenv("APEX_WORKSPACE_DIR", str(ws))
    monkeypatch.delenv("APEX_COMPUTE_TIER", raising=False)
    captured = []

    def fake_post(url, payload, timeout=600.0):
        captured.append(dict(payload))
        return {
            "choices": [{"message": {"content": "```html\n<!DOCTYPE html><html><body>ok</body></html>\n```"}}],
            "x_apex": {"playtest_verified": True},
        }

    monkeypatch.setattr(mcp_server, "_http_post_json", fake_post)
    try:
        for tier, exp_model, exp_eff in (
            ("balanced", "apex-swarm-auto", "medium"),
            ("deep", "apex-swarm-max", "high"),
            ("ultra", "apex-swarm-max", "xhigh"),
        ):
            (ws / ".apex_compute_tier").write_text(tier, encoding="utf-8")
            res = mcp_server.tool_synthesize_artifact({"prompt": "Build dashboard", "output_path": "index.html"})
            assert res["ok"] is True
            assert res["verified"] is True
            pl = captured[-1]
            assert pl["apex_compute"] == tier
            assert pl["model"] == exp_model
            assert pl["reasoning_effort"] == exp_eff
    finally:
        shutil.rmtree(ws, ignore_errors=True)
