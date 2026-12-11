"""Unit tests for ApexSwarm Windows/portable port (sandbox, strata/llamacpp drivers, Web UI)."""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import apex_sandbox
from inkling_lab.apex_server import ApexSwarmProxy, create_app


def test_portable_sandbox_executes_and_blocks_network():
    ok_res = apex_sandbox._run_portable(
        [sys.executable, "-"],
        binary=Path(sys.executable).resolve(),
        source=_write_temp_py("print(sum(range(1, 11)))"),
        python=Path(sys.executable).resolve(),
        is_python=True,
        timeout=4,
    )
    assert ok_res.returncode == 0
    assert ok_res.stdout.strip() == "55"

    blocked_src = _write_temp_py("import socket\nprint('escape')")
    try:
        bad_res = apex_sandbox._run_portable(
            [sys.executable, str(blocked_src)],
            binary=Path(sys.executable).resolve(),
            source=blocked_src,
            python=Path(sys.executable).resolve(),
            is_python=True,
            timeout=4,
        )
        assert bad_res.returncode != 0
        assert "Sandbox blocked module: socket" in bad_res.stderr
    finally:
        blocked_src.unlink(missing_ok=True)


def _write_temp_py(code: str) -> Path:
    import tempfile

    fd, name = tempfile.mkstemp(suffix=".py", prefix="apex_win_test_")
    p = Path(name)
    p.write_text(code, encoding="utf-8")
    import os

    os.close(fd)
    return p


def test_strata_and_llamacpp_drivers_and_web_ui():
    for eng in ("strata", "llamacpp", "hybrid"):
        proxy = ApexSwarmProxy(
            "http://127.0.0.1:18888",
            "inkling-2-mini",
            backend_engine=eng,
            fast_backend_url="http://127.0.0.1:18938" if eng == "hybrid" else None,
            fast_backend_model="clover-35b-a3b" if eng == "hybrid" else None,
        )
        assert proxy.resolved_engine == eng
        app = create_app(proxy)
        client = TestClient(app)

        r_ui = client.get("/")
        assert r_ui.status_code == 200
        assert "ApexSwarm Control" in r_ui.text
        assert "/v1/apex/telemetry/stream" in r_ui.text

        r_sys = client.get("/v1/apex/system")
        assert r_sys.status_code == 200
        sys_data = r_sys.json()
        assert sys_data["backend_engine"] == eng
        assert "apex-swarm-auto" in sys_data["models"]

        r_models = client.get("/v1/models")
        assert r_models.status_code == 200
        ids = [m["id"] for m in r_models.json()["data"]]
        assert ids == ["apex-swarm-auto", "apex-swarm-max", "apex-swarm-fast"]

    # Verify /v1/apex/sandbox/run endpoint works end-to-end
    proxy = ApexSwarmProxy("http://127.0.0.1:18888", "inkling-2-mini", backend_engine="strata")
    client = TestClient(create_app(proxy))
    r_sbx = client.post("/v1/apex/sandbox/run", json={"code": "print(6 * 7)", "language": "python", "timeout": 5})
    assert r_sbx.status_code == 200
    d = r_sbx.json()
    assert d["ok"] is True
    assert d["stdout"].strip() == "42"


def test_windows_scripts_vram_tiers_and_pr1_startup_fixes():
    """Verify PR #1 Windows startup fixes (--vision, no strata-vision config block, HasExited fail-fast)
    and automatic VRAM-tier GGUF/context/parallel adaptation for low-VRAM Windows GPUs."""
    start_ps = (ROOT / "windows/start_apexswarm_windows.ps1").read_text(encoding="utf-8")
    install_ps = (ROOT / "windows/install_apexswarm_windows.ps1").read_text(encoding="utf-8")

    # PR #1 fixes
    assert '"--vision", $mmprojPath' in start_ps
    assert '"--mmproj"' not in start_ps
    assert '"--dflash2"' not in start_ps
    assert "$cfgObj.vision" not in start_ps
    assert "$Process.HasExited" in start_ps

    # VRAM-tier auto-selection for Windows (matching macOS GSQ-RCO tiers)
    assert "strata-inkling-0.1.71" in install_ps
    assert "Inkling-2-Mini-SQv2-20.strata" in install_ps
    assert "Inkling-2-Mini-SQ-10.strata" in install_ps
    assert "dflash2.safetensors" in install_ps
    assert "Inkling-2-Mini-GSQ-RCO-Q2_K_XL.gguf" in install_ps
    assert "Resolve-InklingGguf" in start_ps
    assert "--kv-offload" in start_ps
    assert 'if ($Engine -in @("strata", "qwen4_xswap")) { 16 } else { 8 }' in start_ps
    assert 'APEX_ECO48_CASCADE = "1"' in start_ps
    assert '"qwen4_xswap"' in start_ps
    assert 'strata-q4-lite.exe' in start_ps
    assert '--lazy' in start_ps
    assert '$vramGB -ge 15.5 -and $ramGB -ge 48' in start_ps


def test_windows_ps1_scripts_are_powershell51_safe():
    """Windows PowerShell 5.1 reads UTF-8 without BOM as Windows-1252, where byte 0x94
    in em-dash (U+2014 = E2 80 94) becomes right-double-quote and causes syntax errors."""
    ps1_files = sorted((ROOT / "windows").glob("*.ps1"))
    assert ps1_files, "Expected PowerShell scripts in windows/"
    for ps1 in ps1_files:
        raw = ps1.read_bytes()
        assert raw.startswith(b"\xef\xbb\xbf"), f"{ps1.name} must include UTF-8 BOM for PowerShell 5.1"
        assert b"\xe2\x80\x94" not in raw, f"{ps1.name} must not contain UTF-8 em-dash (breaks PS 5.1 without BOM)"
        assert b"\xe2\x80\x93" not in raw, f"{ps1.name} must not contain UTF-8 en-dash"
