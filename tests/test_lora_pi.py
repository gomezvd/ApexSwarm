"""Tests for optional LoRA support (pi / effort=none), concise pi launcher, and SSOT drift verifier."""

from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIN_START = ROOT / "windows" / "start_apexswarm_windows.ps1"
STACK_SH = ROOT / "scripts" / "start_apexswarm_stack.sh"
PI_SH = ROOT / "scripts" / "launch_pi_apexswarm.sh"
SYNC_PY = ROOT / "scripts" / "sync_and_verify.py"


def test_windows_start_script_lora_support() -> None:
    text = WIN_START.read_text(encoding="utf-8-sig")
    assert "[string]$LoraPath" in text
    assert "APEX_LLAMA_LORA" in text
    assert "\"--lora\", $LoraPath" in text
    assert "reasoning_effort=none" in text
    assert "strata-inkling 0.1.71" in text
    assert "-Engine llamacpp -LoraPath" in text
    assert "-ForegroundColor Yellow" in text


def test_stack_and_pi_shell_syntax() -> None:
    res_stack_zsh = subprocess.run(
        ["zsh", "-n", str(STACK_SH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_stack_zsh.returncode == 0, res_stack_zsh.stderr

    res_pi_zsh = subprocess.run(
        ["zsh", "-n", str(PI_SH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_pi_zsh.returncode == 0, res_pi_zsh.stderr

    res_pi_bash = subprocess.run(
        ["bash", "-n", str(PI_SH)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_pi_bash.returncode == 0, res_pi_bash.stderr


def test_stack_script_lora_handling() -> None:
    text = STACK_SH.read_text(encoding="utf-8")
    assert "APEX_LLAMA_LORA" in text
    assert "--lora \"$APEX_LLAMA_LORA\"" in text
    assert "llama-server" in text
    assert "serve-native" in text
    assert "Inkling-2-Mini-pi-lora-F16.gguf" in text


def test_launch_pi_concise_and_lora_docs(tmp_path: Path) -> None:
    text = PI_SH.read_text(encoding="utf-8")
    assert "--concise" in text
    assert "APEX_PI_CONCISE" in text
    assert "APEX_CONCISE_TOOL_EFFORT=none" in text
    assert "harness-hub/Inkling-2-Mini-pi-adapted-preview-GGUF" in text
    assert "Inkling-2-Mini-pi-lora-F16.gguf" in text
    assert "-37%" in text and "-47%" in text

    # Smoke-test backward-compatible --version passthrough using a stub binary
    fake_pi = tmp_path / "fake_pi"
    fake_pi.write_text("#!/bin/sh\necho \"fake-pi $*\"\n", encoding="utf-8")
    fake_pi.chmod(fake_pi.stat().st_mode | stat.S_IXUSR)

    env = os.environ.copy()
    env["NEXTLM_PI_BIN"] = str(fake_pi)
    res = subprocess.run(
        ["zsh", str(PI_SH), "--version"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert res.returncode == 0, res.stderr
    assert "fake-pi --version" in res.stdout


def _write_file(path: Path, content: str, executable: bool = False) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    if executable:
        path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)


def test_sync_and_verify_drift_dry_run_and_sync(tmp_path: Path) -> None:
    ssot = tmp_path / "ApexSwarm"
    root = tmp_path / "workspace_root"

    tracked_files: dict[str, tuple[str, bool]] = {
        "inkling_lab/apex_server.py": ("print(\"server v2\")\n", False),
        "inkling_lab/web_ui.html": ("<html>v2</html>\n", False),
        "scripts/apex_swarm.py": ("print(\"swarm v2\")\n", False),
        "scripts/start_apexswarm_stack.sh": ("#!/usr/bin/env zsh\necho v2\n", True),
        "scripts/bootstrap_apexswarm.sh": ("#!/usr/bin/env zsh\necho boot\n", True),
        "scripts/launch_pi_apexswarm.sh": ("#!/usr/bin/env zsh\necho pi\n", True),
        "windows/start_apexswarm_windows.ps1": ("Write-Host v2\n", False),
        "windows/Abrir-ApexSwarm.bat": ("@echo off\n", False),
        "windows/ApexSwarm.iss": ("[Setup]\n", False),
    }

    for rel, (content, is_exec) in tracked_files.items():
        _write_file(ssot / rel, content, executable=is_exec)
        if rel == "inkling_lab/apex_server.py":
            # Drift: stale copy in root
            _write_file(root / rel, "print(\"server v1\")\n", executable=False)
        elif rel == "windows/start_apexswarm_windows.ps1":
            # Missing in root
            continue
        else:
            _write_file(root / rel, content, executable=is_exec)

    # 1. --check must detect drift + missing and exit 1
    chk_fail = subprocess.run(
        [sys.executable, str(SYNC_PY), "--ssot", str(ssot), "--root", str(root), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_fail.returncode == 1, chk_fail.stdout + chk_fail.stderr
    assert "DRIFT" in chk_fail.stdout
    assert "MISSING" in chk_fail.stdout

    # 2. --check --json must emit structured drift summary
    chk_json = subprocess.run(
        [sys.executable, str(SYNC_PY), "--ssot", str(ssot), "--root", str(root), "--check", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_json.returncode == 1
    data = json.loads(chk_json.stdout)
    assert data["has_drift"] is True
    assert data["root_drift_count"] == 1
    assert data["root_missing_count"] == 1
    assert data["total_files"] == len(tracked_files)

    # 3. --sync-to-root --dry-run must report planned changes without modifying root
    dry = subprocess.run(
        [sys.executable, str(SYNC_PY), "--ssot", str(ssot), "--sync-to-root", str(root), "--dry-run", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert dry.returncode == 0, dry.stderr
    dry_data = json.loads(dry.stdout)
    assert dry_data["dry_run"] is True
    assert dry_data["updated"] == ["inkling_lab/apex_server.py"]
    assert dry_data["created"] == ["windows/start_apexswarm_windows.ps1"]
    assert not (root / "windows/start_apexswarm_windows.ps1").exists()
    assert (root / "inkling_lab/apex_server.py").read_text(encoding="utf-8") == "print(\"server v1\")\n"

    # 4. --sync-to-root copies changed & missing files
    synced = subprocess.run(
        [sys.executable, str(SYNC_PY), "--ssot", str(ssot), "--sync-to-root", str(root)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert synced.returncode == 0, synced.stderr
    assert (root / "windows/start_apexswarm_windows.ps1").read_text(encoding="utf-8") == "Write-Host v2\n"
    assert (root / "inkling_lab/apex_server.py").read_text(encoding="utf-8") == "print(\"server v2\")\n"
    assert os.access(root / "scripts/start_apexswarm_stack.sh", os.X_OK)

    # 5. --check after sync must exit 0
    chk_ok = subprocess.run(
        [sys.executable, str(SYNC_PY), "--ssot", str(ssot), "--root", str(root), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert chk_ok.returncode == 0, chk_ok.stdout + chk_ok.stderr
    assert "ALL IN SYNC" in chk_ok.stdout


def test_sync_and_verify_detects_app_runtime_drift(tmp_path: Path) -> None:
    ssot = tmp_path / "ApexSwarm"
    root = tmp_path / "workspace_root"
    app_rt = tmp_path / "ApexSwarm Control.app" / "Contents" / "Resources" / "ApexRuntime"

    _write_file(ssot / "inkling_lab/apex_server.py", "print(\"v2\")\n")
    _write_file(ssot / "windows/start_apexswarm_windows.ps1", "Write-Host ok\n")
    _write_file(root / "inkling_lab/apex_server.py", "print(\"v2\")\n")
    _write_file(root / "windows/start_apexswarm_windows.ps1", "Write-Host ok\n")
    # App runtime bundles apex_server.py (stale) and does not bundle windows/*.ps1
    _write_file(app_rt / "inkling_lab/apex_server.py", "print(\"v1\")\n")

    res_drift = subprocess.run(
        [
            sys.executable,
            str(SYNC_PY),
            "--ssot",
            str(ssot),
            "--root",
            str(root),
            "--app-runtime",
            str(app_rt),
            "--check",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_drift.returncode == 1
    payload = json.loads(res_drift.stdout)
    assert payload["app_runtime_present"] is True
    assert payload["root_drift_count"] == 0
    assert payload["app_drift_count"] == 1

    # Sync app_rt file and re-check -> exit 0
    _write_file(app_rt / "inkling_lab/apex_server.py", "print(\"v2\")\n")
    res_ok = subprocess.run(
        [
            sys.executable,
            str(SYNC_PY),
            "--ssot",
            str(ssot),
            "--root",
            str(root),
            "--app-runtime",
            str(app_rt),
            "--check",
            "--json",
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res_ok.returncode == 0
    assert json.loads(res_ok.stdout)["has_drift"] is False
