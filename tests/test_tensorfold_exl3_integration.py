"""Integration and contract tests for TensorFold PR5610 EXL3 2.50bpw support in ApexSwarm."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inkling_lab import apex_server  # noqa: E402


def test_apex_proxy_accepts_tensorfold_engine():
    proxy = apex_server.ApexSwarmProxy(
        "http://127.0.0.1:18960",
        "inkling-2-mini-exl3",
        backend_engine="tensorfold",
    )
    assert proxy.backend_engine == "tensorfold"
    assert proxy.resolved_engine == "tensorfold"
    assert not proxy.is_hybrid


def test_apex_proxy_translates_thinking_budget_for_tensorfold():
    proxy = apex_server.ApexSwarmProxy(
        "http://127.0.0.1:18960",
        "inkling-2-mini-exl3",
        backend_engine="tensorfold",
    )
    payload = {
        "model": "apex-swarm-auto",
        "messages": [{"role": "user", "content": "Hello"}],
        "max_tokens": 2048,
        "reasoning_effort": "low",
        "thinking_token_budget": 1024,
        "k_schedule": (8, 8, 8, 8, 8),
    }
    prepared = proxy._prepare_backend_payload(payload, use_fast=False)
    assert prepared["model"] == "inkling-2-mini-exl3"
    assert "thinking_token_budget" not in prepared
    assert prepared["thinking_budget"] == 1024
    assert "k_schedule" not in prepared


def test_bootstrap_script_syntax_and_exl3_check():
    bootstrap = ROOT / "scripts" / "bootstrap_apexswarm.sh"
    stack = ROOT / "scripts" / "start_apexswarm_stack.sh"
    for script in (bootstrap, stack):
        res = subprocess.run(["zsh", "-n", str(script)], capture_output=True, text=True)
        assert res.returncode == 0, f"zsh syntax error in {script}: {res.stderr}"

    chk = subprocess.run(
        [str(bootstrap), "--profile", "exl3", "--check"],
        capture_output=True,
        text=True,
        check=True,
    )
    data = json.loads(chk.stdout.strip())
    assert data["engine_profile"] == "tensorfold"
    assert data["model_profile"] == "exl3"
    assert "grant-ai/Inkling-2-Mini-EXL3" in data["model_source"]
    assert data["required_disk_gb"] == 12
    assert isinstance(data["tensorfold_ok"], bool)
    assert isinstance(data["exl3_model_ok"], bool)


def test_start_stack_declares_tensorfold_engine_and_8_lane_cap():
    src = (ROOT / "scripts" / "start_apexswarm_stack.sh").read_text(encoding="utf-8")
    assert 'if [[ "$ENGINE" == "tensorfold" ]]; then' in src
    assert 'BACKEND_PORT="${APEX_BACKEND_PORT:-18960}"' in src
    assert "(( TF_PARALLEL > 8 ))" in src
