"""CI tests for Byte-Engram swarm board compaction, ConvexKV model wiring, and ParityGate CI runner."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mlx.core as mx
import pytest

from inkling_lab.convex_kv import ConvexHierarchicalKVCache, promote_convex_blocks_for_query
from inkling_lab.swarm_board import SwarmManager


def test_swarm_board_compacted_context_with_byte_engram_query(tmp_path):
    mgr = SwarmManager(store_dir=tmp_path)
    s = mgr.create_swarm(
        title="Engram Board Test",
        goal="Track vault secrets and parity thresholds across workers",
    )
    sid = s["id"]
    for i in range(18):
        txt = f"Worker progress update #{i}: compiled module_{i} cleanly with 0 errors."
        if i == 3:
            txt += "\nFound critical constant: HELIOS_PARITY_LIMIT = 0.05 in inkling_lab/parity_gate.py."
        mgr.add_post(sid, author=f"worker-{i % 3}", content=txt)

    ctx = mgr.get_compacted_board_context(
        sid,
        max_local_posts=4,
        meta_chunk_size=4,
        query="What is HELIOS_PARITY_LIMIT in parity_gate.py?",
        query_evidence_chars=1600,
    )
    assert ctx["ok"] is True
    assert ctx["compacted"] is True
    assert "HELIOS_PARITY_LIMIT" in ctx["engram_evidence_text"]
    assert "query_retrieval" in ctx["stats"]

    # Explicit query="" disables engram retrieval block cleanly
    ctx_off = mgr.get_compacted_board_context(sid, max_local_posts=4, meta_chunk_size=4, query="")
    assert ctx_off["engram_evidence_text"] == ""


def test_convex_slot_positions_and_query_block_promotion():
    class _ToyTok:
        def decode(self, ids):
            return " ".join(f"tok_{i}" if i != 999 else "def get_phoenix_secret(): return PHX_8842" for i in ids)

    cc = ConvexHierarchicalKVCache(
        sink_tokens=16,
        recent_window=32,
        block_size=16,
        parent_group_size=4,
        rope_mode="nope",
        backing_store="k8v4",
    )
    B, H, T, D = 1, 2, 160, 32
    k = mx.random.normal((B, H, T, D), dtype=mx.float32)
    v = mx.random.normal((B, H, T, D), dtype=mx.float32)
    cc.update(k, v)
    k_a, v_a, lm_a = cc.fetch_with_log_mass()
    pos_a = cc.slot_positions()
    assert int(pos_a.shape[0]) == int(k_a.shape[2]) == int(lm_a.shape[2])

    prompt_ids = list(range(T))
    prompt_ids[16 + 2 * 16 + 5] = 999  # Put needle inside cold block #2!
    promoted = promote_convex_blocks_for_query(
        [cc], prompt_ids, _ToyTok(), "What does get_phoenix_secret return?", top_k=1, halo_blocks=0
    )
    assert promoted == [2]
    assert 2 in cc.promoted_blocks
    k_a2, _, lm_a2 = cc.fetch_with_log_mass()
    pos_a2 = cc.slot_positions()
    assert int(pos_a2.shape[0]) == int(k_a2.shape[2]) == int(lm_a2.shape[2])


def test_server_cli_exposes_convex_kv_modes():
    repo_root = Path(__file__).resolve().parent.parent
    out = subprocess.check_output(
        [sys.executable, "-m", "inkling_lab.server", "--help"],
        text=True,
        cwd=str(repo_root),
    )
    assert "convex" in out
    assert "tiered_convex" in out


def test_parity_gate_ci_script_runs_and_passes():
    repo_root = Path(__file__).resolve().parent.parent
    proc = subprocess.run(
        [sys.executable, str(repo_root / "scripts/run_parity_gate_ci.py")],
        cwd=str(repo_root),
        capture_output=True,
        text=True,
        timeout=90,
    )
    assert proc.returncode == 0, f"ParityGate CI failed:\nSTDOUT:{proc.stdout}\nSTDERR:{proc.stderr}"
    assert "\"passed\": true" in proc.stdout
