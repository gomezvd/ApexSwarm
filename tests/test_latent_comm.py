"""Isolated Phase 2 unit & causal-audit tests for `inkling_lab.latent_comm` (zero GPU / production impact)."""

from __future__ import annotations

from itertools import permutations
from pathlib import Path
import subprocess
import sys

import mlx.core as mx
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from bench_latent_comm_audit import SyntheticHybridInklingModel
from inkling_lab.latent_comm import (
    AuditTask,
    LatentProjector,
    canonical_merge_states,
    filter_latent_state,
    latent_handoff,
    run_causal_audit,
    run_latent_steps,
    zero_latent_delta,
)


def test_hylamas_snapshot_hmac_integrity_detects_tampering():
    model = SyntheticHybridInklingModel(vocab_size=64, hidden_size=128)
    secret = b"integrity-test-secret"
    st = run_latent_steps(
        model,
        [10, 11, 12, 25],
        n_latent_steps=5,
        mode="soft_embed",
        source_id="agent_a",
        secret_key=secret,
    )
    assert st.prompt_len == 4
    assert st.total_len == 9
    assert st.delta_len == 5
    assert st.verify(secret) is True
    assert st.verify(b"wrong-key") is False

    # Silently tamper 1 quantized KV entry -> HMAC manifest must reject handoff!
    tampered = st.clone()
    g0 = tampered.global_visit_ids[0]
    kv = tampered.global_kvs[g0]
    kv.k_data = kv.k_data + mx.array(1, dtype=kv.k_data.dtype)
    assert tampered.verify(secret) is False
    with pytest.raises(ValueError, match="HMAC-SHA256"):
        latent_handoff(model, tampered, [5], max_tokens=2, secret_key=secret)


@pytest.mark.parametrize("mode", ("soft_embed", "latentmas_ridge", "norm_match"))
def test_latent_projector_all_modes_in_distribution_and_handoff(mode: str):
    model = SyntheticHybridInklingModel(vocab_size=64, hidden_size=128)
    proj = LatentProjector(model, mode=mode, top_k=8)
    st = run_latent_steps(
        model,
        [10, 11, 12, 22, 22, 22],
        n_latent_steps=6,
        mode=mode,
        projector=proj,
        source_id=f"sender_{mode}",
    )
    assert st.total_len == 12
    assert st.nbytes > 0
    res = latent_handoff(model, st, [5], max_tokens=3, temperature=0.0)
    assert res.latent_steps_received == 6
    assert res.receiver_suffix_tokens == 1
    assert len(res.output_ids) >= 1


def test_kite_key_layer_and_selectkv_boundary_pruning():
    model = SyntheticHybridInklingModel(vocab_size=64, hidden_size=128)
    st = run_latent_steps(model, [10, 11, 12, 24], n_latent_steps=10, mode="soft_embed")
    assert st.delta_len == 10
    g_ids = st.global_visit_ids
    assert len(g_ids) == 2

    # KITE: only keep latent delta on the second global visit; first global visit keeps prefix only!
    kite_only = filter_latent_state(st, kite_visits=[g_ids[1]], select_keep_ratio=1.0)
    assert kite_only.global_kvs[g_ids[0]].offset == st.prompt_len
    assert kite_only.global_kvs[g_ids[1]].offset == st.total_len

    # SelectKV: keep 50% of delta tokens (always preserving boundaries)
    pruned = filter_latent_state(st, select_keep_ratio=0.5)
    assert pruned.delta_len == 5
    for v_idx in g_ids:
        assert pruned.global_kvs[v_idx].offset == st.prompt_len + 5

    # Zeroed null control strips entire delta
    zeroed = zero_latent_delta(st)
    assert zeroed.delta_len == 0
    assert zeroed.total_len == st.prompt_len
    for v_idx in g_ids:
        assert zeroed.global_kvs[v_idx].offset == st.prompt_len


def test_canonical_merge_bit_identical_across_all_permutations():
    model = SyntheticHybridInklingModel(vocab_size=64, hidden_size=128)
    secret = b"canonical-merge-cvrdt"
    shared = [10, 11, 12, 13]
    branches = []
    for i, clue in enumerate((21, 27, 35)):
        st = run_latent_steps(
            model,
            shared + [clue, clue],
            n_latent_steps=4,
            mode="soft_embed",
            source_id=f"lane_{i}",
        )
        st.prompt_len = len(shared)
        branches.append(st)

    digests = set()
    total_lens = set()
    for perm in permutations(branches):
        merged = canonical_merge_states(list(perm), secret_key=secret)
        assert merged.verify(secret) is True
        digests.add(merged.manifest_hmac)
        total_lens.add(merged.total_len)

    # All 6 permutations of [b0, b1, b2] must yield the EXACT same bit-identical KV + Sliding + ShortConv digest!
    assert len(digests) == 1
    assert total_lens == {len(shared) + 3 * (2 + 4)}


def test_causal_audit_4_arms_real_beats_deranged_and_zeroed():
    model = SyntheticHybridInklingModel(vocab_size=64, hidden_size=128)
    tasks = [
        AuditTask(
            task_id=f"t{i}",
            sender_prompt_ids=[10, 11, 12, 20 + i, 20 + i, 20 + i],
            receiver_suffix_ids=[5],
            expected_answer=str(20 + i),
        )
        for i in range(4)
    ]

    report = run_causal_audit(
        model,
        tasks,
        decode_fn=lambda ids: " ".join(str(x) for x in ids),
        encode_fn=lambda s: [int(x) for x in s.split() if x.isdigit() and int(x) < 64] or [1],
        grade_fn=lambda ans, exp: exp in ans.split()[:2],
        n_latent_steps=6,
        latent_mode="soft_embed",
        text_plan_tokens=4,
        receiver_max_tokens=2,
    )
    assert report.n_tasks == 4
    assert report.acc_latent_real == 1.0
    assert report.acc_latent_deranged == 0.0
    assert report.causal_lift == 1.0
    assert report.passes_causal_gate(min_causal_lift=0.5) is True


def test_bench_cli_dry_run_exits_cleanly():
    proc = subprocess.run(
        [
            sys.executable,
            str(_REPO_ROOT / "scripts" / "bench_latent_comm_audit.py"),
            "--mode",
            "dry-run",
            "--latent-steps",
            "6",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 0, proc.stderr
    assert "passes_causal_gate=True" in proc.stdout
    assert "CanonicalMerge CvRDT bit-identical=True" in proc.stdout
