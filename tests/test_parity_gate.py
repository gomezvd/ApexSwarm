"""Unit and real-MLX integration tests for inkling_lab.parity_gate."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import Any

import numpy as np
import pytest

import mlx.core as mx

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from inkling_lab.parity_gate import (  # noqa: E402
    ParityGateReport,
    ParityGateThresholds,
    build_boundary_needle_cases,
    compute_corpus_ngram_repetition,
    compute_ngram_repetition,
    evaluate_kv_cache_parity,
    evaluate_logit_parity,
    make_kv_cache_factory,
    make_mlx_generate_fn,
    measure_kv_cache_bytes,
    resolve_cached_model_path,
    run_boundary_needle_suite,
)


# ---------------------------------------------------------------------------
# 1. Dataclasses & JSON serialization
# ---------------------------------------------------------------------------


def test_thresholds_defaults_and_validation() -> None:
    cfg = ParityGateThresholds()
    assert cfg.kl_max == pytest.approx(0.05)
    assert cfg.top1_min == pytest.approx(0.90)
    assert cfg.conf_top1_min == pytest.approx(0.95)
    assert cfg.conf_threshold == pytest.approx(0.50)
    assert cfg.max_repeat_4gram == pytest.approx(0.10)
    d = cfg.to_dict()
    assert json.loads(json.dumps(d)) == d

    with pytest.raises(ValueError):
        ParityGateThresholds(kl_max=-0.01)
    with pytest.raises(ValueError):
        ParityGateThresholds(top1_min=1.2)
    with pytest.raises(ValueError):
        ParityGateThresholds(conf_top1_min=-0.1)
    with pytest.raises(ValueError):
        ParityGateThresholds(conf_threshold=1.5)
    with pytest.raises(ValueError):
        ParityGateThresholds(max_repeat_4gram=-0.5)


def test_report_to_dict_is_json_serializable() -> None:
    ref = np.array([[4.0, 1.0, 0.0], [0.5, 3.0, 0.2]], dtype=np.float32)
    cand = np.array([[3.9, 1.0, 0.1], [0.5, 2.9, 0.2]], dtype=np.float32)
    report = evaluate_logit_parity(
        ref,
        cand,
        generated_ids=[10, 20, 30, 40, 50, 60],
        metadata={"tag": "unit", "val": np.float32(1.25)},
    )
    assert isinstance(report, ParityGateReport)
    payload = report.to_dict()
    expected_keys = {
        "passed",
        "mean_kl_nats",
        "max_kl_nats",
        "p95_kl_nats",
        "top1_agreement",
        "confident_top1_agreement",
        "confident_count",
        "total_positions",
        "repeat_4gram_ratio",
        "failed_checks",
        "metadata",
    }
    assert expected_keys.issubset(payload.keys())
    roundtrip = json.loads(json.dumps(payload))
    assert roundtrip["passed"] is True
    assert roundtrip["total_positions"] == 2
    assert roundtrip["metadata"]["tag"] == "unit"


# ---------------------------------------------------------------------------
# 2. N-gram repetition exactness
# ---------------------------------------------------------------------------


def test_compute_ngram_repetition_exact_cases() -> None:
    # Shorter than n -> 0.0
    assert compute_ngram_repetition([], n=4) == 0.0
    assert compute_ngram_repetition([1, 2, 3], n=4) == 0.0

    # Zero repetition
    assert compute_ngram_repetition([1, 2, 3, 4, 5, 6, 7], n=4) == 0.0

    # Exact 1 repeat out of 5 sliding 4-gram windows
    assert compute_ngram_repetition([1, 2, 3, 4, 1, 2, 3, 4], n=4) == pytest.approx(1.0 / 5.0)

    # Constant degeneration: 10 identical tokens -> 7 windows, 6 repeat
    assert compute_ngram_repetition([7] * 10, n=4) == pytest.approx(6.0 / 7.0)

    # Works with NumPy and MLX 1D arrays
    seq_np = np.array([1, 2, 3, 4, 1, 2, 3, 4], dtype=np.int32)
    seq_mx = mx.array(seq_np)
    assert compute_ngram_repetition(seq_np, n=4) == pytest.approx(0.2)
    assert compute_ngram_repetition(seq_mx, n=4) == pytest.approx(0.2)

    with pytest.raises(ValueError):
        compute_ngram_repetition([1, 2, 3, 4], n=0)


def test_compute_corpus_ngram_repetition_respects_sequence_boundaries() -> None:
    # Two independent sequences sharing tokens do NOT create cross-boundary repeats
    seqs = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 5]]
    assert compute_corpus_ngram_repetition(seqs, n=4) == 0.0

    # Seq 1: 2 windows, 0 repeats; Seq 2: 5 windows, 1 repeat -> 1 / 7
    mixed = [[1, 2, 3, 4, 5], [1, 2, 3, 4, 1, 2, 3, 4]]
    assert compute_corpus_ngram_repetition(mixed, n=4) == pytest.approx(1.0 / 7.0)


# ---------------------------------------------------------------------------
# 3. Synthetic math exactness (KL divergence, stability, edge cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("shape", [(16,), (8, 16), (2, 4, 16)])
def test_identical_logits_zero_kl_numpy_and_mlx(shape: tuple[int, ...]) -> None:
    rng = np.random.default_rng(42)
    logits_np = rng.standard_normal(shape).astype(np.float32) * 3.0
    logits_mx = mx.array(logits_np)

    rep_np = evaluate_logit_parity(logits_np, logits_np)
    rep_mx = evaluate_logit_parity(logits_mx, logits_mx)

    expected_positions = 1 if len(shape) == 1 else int(np.prod(shape[:-1]))
    for rep in (rep_np, rep_mx):
        assert rep.passed is True
        assert rep.total_positions == expected_positions
        assert rep.mean_kl_nats == pytest.approx(0.0, abs=1e-7)
        assert rep.max_kl_nats == pytest.approx(0.0, abs=1e-7)
        assert rep.p95_kl_nats == pytest.approx(0.0, abs=1e-7)
        assert rep.top1_agreement == 1.0
        assert rep.confident_top1_agreement == 1.0
        assert rep.failed_checks == []


def test_closed_form_kl_divergence_exact_and_asymmetric() -> None:
    p = np.array([0.8, 0.2], dtype=np.float64)
    q = np.array([0.5, 0.5], dtype=np.float64)
    expected_pq = float(np.sum(p * np.log(p / q)))
    expected_qp = float(np.sum(q * np.log(q / p)))
    assert expected_pq != pytest.approx(expected_qp)

    ref_logits = np.log(p)
    cand_logits = np.log(q)

    rep_np = evaluate_logit_parity(ref_logits, cand_logits)
    rep_mx = evaluate_logit_parity(
        mx.array(ref_logits.astype(np.float32)),
        mx.array(cand_logits.astype(np.float32)),
    )
    assert rep_np.mean_kl_nats == pytest.approx(expected_pq, abs=1e-12)
    assert rep_mx.mean_kl_nats == pytest.approx(expected_pq, abs=1e-6)
    assert rep_np.max_kl_nats == pytest.approx(expected_pq, abs=1e-12)
    assert rep_np.p95_kl_nats == pytest.approx(expected_pq, abs=1e-12)

    # Reversed direction KL(Q || P)
    rep_rev = evaluate_logit_parity(cand_logits, ref_logits)
    assert rep_rev.mean_kl_nats == pytest.approx(expected_qp, abs=1e-12)


def test_kl_percentiles_and_shift_invariance_extreme_magnitudes() -> None:
    # Build 20 positions with exact known KLs using Bernoulli distributions
    p_vals = np.linspace(0.5, 0.95, 20)
    ref_list = []
    cand_list = []
    expected_kls = []
    for p1 in p_vals:
        p = np.array([p1, 1.0 - p1], dtype=np.float64)
        q = np.array([0.5, 0.5], dtype=np.float64)
        expected_kls.append(float(np.sum(p * np.log(p / q))))
        # Add huge constant shifts (+10000 and -10000) to verify logsumexp numerical stability
        ref_list.append(np.log(p) + 10000.0)
        cand_list.append(np.log(q) - 10000.0)

    ref_np = np.stack(ref_list, axis=0)
    cand_np = np.stack(cand_list, axis=0)
    rep_np = evaluate_logit_parity(ref_np, cand_np)
    rep_mx = evaluate_logit_parity(
        mx.array(ref_np.astype(np.float32)),
        mx.array(cand_np.astype(np.float32)),
    )

    exp_arr = np.array(expected_kls)
    assert rep_np.mean_kl_nats == pytest.approx(float(np.mean(exp_arr)), abs=1e-9)
    assert rep_np.max_kl_nats == pytest.approx(float(np.max(exp_arr)), abs=1e-9)
    assert rep_np.p95_kl_nats == pytest.approx(float(np.percentile(exp_arr, 95)), abs=1e-9)

    # Note: float32 quantization of (log(p) + 10000.0) loses ~1e-3 precision in input itself;
    # confirm no overflow/NaN and accurate matching to float32-cast inputs
    rep_np_f32 = evaluate_logit_parity(ref_np.astype(np.float32), cand_np.astype(np.float32))
    assert abs(rep_mx.mean_kl_nats - rep_np_f32.mean_kl_nats) <= 1e-5
    assert abs(rep_mx.max_kl_nats - rep_np_f32.max_kl_nats) <= 1e-5
    assert abs(rep_mx.p95_kl_nats - rep_np_f32.p95_kl_nats) <= 1e-5


def test_masked_neg_inf_and_nan_guards() -> None:
    # Shared -inf masked entries should yield exact finite KL (0 * -inf = 0)
    ref = np.array([[2.0, 1.0, -np.inf]], dtype=np.float32)
    cand = np.array([[2.0, 1.0, -np.inf]], dtype=np.float32)
    rep_np = evaluate_logit_parity(ref, cand)
    rep_mx = evaluate_logit_parity(mx.array(ref), mx.array(cand))
    assert rep_np.passed is True and rep_np.mean_kl_nats == pytest.approx(0.0, abs=1e-7)
    assert rep_mx.passed is True and rep_mx.mean_kl_nats == pytest.approx(0.0, abs=1e-7)

    # Support mismatch (p > 0, q == 0) -> KL = +inf -> FAIL
    cand_zero_supp = np.array([[2.0, -np.inf, -np.inf]], dtype=np.float32)
    rep_inf_np = evaluate_logit_parity(ref, cand_zero_supp)
    rep_inf_mx = evaluate_logit_parity(mx.array(ref), mx.array(cand_zero_supp))
    assert rep_inf_np.passed is False and "kl_non_finite" in rep_inf_np.failed_checks
    assert rep_inf_mx.passed is False and "kl_non_finite" in rep_inf_mx.failed_checks

    # NaN logits -> FAIL
    cand_nan = np.array([[2.0, np.nan, 0.0]], dtype=np.float32)
    rep_nan_np = evaluate_logit_parity(ref, cand_nan)
    rep_nan_mx = evaluate_logit_parity(mx.array(ref), mx.array(cand_nan))
    assert rep_nan_np.passed is False and "kl_non_finite" in rep_nan_np.failed_checks
    assert rep_nan_mx.passed is False and "kl_non_finite" in rep_nan_mx.failed_checks


def test_shape_validation_errors() -> None:
    with pytest.raises(ValueError):
        evaluate_logit_parity(np.zeros((2, 4)), np.zeros((2, 5)))
    with pytest.raises(ValueError):
        evaluate_logit_parity(np.zeros((1, 2, 3, 4)), np.zeros((1, 2, 3, 4)))
    with pytest.raises(ValueError):
        evaluate_logit_parity(np.zeros((0, 4)), np.zeros((0, 4)))


# ---------------------------------------------------------------------------
# 4. Individual Gate Pass & Fail Verification (KL, top1, conf_top1, 4-gram)
# ---------------------------------------------------------------------------


def test_gate_passes_clean_perturbation() -> None:
    rng = np.random.default_rng(7)
    ref = rng.standard_normal((32, 128)).astype(np.float32) * 3.0
    cand = ref + rng.standard_normal((32, 128)).astype(np.float32) * 0.02
    gen_ids = list(range(100, 132))
    rep = evaluate_logit_parity(mx.array(ref), mx.array(cand), generated_ids=gen_ids)
    assert rep.passed is True
    assert rep.mean_kl_nats < 0.05
    assert rep.top1_agreement >= 0.90
    assert rep.confident_top1_agreement >= 0.95
    assert rep.repeat_4gram_ratio == 0.0
    assert rep.failed_checks == []


def test_gate_fails_kl_threshold_only() -> None:
    # Same argmax (token 0) at every position, but sharpened distribution -> KL > 0.05
    ref = np.tile(np.array([[1.2, 0.0, 0.0, 0.0]], dtype=np.float32), (10, 1))
    cand = np.tile(np.array([[3.5, 0.0, 0.0, 0.0]], dtype=np.float32), (10, 1))
    rep = evaluate_logit_parity(ref, cand, generated_ids=list(range(10)))
    assert rep.passed is False
    assert rep.top1_agreement == 1.0
    assert rep.confident_top1_agreement == 1.0
    assert rep.mean_kl_nats > 0.05
    assert any("mean_kl_nats" in c for c in rep.failed_checks)
    assert not any("top1_agreement" in c for c in rep.failed_checks)


def test_gate_fails_top1_only_on_non_confident_positions() -> None:
    # 10 low-confidence positions (max_p ~ 0.35 < 0.50): tiny logit swap flips top-1 with tiny KL
    ref = np.tile(np.array([[0.05, 0.0, -0.05]], dtype=np.float32), (10, 1))
    cand = ref.copy()
    cand[:2, 0] = -0.01  # flip 2/10 -> top1_agreement = 0.80 < 0.90
    rep = evaluate_logit_parity(ref, cand)
    assert rep.passed is False
    assert rep.confident_count == 0
    assert rep.confident_top1_agreement == 1.0
    assert rep.mean_kl_nats < 0.05
    assert rep.top1_agreement == pytest.approx(0.80)
    assert any("top1_agreement" in c for c in rep.failed_checks)
    assert not any("confident_top1_agreement" in c for c in rep.failed_checks)


def test_gate_fails_confident_top1_only() -> None:
    # 10 positions: 9 non-confident agreeing + 1 confident disagreeing
    # top1_agreement = 0.90 (passes >= 0.90), confident_top1_agreement = 0.0 (< 0.95) -> FAIL
    ref = np.tile(np.array([[0.1, 0.0, 0.0, 0.0]], dtype=np.float32), (10, 1))
    cand = ref.copy()
    # Make position 0 confident for token 0 (p ~ 0.71), while cand picks token 1
    ref[0] = np.array([2.0, 0.0, 0.0, 0.0], dtype=np.float32)
    cand[0] = np.array([0.8, 0.9, 0.0, 0.0], dtype=np.float32)
    # Relax kl_max so ONLY conf_top1 triggers
    thresholds = ParityGateThresholds(kl_max=10.0)
    rep = evaluate_logit_parity(ref, cand, thresholds=thresholds)
    assert rep.passed is False
    assert rep.confident_count == 1
    assert rep.top1_agreement == pytest.approx(0.90)
    assert rep.confident_top1_agreement == pytest.approx(0.0)
    assert len(rep.failed_checks) == 1
    assert "confident_top1_agreement" in rep.failed_checks[0]


def test_gate_fails_repeat_4gram_only() -> None:
    ref = np.array([[5.0, 0.0, 0.0, 0.0]] * 8, dtype=np.float32)
    degen_ids = [10, 11, 12, 13] * 4  # strong 4-gram repetition loop
    rep = evaluate_logit_parity(ref, ref, generated_ids=degen_ids)
    assert rep.passed is False
    assert rep.mean_kl_nats == pytest.approx(0.0, abs=1e-7)
    assert rep.top1_agreement == 1.0
    assert rep.repeat_4gram_ratio is not None and rep.repeat_4gram_ratio > 0.10
    assert len(rep.failed_checks) == 1
    assert "repeat_4gram_ratio" in rep.failed_checks[0]


# ---------------------------------------------------------------------------
# 5. MLX vs NumPy Agreement <= 1e-5
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "shape,dtype",
    [
        ((256,), np.float32),
        ((32, 4096), np.float32),
        ((2, 16, 1024), np.float32),
        ((16, 32000), np.float16),
    ],
)
def test_mlx_vs_numpy_agreement_within_1e5(shape: tuple[int, ...], dtype: Any) -> None:
    rng = np.random.default_rng(123)
    ref_np = (rng.standard_normal(shape) * 2.5).astype(dtype)
    cand_np = (
        ref_np.astype(np.float32) + rng.standard_normal(shape).astype(np.float32) * 0.15
    ).astype(dtype)

    rep_np = evaluate_logit_parity(ref_np, cand_np)
    rep_mx = evaluate_logit_parity(mx.array(ref_np), mx.array(cand_np))
    rep_mixed = evaluate_logit_parity(mx.array(ref_np), cand_np)

    assert rep_np.metadata["backend"] == "numpy"
    assert rep_mx.metadata["backend"] == "mlx"
    assert rep_mixed.metadata["backend"] == "mlx"

    for other in (rep_mx, rep_mixed):
        assert abs(other.mean_kl_nats - rep_np.mean_kl_nats) <= 1e-5
        assert abs(other.max_kl_nats - rep_np.max_kl_nats) <= 1e-5
        assert abs(other.p95_kl_nats - rep_np.p95_kl_nats) <= 1e-5
        assert abs(other.top1_agreement - rep_np.top1_agreement) <= 1e-5
        assert abs(other.confident_top1_agreement - rep_np.confident_top1_agreement) <= 1e-5
        assert other.confident_count == rep_np.confident_count
        assert other.total_positions == rep_np.total_positions


# ---------------------------------------------------------------------------
# 6. Chunk-Boundary Needle Suite (mock tokenizer + fault injection)
# ---------------------------------------------------------------------------


class _WhitespaceTokenizer:
    """Minimal deterministic whitespace tokenizer for unit testing boundary math."""

    def encode(self, text: str) -> list[int]:
        tokens = text.split()
        return [abs(hash(tok)) % 50000 for tok in tokens]

    def decode(self, ids: list[int]) -> str:
        return " ".join(str(i) for i in ids)


def test_build_boundary_needle_cases_exact_lengths_and_positions() -> None:
    tok = _WhitespaceTokenizer()
    cases = build_boundary_needle_cases(
        tok,
        chunk_size=64,
        boundary_lengths=(55, 63, 64, 65),
        record_counts=(0, 4, 32),
    )
    # 4 boundary lengths + 1 (rc=0) + 3 (rc=4) + 3 (rc=32) = 11 cases
    assert len(cases) == 11

    boundary_cases = [c for c in cases if c["category"] == "boundary_length"]
    assert [c["target_length"] for c in boundary_cases] == [55, 63, 64, 65]
    for case in boundary_cases:
        reencoded = tok.encode(case["prompt"])
        assert len(reencoded) == case["target_length"]
        assert case["token_length"] == case["target_length"]
        assert case["chunk_remainder"] == case["target_length"] % 64

    # Verify relative start < middle < end placement for record_count=32
    rc32 = {c["needle_position"]: c for c in cases if c["record_count"] == 32}
    assert set(rc32.keys()) == {"start", "middle", "end"}
    idx_start = rc32["start"]["prompt"].index(rc32["start"]["expected_needle"])
    idx_mid = rc32["middle"]["prompt"].index(rc32["middle"]["expected_needle"])
    idx_end = rc32["end"]["prompt"].index(rc32["end"]["expected_needle"])
    assert idx_start < idx_mid < idx_end


def test_run_boundary_needle_suite_passes_oracle_and_catches_boundary_bug() -> None:
    tok = _WhitespaceTokenizer()
    cases = build_boundary_needle_cases(
        tok,
        chunk_size=64,
        boundary_lengths=(55, 63, 64, 65),
        record_counts=(0, 4, 32),
    )

    def oracle_gen(prompt: str) -> str:
        m = re.search(r"verification code is ([A-Z]+-\d+)", prompt)
        return m.group(1) if m else ""

    res_ok = run_boundary_needle_suite(oracle_gen, tok, cases=cases)
    assert res_ok["passed"] is True
    assert res_ok["accuracy"] == pytest.approx(1.0)
    assert res_ok["boundary_accuracy"] == pytest.approx(1.0)
    assert res_ok["positional_accuracy"] == pytest.approx(1.0)
    assert res_ok["early_terminations"] == 0
    assert res_ok["failed_case_ids"] == []

    # Fault injection: simulate an exact chunk-boundary early-termination bug at len >= 64
    def buggy_boundary_gen(prompt: str, max_new_tokens: int = 24) -> str:
        _ = max_new_tokens
        if len(tok.encode(prompt)) >= 64:
            return ""
        return oracle_gen(prompt)

    res_bug = run_boundary_needle_suite(buggy_boundary_gen, tok, cases=cases)
    assert res_bug["passed"] is False
    assert res_bug["early_terminations"] >= 2
    assert res_bug["by_boundary_length"]["55"]["passed"] is True
    assert res_bug["by_boundary_length"]["63"]["passed"] is True
    assert res_bug["by_boundary_length"]["64"]["passed"] is False
    assert res_bug["by_boundary_length"]["64"]["empty_output"] is True
    assert res_bug["by_boundary_length"]["65"]["passed"] is False


# ---------------------------------------------------------------------------
# 7. CLI --help check
# ---------------------------------------------------------------------------


def test_cli_help_exits_zero() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "inkling_lab.parity_gate", "--help"],
        cwd=str(_REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0
    for flag in ("--model", "--kv-modes", "--max-new-tokens", "--out"):
        assert flag in proc.stdout


# ---------------------------------------------------------------------------
# 8. Real MLX cached model end-to-end smoke test
# ---------------------------------------------------------------------------


def _find_small_cached_model() -> str | None:
    for candidate in (
        "mlx-community/Qwen2.5-Coder-0.5B-Instruct-4bit",
        "mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit",
    ):
        resolved = resolve_cached_model_path(candidate)
        if os.path.isdir(resolved):
            return resolved
    return None


def test_real_mlx_kv_cache_parity_and_boundary_needle_smoke() -> None:
    model_path = _find_small_cached_model()
    if model_path is None:
        pytest.skip("No small cached Qwen2.5-Coder MLX model found in ~/.cache/huggingface/hub")

    import mlx_lm

    model, tokenizer = mlx_lm.load(model_path)
    fp16_factory = make_kv_cache_factory(model, "fp16")
    q8_factory = make_kv_cache_factory(model, "q8")

    prompts = ["def add(a: int, b: int) -> int:\n    return "]

    # 1. Self-parity (FP16 vs FP16) must be exact zero KL and 100% agreement
    self_res = evaluate_kv_cache_parity(
        model,
        tokenizer,
        prompts,
        ref_cache_factory=fp16_factory,
        cand_cache_factory=fp16_factory,
        max_new_tokens=16,
        decode_mode="teacher_forced",
    )
    assert self_res["passed"] is True
    assert self_res["report"]["mean_kl_nats"] <= 1e-5
    assert self_res["report"]["top1_agreement"] == pytest.approx(1.0)
    assert self_res["kv_memory"]["ref_active_bytes_mean"] > 0
    assert self_res["kv_memory"]["compression_ratio"] == pytest.approx(1.0)
    assert self_res["throughput"]["ref_decode_tok_s"] > 0

    # 2. QuantizedKVCache(bits=8) vs FP16 KVCache must compress KV memory and pass parity gate
    q8_res = evaluate_kv_cache_parity(
        model,
        tokenizer,
        prompts,
        ref_cache_factory=fp16_factory,
        cand_cache_factory=q8_factory,
        max_new_tokens=16,
        decode_mode="both",
    )
    assert q8_res["passed"] is True
    assert q8_res["kv_memory"]["compression_ratio"] > 1.5
    assert q8_res["report"]["mean_kl_nats"] < 0.05
    assert q8_res["throughput"]["cand_decode_tok_s"] > 0
    # Ensure entire verdict serializes cleanly to JSON
    json.dumps(q8_res)

    # 3. Exact BPE token-length verification on 55/63/64/65 + real chunked-prefill needle run
    cases = build_boundary_needle_cases(
        tokenizer,
        chunk_size=64,
        boundary_lengths=(55, 63, 64, 65),
        record_counts=(0, 4),
    )
    boundary_only = [c for c in cases if c["category"] == "boundary_length"]
    assert [len(tokenizer.encode(c["prompt"])) for c in boundary_only] == [55, 63, 64, 65]

    gen_fn = make_mlx_generate_fn(model, tokenizer, fp16_factory, prefill_chunk_size=64)
    needle_res = run_boundary_needle_suite(
        gen_fn,
        tokenizer,
        cases=boundary_only,
        chunk_size=64,
        max_new_tokens=16,
    )
    assert needle_res["early_terminations"] == 0
    assert needle_res["total_cases"] == 4
    assert needle_res["accuracy"] >= 0.75

    # Also verify measure_kv_cache_bytes on empty vs populated caches
    empty_cache = fp16_factory()
    assert measure_kv_cache_bytes(empty_cache) == (0, 0)
