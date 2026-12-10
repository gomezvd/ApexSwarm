"""CPU-only MLX unit, convergence, ParityGate integration, and roofline tests for Track V3."""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mlx.core as mx

# CRITICAL GPU ISOLATION: Force all MLX arrays & kernels strictly onto CPU before any allocation.

from mlx import nn, optimizers as optim
import pytest

from inkling_lab.moespec import MoESpecConfig
from inkling_lab.parity_gate import ParityGateThresholds
from inkling_lab.tsd_drafter import (
    HARDWARE_PROFILES,
    ShallowTSDBlockDrafter,
    SyntheticMoEVerifier,
    TSDDrafterConfig,
    build_on_policy_commit_block,
    build_tsd_block_attention_mask,
    build_v3_local_speed_blueprint,
    compute_tsd_loss,
    entropy_gated_block_draft,
    estimate_single_stream_visible_tps,
    safe_kl_divergence,
    safe_log_softmax_and_probs,
    safe_token_entropy,
    verify_tsd_block_with_moespec,
)


@pytest.fixture(autouse=True)
def _enforce_mlx_cpu_device():
    """Guarantee every test executes strictly on mlx.core.cpu (zero GPU usage)."""
    prev_dev = mx.default_device()
    mx.set_default_device(mx.cpu)
    assert mx.default_device() == mx.cpu
    try:
        yield
        assert mx.default_device() == mx.cpu
    finally:
        mx.set_default_device(prev_dev)


def _tiny_cfg(
    *,
    num_layers: int = 4,
    attention_mode: str = "block_bidirectional",
    tie_target_lm_head: bool = False,
    vocab_size: int = 64,
    hidden_size: int = 32,
) -> TSDDrafterConfig:
    return TSDDrafterConfig(
        target_hidden_size=hidden_size,
        draft_hidden_size=hidden_size,
        intermediate_size=hidden_size * 2,
        vocab_size=vocab_size,
        num_layers=num_layers,
        num_heads=4,
        num_kv_heads=2,
        head_dim=hidden_size // 4,
        num_taps=2,
        supported_block_sizes=(16, 24, 32),
        max_block_size=32,
        default_block_size=24,
        mask_token_id=0,
        attention_mode=attention_mode,
        tie_target_lm_head=tie_target_lm_head,
        dtype="float32",
    )


def test_config_enforces_shallow_non_looped_layers():
    """ShallowTSDBlockDrafter enforces 3..5 non-looped layers and validates production presets."""
    for nl in (3, 4, 5):
        cfg = _tiny_cfg(num_layers=nl)
        drafter = ShallowTSDBlockDrafter(cfg)
        assert len(drafter.layers) == nl

    with pytest.raises(ValueError, match="non-looped layers"):
        _tiny_cfg(num_layers=2)
    with pytest.raises(ValueError, match="non-looped layers"):
        _tiny_cfg(num_layers=6)

    qwen_cfg = TSDDrafterConfig.for_qwen4_35b_a3b()
    ink_cfg = TSDDrafterConfig.for_inkling_2_mini()
    assert qwen_cfg.num_layers == 4
    assert ink_cfg.num_layers == 4
    assert qwen_cfg.dtype == "bfloat16"
    assert 150.0 < qwen_cfg.estimated_active_weight_mb < 500.0
    assert 200.0 < ink_cfg.estimated_active_weight_mb < 650.0


@pytest.mark.parametrize("block_size", [16, 24, 32])
@pytest.mark.parametrize("attention_mode", ["block_bidirectional", "causal"])
def test_forward_shapes_L16_24_32_cpu(block_size: int, attention_mode: str):
    """Verify exact forward pass shapes for L=16, 24, 32 on mlx.core.cpu."""
    mx.random.seed(123)
    cfg = _tiny_cfg(num_layers=4, attention_mode=attention_mode, vocab_size=64, hidden_size=32)
    drafter = ShallowTSDBlockDrafter(cfg)

    B, T_ctx = 2, 6
    anchors = mx.array([5, 11], dtype=mx.int32)
    block_tokens = drafter.build_masked_block(anchors, block_size)
    assert block_tokens.shape == (B, block_size)

    # Test 4D multi-tap [B, T, num_taps, D], 3D concat [B, T, num_taps*D], and 3D single [B, T, D]
    taps_4d = mx.random.normal((B, T_ctx, cfg.num_taps, cfg.target_hidden_size))
    logits_4d, hidden_4d = drafter.forward_block(block_tokens, taps_4d)
    mx.eval(logits_4d, hidden_4d)

    assert logits_4d.shape == (B, block_size, cfg.vocab_size)
    assert hidden_4d.shape == (B, block_size, cfg.draft_hidden_size)
    assert bool(mx.all(mx.isfinite(logits_4d)).item())
    assert bool(mx.all(mx.isfinite(hidden_4d)).item())

    taps_concat = taps_4d.reshape(B, T_ctx, cfg.num_taps * cfg.target_hidden_size)
    logits_cat, _ = drafter.forward_block(block_tokens, taps_concat)
    mx.eval(logits_cat)
    assert float(mx.max(mx.abs(logits_4d - logits_cat)).item()) < 1e-5

    taps_single = mx.random.normal((B, T_ctx, cfg.target_hidden_size))
    logits_single, _ = drafter.forward_block(block_tokens, taps_single)
    mx.eval(logits_single)
    assert logits_single.shape == (B, block_size, cfg.vocab_size)


def test_causal_vs_block_bidirectional_mask_semantics():
    """Causal mode blocks future token leakage; block_bidirectional permits full block denoising."""
    mx.random.seed(7)
    cfg_causal = _tiny_cfg(num_layers=3, attention_mode="causal")
    drafter_causal = ShallowTSDBlockDrafter(cfg_causal)

    taps = mx.random.normal((1, 4, cfg_causal.num_taps, cfg_causal.target_hidden_size))
    blk_a = mx.array([[3] + [0] * 14 + [10]], dtype=mx.int32)
    blk_b = mx.array([[3] + [0] * 14 + [42]], dtype=mx.int32)

    lg_a, _ = drafter_causal.forward_block(blk_a, taps, attention_mode="causal")
    lg_b, _ = drafter_causal.forward_block(blk_b, taps, attention_mode="causal")
    mx.eval(lg_a, lg_b)
    # Earlier positions (0..14) must be completely invariant to changing position 15 in causal mode.
    max_diff_causal = float(mx.max(mx.abs(lg_a[:, :-1, :] - lg_b[:, :-1, :])).item())
    assert max_diff_causal < 1e-5

    # In block_bidirectional mode, position 15 communicates back to earlier masked slots.
    lg_bi_a, _ = drafter_causal.forward_block(blk_a, taps, attention_mode="block_bidirectional")
    lg_bi_b, _ = drafter_causal.forward_block(blk_b, taps, attention_mode="block_bidirectional")
    mx.eval(lg_bi_a, lg_bi_b)
    max_diff_bi = float(mx.max(mx.abs(lg_bi_a[:, :-1, :] - lg_bi_b[:, :-1, :])).item())
    assert max_diff_bi > 1e-4

    mask_c = build_tsd_block_attention_mask(4, 16, attention_mode="causal")
    assert mask_c.shape == (1, 1, 16, 20)


def test_r2_zero_times_neg_inf_entropy_underflow_regression():
    """Explicit regression test for R2's PyTorch-MPS BF16 `0 * -inf` entropy underflow bug."""
    # Case 1: Exact -inf masked vocab entries (classic trigger for 0 * -inf = NaN)
    logits_masked = mx.array(
        [
            [0.0, 0.0, float("-inf"), float("-inf")],
            [1e4, -1e4, -1e9, float("-inf")],
            [50.0, -50.0, -200.0, -500.0],
            [0.0, 0.0, 0.0, 0.0],
        ],
        dtype=mx.float32,
    )
    ent = safe_token_entropy(logits_masked)
    mx.eval(ent)
    assert bool(mx.all(mx.isfinite(ent)).item()), f"Non-finite entropy detected: {ent.tolist()}"
    ent_list = ent.tolist()
    assert abs(ent_list[0] - math.log(2.0)) < 1e-5
    assert ent_list[1] == pytest.approx(0.0, abs=1e-6)
    assert ent_list[2] == pytest.approx(0.0, abs=1e-6)
    assert abs(ent_list[3] - math.log(4.0)) < 1e-5

    # Case 2: BF16 logits (R2 collapsed H0 -> 0.0 in BF16 on MPS; FP32 upcast preserves true H0!)
    mx.random.seed(99)
    bf16_logits = (mx.random.normal((2, 32, 256)) * 1.5).astype(mx.bfloat16)
    ent_bf16 = safe_token_entropy(bf16_logits)
    mx.eval(ent_bf16)
    assert bool(mx.all(mx.isfinite(ent_bf16)).item())
    # Must NOT collapse to 0.0! True entropy for N(0, 1.5^2) over V=256 is ~4.5 nats.
    assert float(mx.mean(ent_bf16).item()) > 3.0

    # Case 3: Autograd gradient through safe_kl_divergence & safe_token_entropy with -inf / huge logits
    q_masked = mx.array([[1.0, -1.0, float("-inf"), -1e6]], dtype=mx.float32)

    def _loss_fn(p_in: mx.array) -> mx.array:
        return mx.mean(safe_token_entropy(p_in)) + mx.mean(
            safe_kl_divergence(p_in, q_masked, stop_grad_q=True)
        )

    p_init = mx.array([[2.0, -2.0, -100.0, -500.0]], dtype=mx.float32)
    val, grad = mx.value_and_grad(_loss_fn)(p_init)
    mx.eval(val, grad)
    assert bool(mx.isfinite(val).item())
    assert bool(mx.all(mx.isfinite(grad)).item()), f"Non-finite grad: {grad.tolist()}"

    # Case 4: Full entropy_gated_block_draft across L=16, 24, 32 has zero NaN/Inf
    cfg = _tiny_cfg(num_layers=4, vocab_size=64, hidden_size=32)
    drafter = ShallowTSDBlockDrafter(cfg)
    taps = mx.random.normal((2, 4, cfg.num_taps, cfg.target_hidden_size))
    anchors = mx.array([7, 13], dtype=mx.int32)
    for L in (16, 24, 32):
        res = entropy_gated_block_draft(
            drafter,
            taps,
            anchors,
            block_size=L,
            entropy_threshold=0.80,
            max_refinement_steps=2,
        )
        assert res.draft_tokens.shape == (2, L)
        assert res.draft_tokens[:, 0].tolist() == [7, 13]
        assert bool(mx.all(mx.isfinite(res.step0_entropy)).item())
        assert bool(mx.all(mx.isfinite(res.commit_entropy)).item())
        assert math.isfinite(res.step0_mean_entropy) and res.step0_mean_entropy >= 0.0
        assert 0.0 <= res.step0_low_ent_015_frac <= 1.0
        assert 0.0 <= res.step0_low_ent_080_frac <= 1.0
        assert 1.0 <= res.estimated_tpf <= float(L)


def test_tsd_stop_gradient_isolation():
    """TSD loss `KL(p_early || stop_grad(p_commit))` must NOT backprop TSD gradient into commit_logits."""
    s0 = mx.array([[[0.5, -0.2, 0.1, -0.4], [0.2, 0.3, -0.5, 0.0]]], dtype=mx.float32)
    cm = mx.array([[[2.0, -1.0, -1.0, -1.0], [-1.0, 2.5, -1.0, -1.0]]], dtype=mx.float32)
    tgt = mx.array([[0, 1]], dtype=mx.int32)

    def _tsd_only_fn(s0_in: mx.array, cm_in: mx.array) -> mx.array:
        loss, _ = compute_tsd_loss(
            s0_in,
            cm_in,
            tgt,
            tsd_weight=1.0,
            target_kl_weight=0.0,
            ce_weight=0.0,
            step0_ce_weight=0.0,
            tsd_direction="reverse",
        )
        return loss

    grad_s0, grad_cm = mx.grad(_tsd_only_fn, argnums=(0, 1))(s0, cm)
    mx.eval(grad_s0, grad_cm)
    assert float(mx.max(mx.abs(grad_s0[:, 1:, :])).item()) > 1e-4
    assert float(mx.max(mx.abs(grad_cm)).item()) == 0.0


def test_10_step_cpu_tsd_training_convergence_drops_h0_and_raises_tpf():
    """10-step CPU training proves `compute_tsd_loss` drops loss & H0 and raises accepted TPF!"""
    mx.random.seed(2026)
    vocab_size = 48
    hidden_size = 48
    block_size = 24

    cfg = _tiny_cfg(num_layers=3, vocab_size=vocab_size, hidden_size=hidden_size)
    drafter = ShallowTSDBlockDrafter(cfg)

    # Synthetic MoE target verifier with realistic trained-LLM teacher confidence (H_teacher ~ 0.56 nats)
    verifier = SyntheticMoEVerifier(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_experts=24,
        top_k=4,
        expert_dim=16,
        shared_weight=0.88,
        routed_weight=0.12,
    )
    verifier.lm_head.weight = verifier.lm_head.weight * 16.0
    moespec_cfg = MoESpecConfig(budget=16, min_tokens=16, ranking="prob_sum", policy="substitution")

    # Build a deterministic batch of 2 sequences anchored by verifier's own greedy continuation
    B = 2
    anchors = mx.array([3, 17], dtype=mx.int32)
    seq_rows: list[list[int]] = []
    for b in range(B):
        cur = [int(anchors[b].item())]
        for _ in range(block_size - 1):
            lg = verifier(mx.array([cur], dtype=mx.int32), moespec_budget=0, min_tokens=100)
            nxt = int(mx.argmax(lg[0, -1, :]).item())
            cur.append(nxt)
        seq_rows.append(cur)
    target_tokens = mx.array(seq_rows, dtype=mx.int32)  # [B, L]

    # Collect target teacher logits & hidden taps aligned to predicting target_tokens[:, 1:]
    # Note: verifier logits at index i predict token i+1, so shift right by 1 for alignment with draft slots 1..L-1
    verifier_logits_raw, verifier_hidden, _ = verifier.verify_with_taps(
        target_tokens, moespec_budget=0, min_tokens=100
    )
    # Build aligned target_logits [B, L, V] where slot k (k>=1) matches verifier_logits_raw[:, k-1, :]
    aligned_target_logits = mx.concatenate(
        [verifier_logits_raw[:, :1, :], verifier_logits_raw[:, :-1, :]], axis=1
    )
    # Target prefix context features from the anchor/prefix hidden states
    target_ctx_taps = mx.stack([verifier_hidden[:, :4, :], verifier_hidden[:, :4, :]], axis=2)
    mx.eval(target_tokens, aligned_target_logits, target_ctx_taps)

    # Measure BEFORE training (step 0)
    pre_draft = entropy_gated_block_draft(
        drafter, target_ctx_taps, anchors, block_size=block_size, max_refinement_steps=2
    )
    pre_verify = verify_tsd_block_with_moespec(
        pre_draft.draft_tokens, verifier, moespec_cfg=moespec_cfg, run_parity_gate=False
    )
    h0_before = pre_draft.step0_mean_entropy
    tpf_before = pre_verify.mean_tpf

    optimizer = optim.AdamW(learning_rate=2e-3, weight_decay=0.0)

    def _train_loss_fn(model: ShallowTSDBlockDrafter) -> tuple[mx.array, dict[str, mx.array]]:
        step0_blk = model.build_masked_block(anchors, block_size)
        step0_lg, _ = model.forward_block(step0_blk, target_ctx_taps)
        commit_blk, _ = build_on_policy_commit_block(
            target_tokens,
            step0_lg,
            mask_token_id=cfg.mask_token_id,
            entropy_threshold=0.80,
            reveal_prefix_frac=0.50,
        )
        commit_lg, _ = model.forward_block(commit_blk, target_ctx_taps)
        return compute_tsd_loss(
            step0_lg,
            commit_lg,
            target_tokens,
            target_logits=aligned_target_logits,
            tsd_weight=0.5,
            target_kl_weight=1.0,
            ce_weight=1.0,
            step0_ce_weight=1.0,
            tsd_direction="reverse",
        )

    loss_and_grad = nn.value_and_grad(drafter, _train_loss_fn)

    loss_history: list[float] = []
    h0_history: list[float] = []
    for _step in range(10):
        (loss_val, metrics), grads = loss_and_grad(drafter)
        optimizer.update(drafter, grads)
        mx.eval(loss_val, metrics["step0_mean_entropy"], drafter.parameters(), optimizer.state)
        lv = float(loss_val.item())
        h0 = float(metrics["step0_mean_entropy"].item())
        assert math.isfinite(lv), f"Non-finite loss at step {_step}"
        assert math.isfinite(h0), f"Non-finite H0 at step {_step}"
        loss_history.append(lv)
        h0_history.append(h0)

    # Measure AFTER 10 steps of TSD training
    post_draft = entropy_gated_block_draft(
        drafter, target_ctx_taps, anchors, block_size=block_size, max_refinement_steps=2
    )
    post_verify = verify_tsd_block_with_moespec(
        post_draft.draft_tokens, verifier, moespec_cfg=moespec_cfg, run_parity_gate=True
    )

    # Strict monotonic loss drop across all 10 steps
    for i in range(len(loss_history) - 1):
        assert loss_history[i + 1] < loss_history[i], (
            f"Non-monotonic loss at step {i}->{i + 1}: {loss_history}"
        )
    assert loss_history[-1] < loss_history[0] * 0.25, (
        f"Expected strong 10-step loss drop, got {loss_history[0]:.3f} -> {loss_history[-1]:.3f}"
    )
    assert post_draft.step0_mean_entropy < h0_before * 0.40, (
        f"Expected step-0 entropy H0 sharpening, got {h0_before:.3f} -> {post_draft.step0_mean_entropy:.3f}"
    )
    assert post_verify.mean_tpf >= tpf_before + 10.0, (
        f"Expected strong verifier-accepted TPF rise, got {tpf_before:.2f} -> {post_verify.mean_tpf:.2f}"
    )
    assert post_draft.step0_low_ent_080_frac > pre_draft.step0_low_ent_080_frac
    assert post_verify.parity_passed is True


@pytest.mark.parametrize("block_size", [16, 24, 32])
def test_end_to_end_moespec_prob_sum_substitution_and_parity_gate(block_size: int):
    """End-to-end integration with inkling_lab.moespec (`prob_sum + substitution`) & ParityGate."""
    mx.random.seed(42)
    vocab_size = 64
    hidden_size = 32
    cfg = _tiny_cfg(num_layers=4, vocab_size=vocab_size, hidden_size=hidden_size)
    drafter = ShallowTSDBlockDrafter(cfg)

    verifier = SyntheticMoEVerifier(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_experts=32,
        top_k=4,
        expert_dim=16,
        shared_weight=0.90,
        routed_weight=0.10,
    )
    taps = mx.random.normal((1, 4, cfg.num_taps, cfg.target_hidden_size))
    anchors = mx.array([9], dtype=mx.int32)

    draft_res = entropy_gated_block_draft(
        drafter, taps, anchors, block_size=block_size, max_refinement_steps=2
    )
    moespec_cfg = MoESpecConfig(
        budget=16,
        min_tokens=16,
        ranking="prob_sum",
        policy="substitution",
    )
    thresholds = ParityGateThresholds(kl_max=0.05, top1_min=0.90, conf_top1_min=0.90)
    verify_res = verify_tsd_block_with_moespec(
        draft_res.draft_tokens,
        verifier,
        moespec_cfg=moespec_cfg,
        run_parity_gate=True,
        parity_thresholds=thresholds,
    )

    assert verify_res.block_size == block_size
    assert verify_res.moespec_active is True
    assert verify_res.ranking == "prob_sum"
    assert verify_res.policy == "substitution"
    assert verify_res.unique_experts_used is not None
    assert verify_res.unique_experts_used <= 16
    assert 1 <= verify_res.accepted_counts[0] <= block_size
    assert verify_res.parity_report is not None
    assert math.isfinite(verify_res.parity_report.mean_kl_nats)
    assert verify_res.parity_report.mean_kl_nats >= 0.0
    assert verify_res.parity_passed is True

    # Oracle draft sanity check: when draft matches verifier greedy chain, accepted_count == block_size
    cur = [9]
    for _ in range(block_size - 1):
        lg = verifier(mx.array([cur], dtype=mx.int32), moespec_budget=0, min_tokens=100)
        cur.append(int(mx.argmax(lg[0, -1, :]).item()))
    oracle_tokens = mx.array([cur], dtype=mx.int32)
    oracle_res = verify_tsd_block_with_moespec(
        oracle_tokens,
        verifier,
        moespec_cfg=MoESpecConfig(budget=0, min_tokens=16),
        run_parity_gate=False,
    )
    assert oracle_res.accepted_counts == [block_size]
    assert oracle_res.mean_tpf == float(block_size)
    assert oracle_res.acceptance_rate == 1.0


def test_roofline_math_consistency_and_blueprint_integrity():
    """Verify deterministic roofline invariants, monotonicities, and blueprint completeness."""
    assert HARDWARE_PROFILES["m5_max_128gb"].bw_sustained_gbs == 520.0
    assert HARDWARE_PROFILES["m4_pro_48gb"].bw_peak_gbs == 273.0

    # 1. Exact formula invariants & TPF monotonicity
    prev_tps = 0.0
    prev_mb = float("inf")
    for tpf in (6.0, 10.0, 14.0, 18.0):
        est = estimate_single_stream_visible_tps(
            model="qwen4_35b_a3b_4bit",
            hardware="m5_max_128gb",
            engine_regime="fused_metal",
            block_size=32,
            moespec_budget=24,
            tpf=tpf,
        )
        assert abs(est.step_ms - (est.draft_ms + est.verify_ms)) <= 0.02
        expected_tps = tpf / (est.step_ms / 1000.0)
        assert abs(est.visible_tps - expected_tps) <= 1.0
        expected_mb = est.dram_mb_per_step / tpf
        assert abs(est.mb_per_committed_tok - expected_mb) <= 0.2
        assert est.visible_tps > prev_tps
        assert est.mb_per_committed_tok < prev_mb
        assert est.crosses_1000_tps == (est.visible_tps >= 1000.0)
        assert est.crosses_2000_tps == (est.visible_tps >= 2000.0)
        prev_tps = est.visible_tps
        prev_mb = est.mb_per_committed_tok

    # 2. Hardware hierarchy: M5 Max strictly faster than M4 Pro for every model & regime
    for model_id in (
        "qwen4_35b_a3b_4bit",
        "qwen4_35b_a3b_2bit_experts",
        "inkling_2_mini_3loop_nvfp4",
        "inkling_2_mini_1loop_p2kv_nvfp4",
    ):
        for regime in ("mlx_stock", "mlx_custom_nax", "fused_metal"):
            m5 = estimate_single_stream_visible_tps(
                model=model_id, hardware="m5_max_128gb", engine_regime=regime, block_size=32, moespec_budget=24, tpf=10.0
            )
            m4 = estimate_single_stream_visible_tps(
                model=model_id, hardware="m4_pro_48gb", engine_regime=regime, block_size=32, moespec_budget=24, tpf=10.0
            )
            assert m5.visible_tps > m4.visible_tps
            assert m5.step_ms < m4.step_ms

    # 3. Engine hierarchy on Qwen4-35B-A3B M5 Max: mlx_stock (pad128) < mlx_custom_nax < fused_metal
    e_stock = estimate_single_stream_visible_tps(
        model="qwen4_35b_a3b_4bit", hardware="m5_max_128gb", engine_regime="mlx_stock", block_size=32, moespec_budget=24, tpf=14.0
    )
    e_nax = estimate_single_stream_visible_tps(
        model="qwen4_35b_a3b_4bit", hardware="m5_max_128gb", engine_regime="mlx_custom_nax", block_size=32, moespec_budget=24, tpf=14.0
    )
    e_metal = estimate_single_stream_visible_tps(
        model="qwen4_35b_a3b_4bit", hardware="m5_max_128gb", engine_regime="fused_metal", block_size=32, moespec_budget=24, tpf=14.0
    )
    assert e_stock.visible_tps < e_nax.visible_tps < e_metal.visible_tps
    assert e_metal.crosses_1000_tps is True
    assert e_stock.crosses_1000_tps is False

    # 4. Budget reduction speeds up verification in grouped regimes (B=24 faster than B=32)
    b32 = estimate_single_stream_visible_tps(
        model="inkling_2_mini_3loop_nvfp4", hardware="m5_max_128gb", engine_regime="mlx_stock", block_size=32, moespec_budget=32, tpf=10.0
    )
    b24 = estimate_single_stream_visible_tps(
        model="inkling_2_mini_3loop_nvfp4", hardware="m5_max_128gb", engine_regime="mlx_stock", block_size=32, moespec_budget=24, tpf=10.0
    )
    assert b24.verify_ms < b32.verify_ms
    assert b24.visible_tps > b32.visible_tps

    # 5. Full blueprint structure & JSON round-trip
    bp = build_v3_local_speed_blueprint()
    encoded = json.dumps(bp)
    decoded = json.loads(encoded)
    for key in (
        "section_a_current_splash_178_dflash2_l8_baselines",
        "section_b_moespec_plus_shallow_4l_tsd_sweeps",
        "section_c_host_engine_verdict",
        "section_d_scientific_honesty_1000_vs_2000_tps_constraints",
    ):
        assert key in decoded

    sec_c = decoded["section_c_host_engine_verdict"]
    assert sec_c["can_splash_178_host_moespec_plus_custom_tsd_L16_32"] is False
    assert sec_c["can_tensorfold_1310_host_moespec_plus_custom_tsd_L16_32"] is False

    sec_d = decoded["section_d_scientific_honesty_1000_vs_2000_tps_constraints"]
    assert sec_d["crossing_1000_tps_single_stream_local"]["m5_max_128gb"]["achievable_on_qwen4_35b_a3b"] is True
    assert sec_d["crossing_1000_tps_single_stream_local"]["m5_max_128gb"]["achievable_on_inkling_2_mini_3loop"] is False
    assert sec_d["crossing_2000_tps_single_stream_local"]["m5_max_128gb"]["achievable_on_qwen4_4bit"] is False
    assert sec_d["crossing_2000_tps_single_stream_local"]["m4_pro_48gb"]["achievable_on_35b_a3b_class"] is False


def test_tied_lm_head_projection_and_degenerate_logits_safety():
    """Verify external tied target lm_head projection and all--inf degenerate row guard."""
    mx.random.seed(11)
    cfg = TSDDrafterConfig(
        target_hidden_size=48,
        draft_hidden_size=32,
        intermediate_size=64,
        vocab_size=64,
        num_layers=3,
        num_heads=4,
        num_kv_heads=2,
        head_dim=8,
        num_taps=2,
        tie_target_lm_head=True,
        dtype="float32",
    )
    drafter = ShallowTSDBlockDrafter(cfg)
    ext_head = nn.Linear(48, 64, bias=False)
    blk = drafter.build_masked_block(mx.array([4]), 16)
    taps = mx.random.normal((1, 3, 2, 48))

    with pytest.raises(ValueError, match="lm_head_fn"):
        drafter.forward_block(blk, taps)

    logits, hidden = drafter.forward_block(blk, taps, lm_head_fn=ext_head)
    mx.eval(logits, hidden)
    assert logits.shape == (1, 16, 64)
    assert hidden.shape == (1, 16, 32)
    assert bool(mx.all(mx.isfinite(logits)).item())

    # Degenerate all--inf row must still yield finite probabilities & zero entropy (never NaN)
    all_neg_inf = mx.full((1, 8), float("-inf"), dtype=mx.float32)
    log_p, probs = safe_log_softmax_and_probs(all_neg_inf)
    ent = safe_token_entropy(all_neg_inf)
    mx.eval(log_p, probs, ent)
    assert bool(mx.all(mx.isfinite(log_p)).item())
    assert bool(mx.all(mx.isfinite(probs)).item())
    assert bool(mx.all(mx.isfinite(ent)).item())
    assert float(ent[0].item()) == 0.0
