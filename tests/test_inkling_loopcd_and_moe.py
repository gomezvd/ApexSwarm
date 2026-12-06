"""Unit and integration tests for Inkling-2-Mini LoopCD (post-think), MoE routing/pruning, and backend payload hygiene."""

from __future__ import annotations

import sys
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inkling_lab import apex_server  # noqa: E402
from inkling_lab.config import ModelArgs  # noqa: E402
from inkling_lab.loopcd import (  # noqa: E402
    GuardState,
    LoopCDConfig,
    LoopCDGuardState,
    TOK_CONTENT_TEXT,
    TOK_CONTENT_THINKING,
    TOK_END_MESSAGE,
    TOK_INVOKE_TOOL_JSON,
    compute_loopcd_logits,
    parse_loopcd_config,
)
from inkling_lab.loader import apply_expert_adapter, save_expert_adapter  # noqa: E402
from inkling_lab.model import Model  # noqa: E402
from inkling_lab.spec_decode import resolve_taps_for_passes  # noqa: E402


def _make_tiny_model(num_passes: int = 2, n_experts: int = 8, top_k: int = 2) -> Model:
    mx.random.seed(42)
    args = ModelArgs.from_dict(
        {
            "model_type": "inkling2",
            "text_config": {
                "hidden_size": 64,
                "num_hidden_layers": 4,
                "vocab_size": 200064,
                "unpadded_vocab_size": 200064,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 16,
                "swa_num_attention_heads": 4,
                "swa_num_key_value_heads": 2,
                "swa_head_dim": 16,
                "sliding_window_size": 32,
                "local_layer_ids": [0, 2],
                "d_rel": 16,
                "rel_extent": 64,
                "log_scaling_n_floor": 32,
                "log_scaling_alpha": 1.0,
                "rms_norm_eps": 1e-6,
                "qk_l2_clip_threshold": 10.0,
                "rel_l2_clip_threshold": 10.0,
                "sconv_kernel_size": 4,
                "n_layers_per_attn_res_block": 2,
                "n_routed_experts": n_experts,
                "num_experts_per_tok": top_k,
                "intermediate_size": 64,
                "mlp_gate_softcap": 30.0,
                "mlp_up_softcap": 30.0,
                "route_scale": 1.0,
                "final_logit_softcapping": 30.0,
                "loop_config": {
                    "core_start": 1,
                    "core_end": 3,
                    "num_passes": num_passes,
                    "gate_rank": 16,
                },
            },
        }
    )
    model = Model(args, layer_quant_modes={i: "nvfp4" for i in range(4)})
    for idx, layer in enumerate(model.language_model.layers):
        layer.mlp.gate.weight = mx.random.normal((n_experts, 64), dtype=mx.float32) * 0.2
        layer.mlp.gate.e_score_correction_bias = mx.linspace(
            -0.05, 0.05, n_experts, dtype=mx.float32
        )
        w1 = mx.random.normal((n_experts, 128, 64), dtype=mx.bfloat16) * (0.1 + 0.02 * idx)
        qw1, sc1 = mx.quantize(w1, group_size=16, bits=4, mode="nvfp4")
        layer.mlp.experts.gate_up_proj.weight = qw1
        layer.mlp.experts.gate_up_proj.scales = sc1
        w2 = mx.random.normal((n_experts, 64, 64), dtype=mx.bfloat16) * (0.1 + 0.02 * idx)
        qw2, sc2 = mx.quantize(w2, group_size=16, bits=4, mode="nvfp4")
        layer.mlp.experts.down_proj.weight = qw2
        layer.mlp.experts.down_proj.scales = sc2
    mx.eval(model.parameters())
    return model


def test_parse_loopcd_config_modes():
    assert parse_loopcd_config(None) is None
    assert parse_loopcd_config(False) is None
    cfg_true = parse_loopcd_config(True, omega_max=2.5, apc_beta=0.15)
    assert cfg_true is not None and cfg_true.is_active
    assert cfg_true.mode == "logits_skip_coda"
    assert cfg_true.bypass_thinking is True
    assert abs(cfg_true.omega_max - 2.5) < 1e-6
    assert abs(cfg_true.apc_beta - 0.15) < 1e-6

    cfg_dict = parse_loopcd_config(
        {"enabled": True, "mode": "logits", "omega_max": 0.65, "bypass_thinking": False}
    )
    assert cfg_dict is not None and cfg_dict.is_active
    assert cfg_dict.mode == "logits"
    assert abs(cfg_dict.omega_max - 0.65) < 1e-6
    assert cfg_dict.bypass_thinking is False


def test_loopcd_guard_post_think_and_tool_json_fsm():
    cfg = LoopCDConfig(enabled=True, mode="logits_skip_coda", omega_max=0.5, bypass_thinking=True)
    guard = LoopCDGuardState(cfg)
    # Enter <|content_thinking|>: bypassed under Post-Think-Only LoopCD
    guard.advance_token(TOK_CONTENT_THINKING)
    assert guard.state == GuardState.S1_THINKING
    assert guard.step_policy() == (False, 0.0)

    # Preview chunk without mutating guard
    preview = guard.preview_chunk_policies([30, TOK_CONTENT_TEXT, 40])
    assert preview == [(False, 0.0), (True, 1.0), (True, 1.0)]
    assert guard.state == GuardState.S1_THINKING

    # Transition to <|content_text|>: active on visible answer
    guard.advance_token(TOK_CONTENT_TEXT)
    assert guard.state == GuardState.S2_CONTENT_TEXT
    assert guard.step_policy() == (True, 1.0)

    # Clone before speculative draft and enter tool call JSON
    snap = guard.clone()
    guard.advance_token(TOK_INVOKE_TOOL_JSON)
    assert guard.state == GuardState.S4_JSON_STRUCT
    guard.advance_token(10, '{"code":')
    assert guard.step_policy() == (False, 0.0)
    guard.advance_token(13, '"def solve_problem(items):')
    assert guard.state == GuardState.S5_JSON_VAL_STR
    allow, scale = guard.step_policy()
    assert allow is True and abs(scale - 0.70) < 1e-6
    guard.advance_token(TOK_END_MESSAGE)
    assert guard.step_policy() == (False, 0.0)

    # Exact rollback via snapshot
    assert snap.state == GuardState.S2_CONTENT_TEXT
    assert snap.step_policy() == (True, 1.0)


def test_compute_loopcd_logits_zero_ulp_and_control_invariants():
    V = 200064
    mature = mx.zeros((1, 2, V), dtype=mx.float32)
    amateur = mx.zeros((1, 2, V), dtype=mx.float32)

    cfg_off = LoopCDConfig(enabled=False, mode="off")
    out_off = compute_loopcd_logits(mature, amateur, cfg_off)
    assert bool(mx.array_equal(out_off, mature))

    # Active config: pos 0 bypassed, pos 1 uncertain between tokens 100 and 101
    # while amateur strongly prefers 100 -> LoopCD boosts 101 above 100.
    m_vals = mx.full((1, 2, V), -12.0, dtype=mx.float32)
    a_vals = mx.full((1, 2, V), -12.0, dtype=mx.float32)
    m_vals[0, 1, 100] = 4.05
    m_vals[0, 1, 101] = 4.00
    m_vals[0, 1, TOK_INVOKE_TOOL_JSON] = 1.00  # < 10% control mass so step stays active
    a_vals[0, 1, 100] = 6.00
    a_vals[0, 1, 101] = 1.00
    a_vals[0, 1, TOK_INVOKE_TOOL_JSON] = -8.00

    cfg_on = LoopCDConfig(enabled=True, mode="logits_skip_coda", omega_max=0.5, apc_beta=0.10)
    out_on = compute_loopcd_logits(
        m_vals, a_vals, cfg_on, policies=[(False, 0.0), (True, 1.0)]
    )
    mx.eval(out_on)
    assert bool(mx.array_equal(out_on[:, 0, :], m_vals[:, 0, :]))
    assert float(out_on[0, 1, 101]) > float(out_on[0, 1, 100])
    # Control token 200049 has zero contrastive delta
    assert abs(float(out_on[0, 1, TOK_INVOKE_TOOL_JSON]) - float(m_vals[0, 1, TOK_INVOKE_TOOL_JSON])) < 1e-6


def test_model_zero_ulp_bypass_and_moe_controls():
    model = _make_tiny_model(num_passes=2, n_experts=8, top_k=2)
    x = mx.array([[10, 20, TOK_CONTENT_THINKING, 30, TOK_CONTENT_TEXT, 40]], dtype=mx.int32)

    base_logits = model(x)
    off_logits = model(x, loop_cd=LoopCDConfig(enabled=False, mode="off"))
    think_bypass_logits = model(
        x,
        loop_cd=LoopCDConfig(enabled=True, mode="logits_skip_coda", omega_max=0.5),
        loop_cd_policies=[(False, 0.0)] * x.shape[1],
    )
    mx.eval(base_logits, off_logits, think_bypass_logits)
    assert bool(mx.array_equal(base_logits, off_logits))
    assert bool(mx.array_equal(base_logits, think_bypass_logits))

    # Active Post-Think-Only LoopCD executes single-read concatenated lm_head cleanly
    cd_logits = model(
        x,
        loop_cd=LoopCDConfig(enabled=True, mode="logits_skip_coda", omega_max=0.5),
        loop_cd_policies=[(False, 0.0)] * 5 + [(True, 1.0)],
    )
    mx.eval(cd_logits)
    assert cd_logits.shape == base_logits.shape
    assert bool(mx.array_equal(cd_logits[:, :5, :], base_logits[:, :5, :]))

    # Expert bias masks (-1e9 on 0..3) strictly exclude masked experts
    mask = mx.array([-1e9, -1e9, -1e9, -1e9, 0.0, 0.0, 0.0, 0.0], dtype=mx.float32)
    probe: dict = {}
    masked_logits = model(
        x,
        moe_top_k=2,
        expert_bias_masks={0: mask, 1: mask, 2: mask, 3: mask},
        probe=probe,
    )
    mx.eval(masked_logits)
    for selected in probe["experts"].values():
        mx.eval(selected)
        assert int(mx.min(selected).item()) >= 4

    # Physical pruning to experts [4, 5, 6, 7] matches soft-masked forward logits
    keep = {0: [4, 5, 6, 7], 1: [4, 5, 6, 7], 2: [4, 5, 6, 7], 3: [4, 5, 6, 7]}
    model.prune_experts_physical(keep)
    assert model.args.text.n_routed_experts == 4
    pruned_logits = model(x, moe_top_k=2)
    mx.eval(pruned_logits)
    max_diff = float(mx.max(mx.abs(pruned_logits - masked_logits)).item())
    assert max_diff < 1e-3, f"Expected physical prune parity, got max_diff={max_diff}"


def test_resolve_taps_for_passes_and_backend_payload_hygiene():
    assert resolve_taps_for_passes(1) == (4, 10, 16, 24)
    assert resolve_taps_for_passes(2) == (4, 10, 28, 36)
    assert resolve_taps_for_passes(3) == (4, 22, 40, 48)

    tf_proxy = apex_server.ApexSwarmProxy(
        "http://127.0.0.1:18960",
        "inkling-2-mini-exl3",
        backend_engine="tensorfold",
    )
    raw = {
        "model": "apex-swarm-auto",
        "messages": [{"role": "user", "content": "hi"}],
        "moe_top_k": 6,
        "loop_cd": True,
        "omega_max": 0.5,
        "apc_beta": 0.1,
        "expert_profile": "coding",
    }
    tf_out = tf_proxy._prepare_backend_payload(raw, use_fast=True)
    for k in ("moe_top_k", "loop_cd", "omega_max", "apc_beta", "expert_profile"):
        assert k not in tf_out

    mlx_proxy = apex_server.ApexSwarmProxy(
        "http://127.0.0.1:18080",
        "inkling-2-mini-nvfp4",
        backend_engine="mlx",
    )
    mlx_raw = dict(raw, reasoning_effort="none")
    mlx_out = mlx_proxy._prepare_backend_payload(mlx_raw, use_fast=False)
    assert mlx_out.get("reasoning_effort") == "none"
    assert mlx_out.get("thinking_token_budget") == 0
    assert mlx_out.get("moe_top_k") == 6
    assert mlx_out.get("loop_cd") is True



def test_save_and_apply_expert_adapter_roundtrip(tmp_path: Path):
    teacher = _make_tiny_model(num_passes=2, n_experts=8, top_k=2)
    keep = {0: [1, 3, 5, 7], 1: [0, 2, 4, 6], 2: [2, 3, 6, 7], 3: [0, 1, 4, 5]}
    teacher.prune_experts_physical(keep)
    # Perturb router weights & biases to simulate KL-healed routers
    for i, lay in enumerate(teacher.language_model.layers):
        lay.mlp.gate.weight = lay.mlp.gate.weight + (0.123 * (i + 1))
        lay.mlp.gate.e_score_correction_bias = lay.mlp.gate.e_score_correction_bias - 0.031
    mx.eval(teacher.parameters())

    sf_path = save_expert_adapter(teacher, tmp_path / "router_code_m64.safetensors", keep)
    assert sf_path.is_file()

    student = _make_tiny_model(num_passes=2, n_experts=8, top_k=2)
    info = apply_expert_adapter(student, tmp_path, verbose=False)
    assert info["n_routed_experts"] == 4
    assert info["restored_routers"] == 4

    x = mx.array([[10, 20, 30, 40]], dtype=mx.int32)
    z_ref = teacher(x, moe_top_k=2)
    z_stu = student(x, moe_top_k=2)
    mx.eval(z_ref, z_stu)
    assert bool(mx.array_equal(z_ref, z_stu))
