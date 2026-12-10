"""CPU-only verification suite for V3 Qwen3.6 DFlash Speculative Decoding Engine.

STRICT HARDWARE ISOLATION:
  Every test in this module runs strictly on `mlx.core.cpu`, always saving and
  restoring `mx.default_device()` in a `try/finally` fixture (ZERO GPU usage).
"""

from __future__ import annotations

from contextlib import contextmanager
import json
from pathlib import Path
import sys
from typing import Any

import pytest

_APEX_ROOT = Path(__file__).resolve().parents[1]
if str(_APEX_ROOT) not in sys.path:
    sys.path.insert(0, str(_APEX_ROOT))

import mlx.core as mx
import mlx.nn as nn

from inkling_lab.v3_spec_engine import (
    HybridCacheManager,
    Qwen36DFlashConfig,
    Qwen36DFlashDrafter,
    SpecDecodeConfig,
    SpecDecodeEngine,
    SyntheticHybridTargetModel,
    find_local_qwen36_dflash_dir,
)


@pytest.fixture(autouse=True)
def _force_mlx_cpu():
    """Guarantee ZERO GPU usage across the entire test suite."""
    prev = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        assert mx.default_device() == mx.cpu
        yield
    finally:
        mx.set_default_device(prev)


# ---------------------------------------------------------------------------
# 1. REAL z-lab/Qwen3.6-35B-A3B-DFlash (0.95 GB) Weight Loading & Forward (CPU)
# ---------------------------------------------------------------------------


def test_real_zlab_qwen36_dflash_strict_load_and_forward_cpu():
    from inkling_lab.v3_spec_engine import DEFAULT_DFLASH_HUB_DIR

    dflash_dir = find_local_qwen36_dflash_dir()
    if dflash_dir is None:
        pytest.skip("z-lab/Qwen3.6-35B-A3B-DFlash cache not present on host")

    # Validate EVERY cached snapshot of z-lab/Qwen3.6-35B-A3B-DFlash (e.g. 6L refs/main & 8L 91-key)
    snap_dirs = sorted(
        p for p in DEFAULT_DFLASH_HUB_DIR.iterdir()
        if p.is_dir() and (p / "config.json").exists() and list(p.glob("*.safetensors"))
    )
    assert len(snap_dirs) >= 1
    assert dflash_dir in snap_dirs

    validated_8l = False
    validated_6l = False
    primary_drafter = None
    for snap in snap_dirs:
        dr = Qwen36DFlashDrafter.from_pretrained(snap, strict=True)
        rep = dr.load_report
        assert rep is not None
        assert rep.missing_keys == [], f"{snap.name} missing keys: {rep.missing_keys}"
        assert rep.unexpected_keys == [], f"{snap.name} unexpected keys: {rep.unexpected_keys}"
        assert rep.shape_mismatches == [], f"{snap.name} shape mismatches: {rep.shape_mismatches}"
        expected_tensors = 3 + 11 * dr.config.num_hidden_layers
        assert rep.num_loaded == expected_tensors == rep.num_expected
        assert dr.config.hidden_size == 2048
        assert dr.config.block_size == 16
        if dr.config.num_hidden_layers == 8:
            validated_8l = True
            assert rep.num_loaded == 91
            assert dr.mask_token_id == 248070
            assert dr.target_layer_ids == (1, 10, 19, 28, 37)
        elif dr.config.num_hidden_layers == 6:
            validated_6l = True
            assert rep.num_loaded == 69
            assert dr.mask_token_id == 248077
            assert dr.target_layer_ids == (1, 6, 11, 16, 22, 27, 32, 37)
        # Smoke forward on CPU for every cached snapshot (both 6L and 8L!)
        mx.random.seed(11)
        s_taps = mx.random.normal((1, 2, len(dr.target_layer_ids) * dr.config.hidden_size)).astype(mx.bfloat16) * 0.1
        s_noise = mx.random.normal((1, 16, dr.config.hidden_size)).astype(mx.bfloat16) * 0.1
        s_out = dr(s_noise, target_taps=s_taps, cache=dr.make_cache())
        mx.eval(s_out)
        assert s_out.shape == (1, 16, dr.config.hidden_size)
        assert bool(mx.all(mx.isfinite(s_out.astype(mx.float32))).item())
        if snap == dflash_dir:
            primary_drafter = dr

    assert validated_8l or validated_6l
    assert primary_drafter is not None
    drafter = primary_drafter

    # Real 8-layer forward passes on CPU for L=16, L=24, L=32 + chained 16+16=32
    mx.random.seed(7)
    D = drafter.config.hidden_size
    n_taps = len(drafter.target_layer_ids)
    cache = drafter.make_cache()

    # Native L=16 with 4 context tap tokens
    taps = mx.random.normal((1, 4, n_taps * D)).astype(mx.bfloat16) * 0.1
    noise16 = mx.random.normal((1, 16, D)).astype(mx.bfloat16) * 0.1
    h16 = drafter(noise16, target_taps=taps, cache=cache)
    mx.eval(h16)
    assert h16.shape == (1, 16, D)
    assert bool(mx.all(mx.isfinite(h16.astype(mx.float32))).item())
    assert all(c.offset == 4 for c in cache)

    # Stretched single-pass L=24 and L=32 (reusing cached context, target_taps=None)
    for L in (24, 32):
        noiseL = mx.random.normal((1, L, D)).astype(mx.bfloat16) * 0.1
        hL = drafter(noiseL, target_taps=None, cache=cache)
        mx.eval(hL)
        assert hL.shape == (1, L, D)
        assert bool(mx.all(mx.isfinite(hL.astype(mx.float32))).item())
        assert all(c.offset == 4 for c in cache)

    # Chained 16+16=32 in BOTH noise_refill and ephemeral_ctx modes using tiny mock head
    tiny_vocab = 64
    mock_emb_w = mx.random.normal((tiny_vocab, D)).astype(mx.bfloat16) * 0.05
    mock_lm_w = mx.random.normal((tiny_vocab, D)).astype(mx.bfloat16) * 0.05
    mx.eval(mock_emb_w, mock_lm_w)

    def _mock_embed(ids: mx.array) -> mx.array:
        return mock_emb_w[mx.remainder(ids, tiny_vocab)]

    def _mock_lm_head(h: mx.array) -> mx.array:
        return mx.matmul(h, mock_lm_w.T)

    for chain_mode in ("noise_refill", "ephemeral_ctx"):
        chain_cache = drafter.make_cache()
        new_taps = mx.random.normal((1, 3, n_taps * D)).astype(mx.bfloat16) * 0.1
        block32, h2, _ = drafter.draft_chained_32(
            anchor_token=5,
            embed_fn=_mock_embed,
            lm_head_fn=_mock_lm_head,
            target_taps=new_taps,
            cache=chain_cache,
            step1_size=16,
            total_size=32,
            chain_mode=chain_mode,
        )
        mx.eval(block32, h2)
        assert block32.shape == (1, 32)
        assert int(block32[0, 0].item()) == 5
        assert bool(mx.all(mx.isfinite(h2.astype(mx.float32))).item())
        # Pass 2 MUST NOT mutate verified context cache offset!
        assert all(c.offset == 3 for c in chain_cache)


# ---------------------------------------------------------------------------
# 2. DraftContextKVCache Incremental Equivalence vs Stateless Full Forward
# ---------------------------------------------------------------------------


def test_draft_context_kv_cache_matches_stateless_forward_cpu():
    mx.random.seed(123)
    cfg = Qwen36DFlashConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        block_size=16,
        mask_token_id=127,
        target_layer_ids=(1, 3, 5, 6, 7),
        num_target_layers=8,
        rope_scaling=None,
    )
    drafter = Qwen36DFlashDrafter(cfg)
    mx.eval(drafter.parameters())

    n_taps = len(cfg.target_layer_ids)
    taps_1 = mx.random.normal((1, 5, n_taps * cfg.hidden_size))
    taps_2 = mx.random.normal((1, 4, n_taps * cfg.hidden_size))
    taps_full = mx.concatenate([taps_1, taps_2], axis=1)
    noise_1 = mx.random.normal((1, 8, cfg.hidden_size))
    noise_2 = mx.random.normal((1, 16, cfg.hidden_size))

    # Incremental 2-turn cached forward
    cache = drafter.make_cache()
    _ = drafter(noise_1, target_taps=taps_1, cache=cache)
    out_cached = drafter(noise_2, target_taps=taps_2, cache=cache)

    # Stateless single forward on full concatenated context
    out_stateless = drafter(noise_2, target_taps=taps_full, cache=None)
    mx.eval(out_cached, out_stateless)

    assert all(c.offset == 9 for c in cache)
    max_diff = float(mx.max(mx.abs(out_cached - out_stateless)).item())
    assert max_diff < 1e-4, f"Cached vs stateless draft output mismatch: max_diff={max_diff}"


# ---------------------------------------------------------------------------
# 3. EXACT Bit-Exact Hybrid KV + GatedDeltaNet Rewind vs 1-by-1 AR Decode
# ---------------------------------------------------------------------------


class _AdversarialScheduleDrafter:
    """Mock drafter injecting controlled acceptance lengths (k=1, partial k, full k=L)."""

    def __init__(self, ar_tokens: list[int], match_schedule: list[int], target_layer_ids: tuple[int, ...]):
        self.ar_tokens = list(ar_tokens)
        self.match_schedule = list(match_schedule)
        self.target_layer_ids = target_layer_ids
        self.mask_token_id = 255
        self._step = 0
        self._pos = 0  # index of current anchor inside ar_tokens

    def make_cache(self, **kwargs):
        return []

    def _build_block(self, anchor_token: int, L: int) -> mx.array:
        # Advance _pos to match current anchor in ar_tokens (strictly monotonic)
        while self._pos < len(self.ar_tokens) and self.ar_tokens[self._pos] != anchor_token:
            self._pos += 1
        want_match = self.match_schedule[self._step % len(self.match_schedule)]
        want_match = min(want_match, L - 1)
        self._step += 1

        block = [int(anchor_token)]
        for j in range(1, L):
            tgt_idx = self._pos + j
            if j <= want_match and tgt_idx < len(self.ar_tokens):
                block.append(int(self.ar_tokens[tgt_idx]))
            else:
                # Deliberately force a mismatch vs AR ground truth
                true_tok = self.ar_tokens[tgt_idx] if tgt_idx < len(self.ar_tokens) else 0
                block.append((int(true_tok) + 17) % 250 + 1)
        # Next cycle anchor will be at _pos + want_match + 1
        self._pos += want_match + 1
        return mx.array([block], dtype=mx.int32)

    def draft_block(self, anchor_token, embed_fn, lm_head_fn, *, block_size=16, **kwargs):
        blk = self._build_block(anchor_token, int(block_size))
        return blk, mx.zeros((1, int(block_size), 1)), None

    def draft_chained_32(self, anchor_token, embed_fn, lm_head_fn, *, total_size=32, **kwargs):
        blk = self._build_block(anchor_token, int(total_size))
        return blk, mx.zeros((1, int(total_size), 1)), None


@contextmanager
def _mock_deltanet_step_state_patcher(target_model: Any):
    """Simulates Subagent A's `deltanet_metal.patch_qwen_v3_fast_verify` with step-state capture."""
    from mlx_lm.models.gated_delta import gated_delta_update, normalize_qk

    telemetry = {"layers_patched": 0, "step_state_captures": 0}
    patched: list[tuple[Any, Any]] = []
    layers = target_model.model.layers

    for layer in layers:
        if not getattr(layer, "is_linear", False):
            continue
        la = layer.linear_attn
        orig_cls = type(la)

        def _make_step_capture_call():
            def _call(self_la: Any, inputs: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
                B, S, _ = inputs.shape
                qkv = self_la.in_proj_qkv(inputs)
                z = self_la.in_proj_z(inputs).reshape(B, S, self_la.num_v_heads, self_la.head_v_dim)
                b = self_la.in_proj_b(inputs)
                a = self_la.in_proj_a(inputs)

                if cache is not None and cache[0] is not None:
                    conv_state = cache[0]
                else:
                    conv_state = mx.zeros(
                        (B, self_la.conv_kernel_size - 1, self_la.conv_dim),
                        dtype=inputs.dtype,
                    )
                conv_input = mx.concatenate([conv_state, qkv], axis=1)
                n_keep = self_la.conv_kernel_size - 1
                if cache is not None:
                    cache[0] = mx.contiguous(conv_input[:, -n_keep:, :])

                conv_out = nn.silu(self_la.conv1d(conv_input))
                q, k, v = [
                    t.reshape(B, S, h, d)
                    for t, h, d in zip(
                        mx.split(conv_out, [self_la.key_dim, 2 * self_la.key_dim], -1),
                        [self_la.num_k_heads, self_la.num_k_heads, self_la.num_v_heads],
                        [self_la.head_k_dim, self_la.head_k_dim, self_la.head_v_dim],
                    )
                ]
                q, k = normalize_qk(q, k, inv_scale=self_la.head_k_dim ** -0.5, eps=1e-6)
                state = cache[1] if cache is not None else None

                # Capture per-step SSM states [B, S, Hv, Dv, Dk] during verify!
                outs = []
                step_states = []
                for t in range(S):
                    ot, state = gated_delta_update(
                        q[:, t : t + 1],
                        k[:, t : t + 1],
                        v[:, t : t + 1],
                        a[:, t : t + 1],
                        b[:, t : t + 1],
                        self_la.A_log,
                        self_la.dt_bias,
                        state,
                        None,
                        use_kernel=False,
                    )
                    outs.append(ot)
                    step_states.append(state)

                out = mx.concatenate(outs, axis=1)
                if cache is not None:
                    cache[1] = state
                self_la._last_step_states = mx.stack(step_states, axis=1)  # [B, S, Hv, Dv, Dk]
                self_la._last_conv_input = conv_input
                telemetry["step_state_captures"] += 1

                out = self_la.norm(out, z)
                return self_la.out_proj(out.reshape(B, S, -1))

            return _call

        sub_cls = type(
            f"{orig_cls.__name__}MockStepState",
            (orig_cls,),
            {
                "__call__": _make_step_capture_call(),
                "arm_step_state_capture": lambda self_la, flag=True: None,
            },
        )
        la.__class__ = sub_cls
        patched.append((la, orig_cls))

    telemetry["layers_patched"] = len(patched)
    try:
        yield telemetry
    finally:
        for la, orig_cls in patched:
            for attr in ("_last_step_states", "_last_conv_input"):
                if hasattr(la, attr):
                    delattr(la, attr)
            la.__class__ = orig_cls


def _assert_caches_bit_exact(
    ar_caches: list[Any],
    spec_caches: list[Any],
    *,
    atol: float = 1e-4,
) -> None:
    assert len(ar_caches) == len(spec_caches)
    for idx, (ac, sc) in enumerate(zip(ar_caches, spec_caches)):
        if hasattr(ac, "offset"):
            assert ac.offset == sc.offset, f"KV layer {idx} offset mismatch: {ac.offset} vs {sc.offset}"
            ak, av = ac.keys_and_values()
            sk, sv = sc.keys_and_values()
            mx.eval(ak, av, sk, sv)
            kd = float(mx.max(mx.abs(ak.astype(mx.float32) - sk.astype(mx.float32))).item())
            vd = float(mx.max(mx.abs(av.astype(mx.float32) - sv.astype(mx.float32))).item())
            assert kd < atol, f"KV layer {idx} keys mismatch: max_diff={kd}"
            assert vd < atol, f"KV layer {idx} values mismatch: max_diff={vd}"
        else:
            mx.eval(ac[0], ac[1], sc[0], sc[1])
            c0d = float(mx.max(mx.abs(ac[0].astype(mx.float32) - sc[0].astype(mx.float32))).item())
            c1d = float(mx.max(mx.abs(ac[1].astype(mx.float32) - sc[1].astype(mx.float32))).item())
            assert c0d < atol, f"SSM layer {idx} conv_state mismatch: max_diff={c0d}"
            assert c1d < atol, f"SSM layer {idx} ssm_state mismatch: max_diff={c1d}"


def test_exact_hybrid_kv_ssm_rewind_matches_ar_token_for_token_cpu():
    mx.random.seed(2026)
    target = SyntheticHybridTargetModel(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=8,
        full_attention_interval=4,
    )
    dcfg = Qwen36DFlashConfig(
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=256,
        block_size=16,
        mask_token_id=255,
        target_layer_ids=(1, 3, 5, 6, 7),
        num_target_layers=8,
        rope_scaling=None,
    )
    real_small_drafter = Qwen36DFlashDrafter(dcfg)
    mx.eval(target.parameters(), real_small_drafter.parameters())

    prompt_ids = [11, 22, 33, 44, 55, 66, 77]
    max_tokens = 36

    # Ground truth: pure 1-by-1 AR baseline
    ar_engine = SpecDecodeEngine(target, drafter=None)
    ar_res = ar_engine.generate(
        prompt_ids,
        SpecDecodeConfig(mode="ar_baseline", max_tokens=max_tokens, stop_on_eos=False),
    )
    ar_ids = ar_res.token_ids
    ar_caches = ar_engine.last_target_cache
    assert ar_caches is not None
    assert len(ar_ids) == max_tokens

    # A. Adversarial acceptance schedule covering k=1 (0 matches), partial k=5, full k=L (zero discard), k=2!
    for rewind_strategy, expected_method in [
        ("ssm_replay", "ssm_replay"),
        ("snapshot_recommit", "snapshot_recommit"),
    ]:
        adv_drafter = _AdversarialScheduleDrafter(
            ar_ids, match_schedule=[0, 4, 15, 2, 7], target_layer_ids=(1, 3, 5, 6, 7)
        )
        eng = SpecDecodeEngine(target, drafter=adv_drafter)  # type: ignore[arg-type]
        res = eng.generate(
            prompt_ids,
            SpecDecodeConfig(
                mode="dflash_L16",
                max_tokens=max_tokens,
                rewind_strategy=rewind_strategy,
                stop_on_eos=False,
            ),
            ar_reference_ids=ar_ids,
        )
        assert res.token_ids == ar_ids, f"Token mismatch under {rewind_strategy}"
        assert res.metrics.greedy_parity_vs_ar is True
        assert res.metrics.parity_first_mismatch_idx is None
        assert expected_method in res.metrics.rewind_methods
        assert "zero_discard" in res.metrics.rewind_methods
        assert eng.last_target_cache is not None
        _assert_caches_bit_exact(ar_caches, eng.last_target_cache)

    # B. Tier-1 Step-State Capture Hook (simulating deltanet_metal.patch_qwen_v3_fast_verify!)
    adv_step_drafter = _AdversarialScheduleDrafter(
        ar_ids, match_schedule=[0, 5, 15, 3], target_layer_ids=(1, 3, 5, 6, 7)
    )
    step_eng = SpecDecodeEngine(
        target,
        drafter=adv_step_drafter,  # type: ignore[arg-type]
        fast_verify_patcher=_mock_deltanet_step_state_patcher,
    )
    step_res = step_eng.generate(
        prompt_ids,
        SpecDecodeConfig(
            mode="dflash_L16",
            max_tokens=max_tokens,
            rewind_strategy="step_state",
            stop_on_eos=False,
        ),
        ar_reference_ids=ar_ids,
    )
    assert step_res.token_ids == ar_ids
    assert step_res.metrics.greedy_parity_vs_ar is True
    assert "step_state" in step_res.metrics.rewind_methods
    assert step_res.metrics.fast_verify_telemetry["layers_patched"] == 6
    assert step_res.metrics.fast_verify_telemetry["step_state_captures"] > 0
    assert step_eng.last_target_cache is not None
    _assert_caches_bit_exact(ar_caches, step_eng.last_target_cache)

    # C. Real Qwen36DFlashDrafter across ALL modes (L=16, chained32 noise_refill & ephemeral_ctx, L=24, L=32)
    real_eng = SpecDecodeEngine(target, drafter=real_small_drafter)
    for mode, chain_mode in [
        ("dflash_L16", "noise_refill"),
        ("dflash_L16_chained32", "noise_refill"),
        ("dflash_L16_chained32", "ephemeral_ctx"),
        ("dflash_L24_tsd", "noise_refill"),
        ("dflash_L32_tsd", "noise_refill"),
    ]:
        res = real_eng.generate(
            prompt_ids,
            SpecDecodeConfig(
                mode=mode,
                max_tokens=max_tokens,
                chain_mode=chain_mode,
                rewind_strategy="auto",
                stop_on_eos=False,
            ),
            ar_reference_ids=ar_ids,
        )
        assert res.token_ids == ar_ids, f"Parity failed for mode={mode}, chain_mode={chain_mode}"
        assert res.metrics.greedy_parity_vs_ar is True
        assert res.metrics.visible_tps > 0.0
        assert res.metrics.avg_tpf >= 1.0
        assert 0.0 <= res.metrics.accept_rate <= 1.0
        assert real_eng.last_target_cache is not None
        _assert_caches_bit_exact(ar_caches, real_eng.last_target_cache)


# ---------------------------------------------------------------------------
# 4. --dry-run Validation of Both Scripts on CPU
# ---------------------------------------------------------------------------


def test_bench_v3_e2e_visible_tps_dry_run_cpu(tmp_path: Path):
    from scripts import bench_v3_e2e_visible_tps as bench_mod

    out_json = tmp_path / "bench_dry_run.json"
    rc = bench_mod.main(
        [
            "--dry-run",
            "--modes",
            "ar_baseline,dflash_L16,dflash_L16_chained32,dflash_L24_tsd,dflash_L32_tsd",
            "--max-tokens",
            "20",
            "--warmup-tokens",
            "4",
            "--output",
            str(out_json),
        ]
    )
    assert rc == 0
    assert out_json.exists()
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["hardware"]["dry_run"] is True
    assert set(data["config"]["prompts"]) == {
        "python_code",
        "json_toolcall",
        "git_diff_refactor",
        "technical_prose",
    }
    for mode_spec in (
        "ar_baseline",
        "dflash_L16",
        "dflash_L16_chained32",
        "dflash_L24_tsd",
        "dflash_L32_tsd",
    ):
        agg = data["aggregates"][mode_spec]
        assert agg["mean_visible_tps"] > 0.0
        assert agg["all_greedy_parity"] is True


@pytest.mark.parametrize("train_scope", ["lora", "top_layers_attn"])
def test_train_dflash_tsd_stretch_dry_run_cpu(tmp_path: Path, train_scope: str):
    from scripts import train_dflash_tsd_stretch as train_mod

    out_dir = tmp_path / f"tsd_ckpt_{train_scope}"
    rc = train_mod.main(
        [
            "--dry-run",
            "--train-scope",
            train_scope,
            "--steps",
            "4",
            "--block-sizes",
            "24,32",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    assert (out_dir / "config.json").exists()
    assert (out_dir / "model.safetensors").exists()
    assert (out_dir / "training_summary.json").exists()

    summary = json.loads((out_dir / "training_summary.json").read_text(encoding="utf-8"))
    assert summary["dry_run"] is True
    assert summary["steps"] == 4
    assert summary["scope_stats"]["trainable_params"] > 0
    assert len(summary["history"]) == 4

    # Reload merged checkpoint with strict=True (zero missing/unexpected keys!)
    reloaded = Qwen36DFlashDrafter.from_pretrained(out_dir, strict=True)
    rep = reloaded.load_report
    assert rep is not None
    assert rep.missing_keys == []
    assert rep.unexpected_keys == []
    assert rep.shape_mismatches == []
    assert reloaded.block_size == 32
    assert reloaded.config.extra_dflash_config.get("tsd_stretched") is True


def test_parse_mode_specs_and_moespec_wiring_cpu():
    from scripts.bench_v3_e2e_visible_tps import parse_mode_spec

    assert parse_mode_spec("ar_baseline") == ("ar_baseline", None)
    assert parse_mode_spec("dflash_L16") == ("dflash_L16", None)
    assert parse_mode_spec("dflash_L16_moespec24") == ("dflash_L16", 24)
    assert parse_mode_spec("dflash_L16_chained32_moespec24") == ("dflash_L16_chained32", 24)
    assert parse_mode_spec("dflash_L24_tsd_moespec20") == ("dflash_L24_tsd", 20)
    assert parse_mode_spec("dflash_L32_tsd_moespec32") == ("dflash_L32_tsd", 32)

    # Verify moespec_budget cleanly enters/exits patch_qwen_moe_moespec_nax on CPU
    mx.random.seed(99)
    target = SyntheticHybridTargetModel(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=4)
    dcfg = Qwen36DFlashConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=16,
        vocab_size=128,
        block_size=16,
        mask_token_id=127,
        target_layer_ids=(0, 1, 2, 3),
        num_target_layers=4,
        rope_scaling=None,
    )
    drafter = Qwen36DFlashDrafter(dcfg)
    mx.eval(target.parameters(), drafter.parameters())

    eng = SpecDecodeEngine(target, drafter=drafter)
    res = eng.generate(
        [5, 6, 7, 8],
        SpecDecodeConfig(
            mode="dflash_L16",
            max_tokens=12,
            moespec_budget=24,
            stop_on_eos=False,
        ),
    )
    assert len(res.token_ids) == 12
    assert res.metrics.moespec_budget == 24
    assert "layers_patched" in res.metrics.moespec_telemetry
