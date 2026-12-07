"""Pytest suite for Track 4: PHOTON-Uptrain v2 MLX Auxiliary Model & 16-Lane CodeT Pool."""

from __future__ import annotations

import json
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import mlx_lm
import pytest
from mlx.utils import tree_flatten
from mlx_lm.models.cache import KVCache

from experimental.photon_uptrain.codet_pool import (
    HELD_OUT_FUNC_NAMES,
    SAMPLE_CODET_TASKS,
    CodeTTask,
    PhotonCodeTPool,
    VanillaCodeTPool,
    extract_test_snippet,
    run_test_in_sandbox,
    validate_test_ast,
)
from experimental.photon_uptrain.corpus import is_leak_free
from experimental.photon_uptrain.model import (
    PHOTONUptrainConfig,
    PHOTONUptrainLM,
    cache_active_nbytes,
    resolve_default_backbone_path,
)


def _tiny_scratch_config() -> PHOTONUptrainConfig:
    """Tiny L=2 (C=[4, 2], B=8, split_layers=0) config for backwards-compat tests."""
    return PHOTONUptrainConfig(
        backbone_path="",
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        intermediate_size=128,
        local_intermediate_size=128,
        chunk_lengths=[4, 2],
        converter_prefix=[2, 2],
        split_layers=0,
        local_window=0,
        f1_layers=1,
        g2_layers=1,
        g1_layers=1,
        lora_layers=0,
        lora_rank=0,
        alpha=0.3,
        use_pretrained_backbone=False,
        scratch_top_layers=2,
        kv_cache_step=8,
    )


def _tiny_b4_l1_config() -> PHOTONUptrainConfig:
    """Tiny L=1 (C=[4], R=[4], B=4, split_layers=0) config."""
    return PHOTONUptrainConfig(
        backbone_path="",
        vocab_size=256,
        d_model=64,
        n_heads=4,
        n_kv_heads=2,
        intermediate_size=128,
        local_intermediate_size=128,
        chunk_lengths=[4],
        converter_prefix=[4],
        split_layers=0,
        local_window=0,
        f1_layers=1,
        g2_layers=1,
        g1_layers=2,
        lora_layers=0,
        lora_rank=0,
        alpha=0.3,
        use_pretrained_backbone=False,
        scratch_top_layers=2,
        kv_cache_step=8,
    )


def test_config_validation_and_shapes():
    cfg = _tiny_scratch_config()
    assert cfg.n_levels == 2
    assert cfg.meta_context == 8
    cfg.validate(seq_len=32)
    with pytest.raises(ValueError):
        cfg.validate(seq_len=30)

    model = PHOTONUptrainLM.from_scratch(cfg)
    ids = mx.random.randint(0, cfg.vocab_size, shape=(2, 32), dtype=mx.int32)
    out = model.forward_loss(ids)
    mx.eval(out["logits"], out["loss"], out["loss_token"], out["loss_rec"])

    assert out["logits"].shape == (2, 32, cfg.vocab_size)
    assert len(out["encoder_states"]) == 3
    assert out["encoder_states"][0].shape == (2, 32, cfg.d_model)
    assert out["encoder_states"][1].shape == (2, 8, cfg.d_model)
    assert out["encoder_states"][2].shape == (2, 4, cfg.d_model)
    assert out["reconstructions"][0].shape == (2, 8, cfg.d_model)
    assert out["reconstructions"][1].shape == (2, 32, cfg.d_model)

    # Also validate B=4, L=1 config & shapes
    cfg_b4 = _tiny_b4_l1_config()
    assert cfg_b4.n_levels == 1
    assert cfg_b4.meta_context == 4
    cfg_b4.validate(seq_len=24)
    with pytest.raises(ValueError):
        cfg_b4.validate(seq_len=22)

    m_b4 = PHOTONUptrainLM.from_scratch(cfg_b4)
    ids_b4 = mx.random.randint(0, cfg_b4.vocab_size, shape=(2, 24), dtype=mx.int32)
    out_b4 = m_b4.forward_loss(ids_b4)
    mx.eval(out_b4["logits"], out_b4["loss"], out_b4["loss_token"], out_b4["loss_rec"])
    assert out_b4["logits"].shape == (2, 24, cfg_b4.vocab_size)
    assert len(out_b4["encoder_states"]) == 2
    assert out_b4["encoder_states"][0].shape == (2, 24, cfg_b4.d_model)
    assert out_b4["encoder_states"][1].shape == (2, 6, cfg_b4.d_model)
    assert out_b4["reconstructions"][0].shape == (2, 24, cfg_b4.d_model)


def test_strict_causality_intra_and_inter_meta_context():
    cfg = _tiny_scratch_config()
    model = PHOTONUptrainLM.from_scratch(cfg)
    mx.random.seed(7)
    ids = mx.random.randint(0, cfg.vocab_size, shape=(1, 32), dtype=mx.int32)
    base_logits = model.forward_loss(ids)["logits"]
    mx.eval(base_logits)

    for k in (5, 8, 17):
        pert = mx.array(ids)
        pert[0, k] = (int(ids[0, k]) + 17) % cfg.vocab_size
        pert_logits = model.forward_loss(pert)["logits"]
        mx.eval(pert_logits)

        prefix_diff = float(mx.max(mx.abs(base_logits[:, : k + 1, :] - pert_logits[:, : k + 1, :])))
        future_diff = float(mx.max(mx.abs(base_logits[:, k + 1 :, :] - pert_logits[:, k + 1 :, :])))
        assert prefix_diff == 0.0, f"Causality leak at k={k}: prefix_diff={prefix_diff}"
        assert future_diff > 0.0, f"Future logits insensitive to perturbation at k={k}"


def test_b4_l1_causality_gradient_and_recgen_parity():
    cfg = _tiny_b4_l1_config()
    model = PHOTONUptrainLM.from_scratch(cfg)
    mx.random.seed(19)
    ids = mx.random.randint(0, cfg.vocab_size, shape=(1, 24), dtype=mx.int32)
    base_logits = model.forward_loss(ids)["logits"]
    mx.eval(base_logits)

    # Strict causality for B=4, L=1
    for k in (2, 4, 11):
        pert = mx.array(ids)
        pert[0, k] = (int(ids[0, k]) + 13) % cfg.vocab_size
        pert_logits = model.forward_loss(pert)["logits"]
        mx.eval(pert_logits)
        prefix_diff = float(mx.max(mx.abs(base_logits[:, : k + 1, :] - pert_logits[:, : k + 1, :])))
        future_diff = float(mx.max(mx.abs(base_logits[:, k + 1 :, :] - pert_logits[:, k + 1 :, :])))
        assert prefix_diff == 0.0, f"B=4 causality leak at k={k}: prefix_diff={prefix_diff}"
        assert future_diff > 0.0, f"B=4 future logits insensitive at k={k}"

    # Exact PHOTON Eq. 1 loss & gradient flow for B=4, L=1
    batch = mx.random.randint(0, cfg.vocab_size, shape=(4, 24), dtype=mx.int32)
    out = model.forward_loss(batch)
    mx.eval(out["loss"], out["loss_token"], out["loss_rec"])
    expected_loss = float(out["loss_token"]) + cfg.alpha * float(out["loss_rec"])
    assert abs(float(out["loss"]) - expected_loss) < 1e-4

    def loss_fn(m, x):
        return m.forward_loss(x)["loss"]

    vg = nn.value_and_grad(model, loss_fn)
    loss0, grads = vg(model, batch)
    mx.eval(loss0, grads)
    flat_grads = dict(tree_flatten(grads))
    for prefix in ("chunker_1", "converter_1", "decoder_1", "start_latent_1", "scratch_top"):
        matched = [g for k, g in flat_grads.items() if k.startswith(prefix)]
        assert matched, f"Missing B=4 gradients for {prefix}"
        assert max(float(mx.max(mx.abs(g))) for g in matched) > 0.0, f"Zero B=4 grad for {prefix}"

    # Greedy RecGen parity vs forward_loss (prompt_len=12, gen=8)
    prompt = ids[:, :12]
    rec = model.generate_batch_recgen(prompt_ids=prompt, n_lanes=1, max_new_tokens=8, temperature=0.0)
    full = mx.concatenate([prompt, rec.tokens], axis=1)
    tf_logits = model.forward_loss(full)["logits"]
    mx.eval(tf_logits)
    tf_greedy = mx.argmax(tf_logits[:, 12:20, :], axis=-1)
    mx.eval(tf_greedy)
    assert rec.tokens.tolist() == tf_greedy.tolist(), (
        f"B=4 RecGen greedy mismatch vs forward_loss: {rec.tokens.tolist()} != {tf_greedy.tolist()}"
    )


def test_photon_loss_equation_and_gradient_flow():
    cfg = _tiny_scratch_config()
    model = PHOTONUptrainLM.from_scratch(cfg)
    mx.random.seed(11)
    ids = mx.random.randint(0, cfg.vocab_size, shape=(4, 32), dtype=mx.int32)

    out = model.forward_loss(ids)
    mx.eval(out["loss"], out["loss_token"], out["loss_rec"])
    expected_loss = float(out["loss_token"]) + cfg.alpha * float(out["loss_rec"])
    assert abs(float(out["loss"]) - expected_loss) < 1e-4

    def loss_fn(m, x):
        return m.forward_loss(x)["loss"]

    vg = nn.value_and_grad(model, loss_fn)
    loss0, grads = vg(model, ids)
    mx.eval(loss0, grads)

    flat_grads = dict(tree_flatten(grads))
    required_prefixes = (
        "chunker_1",
        "chunker_2",
        "encoder_1",
        "converter_1",
        "converter_2",
        "decoder_1",
        "decoder_2",
        "start_latent_2",
        "bottleneck_norm",
    )
    for prefix in required_prefixes:
        matched = [g for k, g in flat_grads.items() if k.startswith(prefix)]
        assert matched, f"Missing gradients for module {prefix}"
        max_norm = max(float(mx.max(mx.abs(g))) for g in matched)
        assert max_norm > 0.0, f"Zero gradient for module {prefix}"

    opt = optim.AdamW(learning_rate=1e-3)
    cur_loss = float(loss0)
    for _ in range(15):
        lval, g = vg(model, ids)
        g, _ = optim.clip_grad_norm(g, max_norm=1.0)
        opt.update(model, g)
        mx.eval(lval, model.parameters(), opt.state)
        cur_loss = float(lval)
    assert cur_loss < float(loss0), f"Loss failed to decrease: {cur_loss} >= {float(loss0)}"


def test_checkpoint_save_and_reload_parity(tmp_path: Path):
    for name, cfg in (("l2_b8", _tiny_scratch_config()), ("l1_b4", _tiny_b4_l1_config())):
        sub = tmp_path / name
        model = PHOTONUptrainLM.from_scratch(cfg)
        ids = mx.random.randint(0, cfg.vocab_size, shape=(1, 16), dtype=mx.int32)
        ref_logits = model.forward_loss(ids)["logits"]
        mx.eval(ref_logits)

        w_path, c_path = model.save_adapters(sub)
        assert w_path.exists() and w_path.stat().st_size > 0
        assert c_path.exists()

        reloaded, _ = PHOTONUptrainLM.from_checkpoint(sub)
        rel_logits = reloaded.forward_loss(ids)["logits"]
        mx.eval(rel_logits)

        max_diff = float(mx.max(mx.abs(ref_logits.astype(mx.float32) - rel_logits.astype(mx.float32))))
        assert max_diff < 5e-2, f"Reloaded logits diverged for {name}: max_diff={max_diff}"


def test_pretrained_checkpoint_and_16lane_kv_compression():
    ckpt_dir = Path("output/photon_uptrain")
    assert (ckpt_dir / "uptrain_adapters.safetensors").exists(), "Missing v2 uptrained checkpoint"
    photon, tok = PHOTONUptrainLM.from_checkpoint(ckpt_dir)
    assert photon.config.meta_context == 4
    assert photon.config.split_layers == 20
    assert photon.config.local_window == 160

    log = json.loads((ckpt_dir / "train_log.json").read_text(encoding="utf-8"))
    conv = log["convergence_summary"]
    assert conv["val_loss_token_end"] < conv["val_loss_token_start"]
    assert conv["val_loss_token_end"] < 1.0, f"Expected unseen val_loss_token < 1.0, got {conv['val_loss_token_end']}"
    assert conv["val_loss_rec_end"] < conv["val_loss_rec_start"]
    assert conv["val_bottleneck_cos_end"] > conv["val_bottleneck_cos_start"]

    # Verify strict causality AND bit-exact greedy forward_loss vs RecGen parity on the real Split-Backbone v2 checkpoint
    mx.random.seed(23)
    seq = mx.random.randint(100, 5000, shape=(1, 200), dtype=mx.int32)
    base_logits = photon.forward_loss(seq)["logits"]
    mx.eval(base_logits)
    for k in (19, 165):
        pert = mx.array(seq)
        pert[0, k] = (int(seq[0, k]) + 17) % 5000 + 100
        pert_logits = photon.forward_loss(pert)["logits"]
        mx.eval(pert_logits)
        prefix_diff = float(mx.max(mx.abs(base_logits[:, : k + 1, :] - pert_logits[:, : k + 1, :])))
        future_diff = float(mx.max(mx.abs(base_logits[:, k + 1 :, :] - pert_logits[:, k + 1 :, :])))
        assert prefix_diff == 0.0, f"Split-Backbone causality leak at k={k}: {prefix_diff}"
        assert future_diff > 0.0, f"Split-Backbone future insensitive at k={k}"

    # Greedy RecGen parity both below W (prompt=32) and above W (prompt=192 > 160)
    for plen in (32, 192):
        p = seq[:, :plen]
        rec_p = photon.generate_batch_recgen(prompt_ids=p, n_lanes=1, max_new_tokens=8, temperature=0.0)
        full_p = mx.concatenate([p, rec_p.tokens], axis=1)
        tf_logits = photon.forward_loss(full_p)["logits"]
        mx.eval(tf_logits)
        tf_greedy = mx.argmax(tf_logits[:, plen : plen + 8, :], axis=-1)
        mx.eval(tf_greedy)
        assert rec_p.tokens.tolist() == tf_greedy.tolist(), (
            f"Split-Backbone greedy parity mismatch at plen={plen}: {rec_p.tokens.tolist()} != {tf_greedy.tolist()}"
        )

    # Verify real N=16 KV compression at T=512 (>3x) and T=1024 (>5.5x), plus T=2048 (>8.5x at N=4 to stay <7 GB RAM)
    vanilla, _ = mlx_lm.load(resolve_default_backbone_path())

    for n_lanes, ctx_len, min_ratio in ((16, 512, 3.0), (16, 1024, 5.5), (4, 2048, 8.5)):
        new_toks = 32
        prompt_ids = mx.random.randint(10, 1000, shape=(n_lanes, ctx_len), dtype=mx.int32)
        rec = photon.generate_batch_recgen(
            prompt_ids=prompt_ids,
            n_lanes=n_lanes,
            max_new_tokens=new_toks,
            temperature=0.0,
        )
        assert rec.tokens.shape == (n_lanes, new_toks)
        assert rec.kv_cache_len <= (ctx_len + new_toks) // photon.config.meta_context

        v_cache = [KVCache() for _ in range(len(vanilla.model.layers))]
        v_logits = vanilla(prompt_ids, cache=v_cache)
        mx.eval(v_logits, *[c.keys for c in v_cache])
        vanilla_kv_bytes = cache_active_nbytes(v_cache)
        del v_cache, v_logits
        mx.clear_cache()

        ratio = vanilla_kv_bytes / max(rec.kv_cache_active_bytes, 1)
        assert ratio > min_ratio, (
            f"Expected >{min_ratio:.1f}x KV compression at N={n_lanes}, T={ctx_len}, got {ratio:.2f}x"
        )


def test_codet_pool_ast_validation_and_real_sandbox_filter():
    ok, _, _, _ = validate_test_ast("def test_bad(:\n    assert True")
    assert ok is False

    ok, _, has_a, _ = validate_test_ast("def test_empty():\n    x = 1 + 1", target_func="foo")
    assert ok is True and has_a is False

    ok, err, _, _ = validate_test_ast("import subprocess\ndef test_evil():\n    assert foo(1) == 1", target_func="foo")
    assert ok is False and "blocked" in err

    extracted, raw_ok = extract_test_snippet(
        "1, 0, 5) == 1\n    assert clamp_value(10, 0, 5) == 5\n    assert clamp_value(1, ",
        hint_prefix="def test_clamp():\n    assert clamp_value(",
    )
    assert raw_ok is False
    ok, _, has_a, asserts = validate_test_ast(extracted, target_func="clamp_value")
    assert ok and has_a and len(asserts) == 2

    ref_code = "def clamp_value(x, lo, hi):\n    if lo > hi:\n        raise ValueError('bad')\n    return max(lo, min(x, hi))\n"
    good_test = "def test_ok():\n    assert clamp_value(3, 0, 5) == 3\n    assert clamp_value(-2, 0, 5) == 0\n"
    bad_test = "def test_fail():\n    assert clamp_value(3, 0, 5) == 99\n"

    passed_good, err_good, _ = run_test_in_sandbox(ref_code, good_test)
    assert passed_good is True and err_good == ""

    passed_bad, err_bad, _ = run_test_in_sandbox(ref_code, bad_test)
    assert passed_bad is False and "AssertionError" in err_bad


def test_v2_real_sandbox_passing_and_mutant_killing():
    """End-to-end v2 gate: real 16-lane PHOTON RecGen unlocks high-yield AST-valid, passing, mutant-killing tests on unseen functions."""
    ckpt_dir = Path("output/photon_uptrain")
    assert (ckpt_dir / "uptrain_adapters.safetensors").exists(), "Missing v2 uptrained checkpoint"
    model, tok = PHOTONUptrainLM.from_checkpoint(ckpt_dir)
    pool = PhotonCodeTPool(model, tok, sandbox_timeout=3.0)

    selected_names = ("clamp_value", "run_length_encode", "second_largest")
    tasks = [t for t in SAMPLE_CODET_TASKS if t.name in selected_names]
    assert len(tasks) == 3

    total_lanes = 0
    total_ast = 0
    total_pass = 0
    total_killed = 0
    total_mutants = 0

    for idx, task in enumerate(tasks):
        report = pool.generate_and_verify(
            task,
            n_lanes=16,
            max_new_tokens=52,
            temperature=0.55,
            seed=100 + idx,
        )
        assert report.n_lanes == 16
        assert len(report.candidates) == 16
        assert report.recgen_stats["kv_cache_active_mb"] > 0.0
        assert report.recgen_stats["agg_tok_per_sec"] > 0.0
        assert report.passing_count >= 1, f"Zero sandbox-passing tests on unseen task {task.name}"
        assert report.mutants_killed >= 1, f"Zero mutants killed on unseen task {task.name}"

        total_lanes += report.n_lanes
        total_ast += report.ast_valid_count
        total_pass += report.passing_count
        total_killed += report.mutants_killed
        total_mutants += report.mutants_total

    ast_rate = total_ast / total_lanes
    pass_rate = total_pass / total_lanes
    kill_rate = total_killed / total_mutants
    assert ast_rate >= 0.75, f"Expected >=75% AST-valid rate, got {ast_rate:.2%}"
    assert pass_rate >= 0.25, f"Expected >=25% real sandbox-passing rate, got {pass_rate:.2%}"
    assert kill_rate >= 0.40, f"Expected >=40% real mutant-kill rate, got {kill_rate:.2%} ({total_killed}/{total_mutants})"

    # Smoke-verify VanillaCodeTPool baseline harness on 1 task (4 lanes for speed)
    vanilla, v_tok = mlx_lm.load(resolve_default_backbone_path())
    v_pool = VanillaCodeTPool(vanilla, v_tok, sandbox_timeout=3.0)
    v_rep = v_pool.generate_and_verify(tasks[0], n_lanes=4, max_new_tokens=40, temperature=0.55, seed=100)
    assert v_rep.n_lanes == 4
    assert len(v_rep.candidates) == 4
    assert v_rep.ast_valid_count >= 2


def test_corpus_anti_leakage_guard():
    assert len(HELD_OUT_FUNC_NAMES) == 10
    for fn in HELD_OUT_FUNC_NAMES:
        assert not is_leak_free(f"def {fn}(x):\n    return x\n"), f"Failed to block held-out {fn}"
        assert not is_leak_free(f"def test_x():\n    assert {fn}(1) == 1\n"), f"Failed to block call to {fn}"
    assert is_leak_free("def fib_iter(n):\n    return n\n\ndef test_fib():\n    assert fib_iter(0) == 0\n")

    corpus_path = Path("output/photon_uptrain/codet_corpus_v2.jsonl")
    assert corpus_path.exists(), "Missing verified leak-free CodeT corpus JSONL"
    n_records = 0
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            rec = json.loads(line)
            assert is_leak_free(rec["code"]), f"Leak detected in corpus record: {rec.get('family')}"
            n_records += 1
    assert n_records >= 2000, f"Expected >=2000 verified corpus records, got {n_records}"


def test_apex_swarm_photon_codet_integration(monkeypatch):
    """Verify APEX_PHOTON_CODET opt-in wiring in scripts/apex_swarm.py."""
    import asyncio
    import types

    sys.path.insert(0, str(Path("scripts").resolve()))
    import apex_swarm

    # Helper extraction & executable suite normalization checks
    assert apex_swarm._extract_primary_python_func("def _helper(): pass\ndef solve_dp(n): return n\n") == "solve_dp"
    assert apex_swarm._extract_primary_python_func("x = 1 + 2\nprint(x)\n") is None
    norm_single = apex_swarm._normalize_photon_codet_suite("def test_f():\n    assert f(1) == 2\n    assert f(2) == 3\n")
    assert norm_single == "assert f(1) == 2\nassert f(2) == 3"
    norm_pytest = apex_swarm._normalize_photon_codet_suite(
        "import pytest\ndef test_err():\n    with pytest.raises(ValueError):\n        f(-1)\n"
    )
    assert "class _ApexMiniPytest:" in norm_pytest and "with pytest.raises(ValueError):" in norm_pytest

    dummy_prob = types.SimpleNamespace(prompt="Write def add_two(a, b) -> int", kind="py")

    # Default (APEX_PHOTON_CODET unset / 0) must stay disabled
    monkeypatch.delenv("APEX_PHOTON_CODET", raising=False)
    sw_off = apex_swarm.Swarm(None, "http://127.0.0.1:18920", "m", dummy_prob, lanes=8)
    assert sw_off.photon_codet_enabled is False
    assert asyncio.run(sw_off._maybe_photon_codet_suites(["def add_two(a, b): return a + b"])) == []

    # Opt-in enabled with mocked PhotonCodeTPool verifying ranking, dedup, and trace telemetry
    from experimental.photon_uptrain.codet_pool import CandidateTestResult, CodeTPoolReport

    captured = {}

    class FakePool:
        def generate_and_verify(self, task, *, n_lanes=16, max_new_tokens=48, temperature=0.45):
            captured["task"] = task
            captured["n_lanes"] = n_lanes
            captured["max_new_tokens"] = max_new_tokens
            return CodeTPoolReport(
                task_name=task.name,
                n_lanes=n_lanes,
                recgen_stats={"kv_cache_active_mb": 43.5, "agg_tok_per_sec": 2600.0, "wall_seconds": 0.42},
                candidates=[
                    CandidateTestResult(
                        lane_id=0, raw_generation="", extracted_code="assert add_two(1, 2) == 3",
                        raw_ast_valid=True, ast_valid=True, ast_error="", has_assertion=True,
                        sandbox_passed=True, sandbox_error="", elapsed_ms=1.0,
                        unique_assertions=["assert add_two(1, 2) == 3"], killed_mutants=0,
                    ),
                    CandidateTestResult(
                        lane_id=1, raw_generation="", extracted_code="assert add_two(-5, 5) == 0",
                        raw_ast_valid=True, ast_valid=True, ast_error="", has_assertion=True,
                        sandbox_passed=True, sandbox_error="", elapsed_ms=1.0,
                        unique_assertions=["assert add_two(-5, 5) == 0"], killed_mutants=1,
                        killed_mutant_indices=[0],
                    ),
                    CandidateTestResult(
                        lane_id=2, raw_generation="", extracted_code="bad syntax(((",
                        raw_ast_valid=False, ast_valid=False, ast_error="SyntaxError", has_assertion=False,
                        sandbox_passed=False, sandbox_error="", elapsed_ms=0.1,
                    ),
                ],
                raw_ast_valid_count=2,
                ast_valid_count=2,
                ast_valid_rate=2 / 12,
                passing_count=2,
                passing_rate=2 / 12,
                unique_edge_cases=["assert add_two(-5, 5) == 0"],
                mutants_killed=1,
                mutants_total=1,
            )

    monkeypatch.setenv("APEX_PHOTON_CODET", "1")
    monkeypatch.setenv("APEX_PHOTON_CODET_LANES", "12")
    monkeypatch.setattr(apex_swarm, "_get_photon_codet_pool", lambda explicit_dir=None: FakePool())

    sw_on = apex_swarm.Swarm(None, "http://127.0.0.1:18920", "m", dummy_prob, lanes=8)
    assert sw_on.photon_codet_enabled is True
    assert sw_on.photon_codet_lanes == 12
    c0 = "def add_two(a, b):\n    return a + b\n"
    c1 = "def add_two(a, b):\n    return abs(a) + abs(b)\n"
    got = asyncio.run(
        sw_on._maybe_photon_codet_suites([c0, c1], existing_suites=["assert add_two(1, 2) == 3"])
    )
    assert captured["task"].func_name == "add_two"
    assert captured["task"].buggy_variants == [c1]
    assert captured["n_lanes"] == 12
    # Mutant-killing suite kept, existing duplicate skipped, invalid syntax excluded
    assert got == ["assert add_two(-5, 5) == 0"]
    codet_rows = [r for r in sw_on.trace if r.get("stage") == "photon_codet"]
    assert len(codet_rows) == 1
    assert codet_rows[0]["mutants_killed"] == 1
    assert codet_rows[0]["added_suites"] == 1
