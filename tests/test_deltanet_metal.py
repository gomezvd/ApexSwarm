"""CPU + Apple Silicon GPU parity and rollback tests for `inkling_lab.deltanet_metal`."""

from __future__ import annotations

from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mlx.core as mx
from mlx import nn
import pytest

from inkling_lab.deltanet_metal import (
    DeltaNetRewindBuffer,
    DeltaNetRewindEntry,
    FastVerifyConfig,
    add_rmsnorm_pad_gsum_metal,
    fa_gate_pad_gsum_metal,
    gdn_recurrent_fast_metal,
    gdn_rmsnorm_gated_pad_gsum_metal,
    pad_and_gsum_metal,
    patch_qwen_v3_fast_verify,
    rewind_deltanet_cache,
    rmsnorm_pad_gsum_metal,
)
from inkling_lab.v3_spec_engine import Qwen36DFlashConfig, Qwen36DFlashDrafter


def _ref_deltanet_recurrence(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    g: mx.array,
    beta: mx.array,
    state_in: mx.array,
) -> tuple[mx.array, mx.array]:
    """Pure MLX float32 reference for GatedDeltaNet recurrent update."""
    B, L, Hk, Dk = q.shape
    Hv, Dv = int(v.shape[2]), int(v.shape[3])
    rep = Hv // Hk
    qf = q.astype(mx.float32)
    kf = k.astype(mx.float32)
    vf = v.astype(mx.float32)
    gf = g.astype(mx.float32)
    bf = beta.astype(mx.float32)
    if rep > 1:
        qf = mx.repeat(qf, rep, axis=2)
        kf = mx.repeat(kf, rep, axis=2)
    state = state_in.astype(mx.float32)  # (B, Hv, Dv, Dk)
    ys = []
    for t in range(L):
        gt = gf[:, t, :, None, None]
        bt = bf[:, t, :, None]
        kt = kf[:, t]  # (B, Hv, Dk)
        qt = qf[:, t]  # (B, Hv, Dk)
        vt = vf[:, t]  # (B, Hv, Dv)
        state = state * gt
        kv_mem = mx.sum(state * kt[:, :, None, :], axis=-1)  # (B, Hv, Dv)
        delta = (vt - kv_mem) * bt
        state = state + delta[:, :, :, None] * kt[:, :, None, :]
        yt = mx.sum(state * qt[:, :, None, :], axis=-1)  # (B, Hv, Dv)
        ys.append(yt)
    y_out = mx.stack(ys, axis=1).astype(q.dtype)
    return y_out, state


def _has_metal_gpu() -> bool:
    try:
        return bool(mx.metal.is_available())
    except Exception:
        return False


class _DummyKVCache:
    def __init__(self, offset: int = 32):
        self.offset = offset
        self.trimmed_by = 0

    def trim(self, n: int) -> int:
        self.trimmed_by += int(n)
        self.offset = max(0, self.offset - int(n))
        return int(n)


class _DummyLinearAttn(nn.Module):
    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        return x * 0.5


class _DummySelfAttn(nn.Module):
    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        return x * 0.25


class _DummyMLP(nn.Module):
    def __call__(self, x: mx.array) -> mx.array:
        return x * 0.1


class _DummyHybridLayer(nn.Module):
    def __init__(self, hidden_size: int, is_linear: bool):
        super().__init__()
        self.is_linear = is_linear
        self.input_layernorm = nn.RMSNorm(hidden_size)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size)
        if is_linear:
            self.linear_attn = _DummyLinearAttn()
        else:
            self.self_attn = _DummySelfAttn()
        self.mlp = _DummyMLP()

    def __call__(self, x: mx.array, mask: Any = None, cache: Any = None) -> mx.array:
        h = self.input_layernorm(x)
        r = self.linear_attn(h, mask=mask, cache=cache) if self.is_linear else self.self_attn(h, mask=mask, cache=cache)
        x = x + r
        return x + self.mlp(self.post_attention_layernorm(x))


class _DummyHybridModel(nn.Module):
    def __init__(self, hidden_size: int = 64):
        super().__init__()
        self.layers = [
            _DummyHybridLayer(hidden_size, is_linear=True),
            _DummyHybridLayer(hidden_size, is_linear=False),
        ]

    def __call__(self, x: mx.array) -> mx.array:
        for layer in self.layers:
            x = layer(x)
        return x


@pytest.mark.skipif(not _has_metal_gpu(), reason="Requires Apple Silicon Metal GPU")
@pytest.mark.parametrize("L", [1, 5, 16, 24, 32])
def test_gdn_recurrent_fast_metal_variable_lengths_and_state_only(L: int) -> None:
    """Verify runtime l_tok_arr recurrence parity across L=1..32 and state_only replay."""
    prev_device = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        mx.random.seed(100 + L)
        Hk, Hv, Dk, Dv = 4, 8, 128, 128
        q = (mx.random.normal((1, L, Hk, Dk)) * 0.1).astype(mx.bfloat16)
        k = (mx.random.normal((1, L, Hk, Dk)) * 0.1).astype(mx.bfloat16)
        v = (mx.random.normal((1, L, Hv, Dv)) * 0.1).astype(mx.bfloat16)
        g = mx.sigmoid(mx.random.normal((1, L, Hv)) + 1.5).astype(mx.float32)
        beta = mx.sigmoid(mx.random.normal((1, L, Hv)) - 1.0).astype(mx.bfloat16)
        state0 = (mx.random.normal((1, Hv, Dv, Dk)) * 0.05).astype(mx.float32)
        mx.eval(q, k, v, g, beta, state0)

        y_ref, st_ref = _ref_deltanet_recurrence(q, k, v, g, beta, state0)
        y_got, st_got = gdn_recurrent_fast_metal(q, k, v, g, beta, state0)
        mx.eval(y_ref, st_ref, y_got, st_got)

        y_diff = float(mx.max(mx.abs(y_got.astype(mx.float32) - y_ref.astype(mx.float32))).item())
        st_diff = float(mx.max(mx.abs(st_got - st_ref)).item())
        assert y_diff < 5e-3, f"L={L} y max_diff={y_diff}"
        assert st_diff < 5e-4, f"L={L} state max_diff={st_diff}"

        # Also test state_only replay on a strict prefix k_accept < L
        if L > 1:
            k_acc = max(1, L // 2)
            _, st_pref_ref = _ref_deltanet_recurrence(
                q[:, :k_acc], k[:, :k_acc], v[:, :k_acc], g[:, :k_acc], beta[:, :k_acc], state0
            )
            _, st_pref_got = gdn_recurrent_fast_metal(
                q, k, v, g, beta, state0, num_steps=k_acc, state_only=True
            )
            mx.eval(st_pref_ref, st_pref_got)
            pref_diff = float(mx.max(mx.abs(st_pref_got - st_pref_ref)).item())
            assert pref_diff < 5e-4, f"L={L} k_acc={k_acc} state_only max_diff={pref_diff}"
    finally:
        mx.set_default_device(prev_device)


@pytest.mark.parametrize("accept_len", [0, 1, 2, 3, 7, 16])
def test_rewind_deltanet_cache_bit_exact_all_accept_lens(accept_len: int) -> None:
    """Verify DeltaNetRewindBuffer + rewind_deltanet_cache exact conv & ssm rollback."""
    prev_device = mx.default_device()
    dev = mx.gpu if _has_metal_gpu() else mx.cpu
    mx.set_default_device(dev)
    try:
        mx.random.seed(777 + accept_len)
        L = 16
        conv_k = 4
        n_keep = conv_k - 1
        Hk, Hv, Dk, Dv = 4, 8, 128, 128
        conv_dim = 32

        prev_conv = (mx.random.normal((1, n_keep, conv_dim)) * 0.2).astype(mx.bfloat16)
        qkv = (mx.random.normal((1, L, conv_dim)) * 0.2).astype(mx.bfloat16)
        prev_ssm = (mx.random.normal((1, Hv, Dv, Dk)) * 0.05).astype(mx.float32)

        q = (mx.random.normal((1, L, Hk, Dk)) * 0.1).astype(mx.bfloat16)
        k = (mx.random.normal((1, L, Hk, Dk)) * 0.1).astype(mx.bfloat16)
        v = (mx.random.normal((1, L, Hv, Dv)) * 0.1).astype(mx.bfloat16)
        g = mx.sigmoid(mx.random.normal((1, L, Hv)) + 1.5).astype(mx.float32)
        beta = mx.sigmoid(mx.random.normal((1, L, Hv)) - 1.0).astype(mx.bfloat16)

        _, full_ssm = _ref_deltanet_recurrence(q, k, v, g, beta, prev_ssm)
        full_conv = mx.contiguous(qkv[:, L - n_keep : L, :])
        mx.eval(prev_conv, qkv, prev_ssm, q, k, v, g, beta, full_ssm, full_conv)

        linear_cache: list[Any] = [full_conv, full_ssm]
        kv_cache = _DummyKVCache(offset=64)
        cache = [linear_cache, kv_cache]

        buf = DeltaNetRewindBuffer(
            entries={
                0: DeltaNetRewindEntry(
                    layer_idx=0,
                    num_tokens=L,
                    conv_kernel_size=conv_k,
                    prev_conv=prev_conv,
                    prev_ssm=prev_ssm,
                    qkv=qkv,
                    q=q,
                    k=k,
                    v=v,
                    g=g,
                    beta=beta,
                )
            },
            last_num_tokens=L,
        )

        info = rewind_deltanet_cache(cache, buf, accept_len=accept_len, trim_kv_cache=True)
        expected_trim = L - accept_len
        assert info["accept_len"] == accept_len
        assert info["trimmed"] == expected_trim
        assert kv_cache.trimmed_by == expected_trim
        assert len(buf.entries) == 0

        # Expected conv state after processing `accept_len` tokens from `prev_conv`
        concat_conv = mx.concatenate([prev_conv, qkv[:, :accept_len, :]], axis=1)
        exp_conv = concat_conv[:, -n_keep:, :]
        conv_diff = float(mx.max(mx.abs(linear_cache[0].astype(mx.float32) - exp_conv.astype(mx.float32))).item())
        assert conv_diff == 0.0, f"accept_len={accept_len} conv_diff={conv_diff}"

        # Expected ssm state after processing `accept_len` tokens from `prev_ssm`
        if accept_len == 0:
            exp_ssm = prev_ssm
        else:
            _, exp_ssm = _ref_deltanet_recurrence(
                q[:, :accept_len], k[:, :accept_len], v[:, :accept_len],
                g[:, :accept_len], beta[:, :accept_len], prev_ssm,
            )
        mx.eval(exp_ssm)
        ssm_diff = float(mx.max(mx.abs(linear_cache[1] - exp_ssm)).item())
        assert ssm_diff < 5e-4, f"accept_len={accept_len} ssm_diff={ssm_diff}"
    finally:
        mx.set_default_device(prev_device)


def test_rewind_deltanet_cache_invalid_accept_len_raises() -> None:
    buf = DeltaNetRewindBuffer(last_num_tokens=16)
    with pytest.raises(ValueError, match="out of valid range"):
        rewind_deltanet_cache([], buf, accept_len=-1)
    with pytest.raises(ValueError, match="out of valid range"):
        rewind_deltanet_cache([], buf, accept_len=17)


@pytest.mark.skipif(not _has_metal_gpu(), reason="Requires Apple Silicon Metal GPU")
@pytest.mark.parametrize("M", [1, 8, 16, 24, 32])
def test_fused_norms_and_gate_pad_gsum_parity(M: int) -> None:
    """Verify fused RMSNorm/AddRMSNorm/RMSNormGated/FAGate + pad_gsum Metal kernels."""
    prev_device = mx.default_device()
    mx.set_default_device(mx.gpu)
    try:
        mx.random.seed(321 + M)
        D = 256
        eps = 1e-6
        x = (mx.random.normal((M, D)) * 0.5).astype(mx.bfloat16)
        r = (mx.random.normal((M, D)) * 0.5).astype(mx.bfloat16)
        w = (mx.ones((D,)) + mx.random.normal((D,)) * 0.05).astype(mx.bfloat16)

        # 1. pad_and_gsum_metal
        xp, gs = pad_and_gsum_metal(x)
        mx.eval(xp, gs)
        m_pad = ((M + 15) // 16) * 16
        assert xp.shape == (m_pad, D)
        assert gs.shape == (m_pad, D // 64)
        exp_gs = mx.sum(x.astype(mx.float32).reshape(M, D // 64, 64), axis=-1)
        assert float(mx.max(mx.abs(gs[:M] - exp_gs)).item()) < 2e-3
        if m_pad > M:
            assert float(mx.max(mx.abs(xp[M:].astype(mx.float32))).item()) == 0.0

        # 2. rmsnorm_pad_gsum_metal
        rn_p, rn_gs = rmsnorm_pad_gsum_metal(x, w, eps)
        xf = x.astype(mx.float32)
        rms_ref = (xf * mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + eps) * w.astype(mx.float32)).astype(mx.bfloat16)
        mx.eval(rn_p, rn_gs, rms_ref)
        assert float(mx.max(mx.abs(rn_p[:M].astype(mx.float32) - rms_ref.astype(mx.float32))).item()) < 2e-2

        # 3. add_rmsnorm_pad_gsum_metal
        x_new, arn_p, arn_gs = add_rmsnorm_pad_gsum_metal(x, r, w, eps)
        x_sum_ref = (x.astype(mx.float32) + r.astype(mx.float32)).astype(mx.bfloat16)
        xsf = x_sum_ref.astype(mx.float32)
        arn_ref = (xsf * mx.rsqrt(mx.mean(xsf * xsf, axis=-1, keepdims=True) + eps) * w.astype(mx.float32)).astype(mx.bfloat16)
        mx.eval(x_new, arn_p, arn_gs, x_sum_ref, arn_ref)
        assert float(mx.max(mx.abs(x_new.astype(mx.float32) - x_sum_ref.astype(mx.float32))).item()) < 2e-2
        assert float(mx.max(mx.abs(arn_p[:M].astype(mx.float32) - arn_ref.astype(mx.float32))).item()) < 2e-2

        # 4. fa_gate_pad_gsum_metal
        out_p, out_gs = fa_gate_pad_gsum_metal(x, r)
        fg_ref = (x.astype(mx.float32) * mx.sigmoid(r.astype(mx.float32))).astype(mx.bfloat16)
        mx.eval(out_p, out_gs, fg_ref)
        assert float(mx.max(mx.abs(out_p[:M].astype(mx.float32) - fg_ref.astype(mx.float32))).item()) < 2e-2

        # 5. gdn_rmsnorm_gated_pad_gsum_metal
        Hv, Dv = 4, 128
        y = (mx.random.normal((1, M, Hv, Dv)) * 0.5).astype(mx.bfloat16)
        z = (mx.random.normal((1, M, Hv, Dv)) * 0.5).astype(mx.bfloat16)
        nw = (mx.ones((Dv,)) + mx.random.normal((Dv,)) * 0.05).astype(mx.bfloat16)
        gn_p, gn_gs = gdn_rmsnorm_gated_pad_gsum_metal(y, z, nw, eps)
        yf, zf = y.astype(mx.float32), z.astype(mx.float32)
        y_norm = yf * mx.rsqrt(mx.mean(yf * yf, axis=-1, keepdims=True) + eps) * nw.astype(mx.float32)
        silu_z = zf * mx.sigmoid(zf)
        gn_ref = (y_norm * silu_z).astype(mx.bfloat16).reshape(M, Hv * Dv)
        mx.eval(gn_p, gn_gs, gn_ref)
        assert float(mx.max(mx.abs(gn_p[:M].astype(mx.float32) - gn_ref.astype(mx.float32))).item()) < 3e-2
    finally:
        mx.set_default_device(prev_device)


def test_patch_qwen_v3_fast_verify_reversible_lifecycle() -> None:
    """Verify patch_qwen_v3_fast_verify cleanly restores layer classes even on error."""
    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        model = _DummyHybridModel(hidden_size=64)
        orig_classes = [type(l) for l in model.layers]
        x = mx.random.normal((1, 4, 64)).astype(mx.bfloat16)
        y_base = model(x)
        mx.eval(y_base)

        stats: dict[str, Any] = {}
        with patch_qwen_v3_fast_verify(model, FastVerifyConfig(budget=256), stats=stats) as tel:
            assert tel is stats
            assert tel["layers_patched"] == 2
            y_patched = model(x)
            mx.eval(y_patched)
            assert float(mx.max(mx.abs(y_patched.astype(mx.float32) - y_base.astype(mx.float32))).item()) < 1e-4

        assert [type(l) for l in model.layers] == orig_classes

        # Also verify restoration on exception
        with pytest.raises(RuntimeError, match="boom"):
            with patch_qwen_v3_fast_verify(model, FastVerifyConfig(budget=256)):
                raise RuntimeError("boom")
        assert [type(l) for l in model.layers] == orig_classes
    finally:
        mx.set_default_device(prev_device)


@pytest.mark.parametrize("bits", [8, 4])
def test_dflash_drafter_quantize_linears_q8_and_q4(bits: int) -> None:
    """Verify Qwen36DFlashDrafter.quantize_linears quantizes projections cleanly."""
    prev_device = mx.default_device()
    mx.set_default_device(mx.cpu)
    try:
        mx.random.seed(99)
        cfg = Qwen36DFlashConfig(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=32,
            vocab_size=256,
            block_size=16,
            mask_token_id=255,
            target_layer_ids=(1, 3, 5, 7),
            num_target_layers=8,
            rope_scaling=None,
        )
        drafter = Qwen36DFlashDrafter(cfg)
        mx.eval(drafter.parameters())

        noise_emb = mx.random.normal((1, 16, 128)).astype(mx.bfloat16)
        taps = mx.random.normal((1, 1, 4 * 128)).astype(mx.bfloat16)
        y_bf16 = drafter(noise_emb, target_taps=taps)
        mx.eval(y_bf16)

        n_quant = drafter.quantize_linears(bits=bits, group_size=64)
        mx.eval(drafter.parameters())
        assert n_quant > 0
        assert isinstance(drafter.fc, nn.QuantizedLinear)
        assert drafter.fc.bits == bits

        y_q = drafter(noise_emb, target_taps=taps)
        mx.eval(y_q)
        assert y_q.shape == y_bf16.shape
        assert bool(mx.all(mx.isfinite(y_q)).item())
    finally:
        mx.set_default_device(prev_device)
