"""Unit and integration tests for PHOTON-Draft v2 (D = G o U + O(1) KV Ring + Adaptive-K) in MLX."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import mlx.core as mx
from mlx import nn
import pytest

from inkling_lab.photon_draft import (
    PHOTONDraftConfig,
    PHOTONDrafter,
    PhotonGenStats,
    build_cross_window_mask,
    build_prefix_causal_mask,
    compute_photon_draft_loss,
    photon_speculative_generate,
    select_adaptive_block_size,
    vanilla_autoregressive_generate,
)
from inkling_lab.spec_decode import GenStats, generate_stream, generate_stream_photon


class _SimpleKVCache:
    """Minimal exact-rollback KV cache for synthetic MLX target model testing."""

    def __init__(self):
        self.keys: mx.array | None = None
        self.values: mx.array | None = None
        self.offset: int = 0

    def update_and_fetch(self, k: mx.array, v: mx.array) -> tuple[mx.array, mx.array]:
        if self.keys is None or self.offset == 0:
            self.keys = k
            self.values = v
        else:
            self.keys = mx.concatenate([self.keys[:, :, : self.offset, :], k], axis=2)
            self.values = mx.concatenate([self.values[:, :, : self.offset, :], v], axis=2)
        self.offset = int(self.keys.shape[2])
        return self.keys, self.values

    def trim(self, n: int) -> int:
        n = min(self.offset, max(0, int(n)))
        self.offset -= n
        return n


class _TinyDecoderLayer(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.n_heads = n_heads
        self.hd = d // n_heads
        self.scale = self.hd ** -0.5
        self.norm1 = nn.RMSNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.o_proj = nn.Linear(d, d, bias=False)
        self.norm2 = nn.RMSNorm(d)
        self.w1 = nn.Linear(d, d * 2, bias=False)
        self.w2 = nn.Linear(d * 2, d, bias=False)

    def __call__(self, x: mx.array, cache: _SimpleKVCache | None = None) -> mx.array:
        B, L, D = x.shape
        h = self.norm1(x)
        q = self.q_proj(h).reshape(B, L, self.n_heads, self.hd).transpose(0, 2, 1, 3)
        k = self.k_proj(h).reshape(B, L, self.n_heads, self.hd).transpose(0, 2, 1, 3)
        v = self.v_proj(h).reshape(B, L, self.n_heads, self.hd).transpose(0, 2, 1, 3)
        if cache is not None:
            k, v = cache.update_and_fetch(k, v)
        S = k.shape[2]
        q_pos = mx.arange(S - L, S)[:, None]
        k_pos = mx.arange(S)[None, :]
        mask = mx.where(k_pos <= q_pos, 0.0, -1e9).astype(x.dtype)[None, None, :, :]
        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.scale, mask=mask)
        attn = attn.transpose(0, 2, 1, 3).reshape(B, L, D)
        x = x + self.o_proj(attn)
        x = x + self.w2(nn.silu(self.w1(self.norm2(x))))
        return x


class _SyntheticTargetModel(nn.Module):
    """Fast deterministic float32 MLX causal LM for exact equivalence testing."""

    def __init__(self, vocab_size: int = 96, hidden_size: int = 64, num_layers: int = 4):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.embed_tokens = nn.Embedding(vocab_size, hidden_size)
        self.layers = [_TinyDecoderLayer(hidden_size, n_heads=4) for _ in range(num_layers)]
        self.norm = nn.RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)

    def make_cache(self) -> list[_SimpleKVCache]:
        return [_SimpleKVCache() for _ in range(self.num_layers)]

    def forward_with_hidden(
        self,
        inputs: mx.array,
        cache: list[_SimpleKVCache] | None = None,
        *,
        tap_layers: tuple[int, ...] = (),
        last_token_only: bool = False,
    ) -> tuple[mx.array, mx.array, mx.array | None]:
        h = self.embed_tokens(inputs)
        if cache is None:
            cache = [None] * len(self.layers)
        tap_set = set(tap_layers)
        recorded: dict[int, mx.array] = {}
        for idx, (layer, c) in enumerate(zip(self.layers, cache)):
            h = layer(h, cache=c)
            if idx in tap_set:
                recorded[idx] = h[:, -1:, :] if last_token_only else h
        h_final = self.norm(h)
        h_out = h_final[:, -1:, :] if last_token_only else h_final
        logits = self.lm_head(h_out)
        taps_stack = None
        if tap_layers:
            taps_stack = mx.stack([recorded[i] for i in tap_layers] + [h_out], axis=2)
        return logits, h_out, taps_stack


def _make_tiny_pair(
    tap_layers: tuple[int, ...] = (1, 2),
    context_window: int = 32,
    bidirectional_block: bool = False,
    draft_hidden_size: int = 64,
):
    mx.random.seed(123)
    target = _SyntheticTargetModel(vocab_size=96, hidden_size=64, num_layers=4)
    n_heads = 4
    hd = draft_hidden_size // n_heads
    cfg = PHOTONDraftConfig(
        target_hidden_size=64,
        vocab_size=96,
        draft_hidden_size=draft_hidden_size,
        intermediate_size=draft_hidden_size * 2,
        num_layers=2,
        num_heads=n_heads,
        num_kv_heads=2,
        head_dim=hd,
        prefix_len=4,
        context_window=context_window,
        max_block_size=16,
        default_block_size=8,
        tap_layers=tap_layers,
        u_bottleneck_dim=32,
        qkv_bias=False,
        use_qk_norm=True,
        use_out_proj=(draft_hidden_size != 64),
        tie_target_lm_head=True,
        bidirectional_block=bidirectional_block,
        use_early_exit_gate=True,
        dtype="float32",
    )
    drafter = PHOTONDrafter(cfg)
    drafter.set_dtype(mx.float32)
    mx.eval(target.parameters(), drafter.parameters())
    return target, drafter


def test_photon_drafter_shapes_prefix_causality_and_zero_kv():
    # Stateless mode (W=0) preserves exact 0 B persistent KV and prefix-causal invariance
    target, drafter = _make_tiny_pair(
        tap_layers=(1, 2), context_window=0, bidirectional_block=False, draft_hidden_size=48
    )
    assert drafter.persistent_kv_bytes == 0

    B, D = 2, 64
    h_t = mx.random.normal((B, D))
    e_t = mx.random.normal((B, D))
    taps = mx.random.normal((B, 3, D))

    for k in (4, 8, 16):
        logits, h_hat = drafter.forward_logits(
            h_t, e_t, target_model=target, taps=taps, block_size=k
        )
        mx.eval(logits, h_hat)
        assert h_hat.shape == (B, k, D)
        assert logits.shape == (B, k, 96)
        assert drafter.persistent_kv_bytes == 0

    h4 = drafter.forward_hidden(h_t, e_t, taps=taps, block_size=4)
    h8 = drafter.forward_hidden(h_t, e_t, taps=taps, block_size=8)
    mx.eval(h4, h8)
    max_diff = float(mx.max(mx.abs(h4 - h8[:, :4, :])).item())
    assert max_diff < 1e-5, f"Expected prefix-causal invariance, got max_diff={max_diff}"

    mask = build_prefix_causal_mask(prefix_len=4, block_size=8, dtype=mx.float32)
    assert mask.shape == (1, 1, 12, 12)
    cw_mask = build_cross_window_mask(
        ctx_len=32, block_size=8, dtype=mx.float32, bidirectional_block=False
    )
    assert cw_mask is not None and cw_mask.shape == (1, 1, 8, 40)


def test_bounded_o1_ring_buffer_context_invariance_64_to_2048():
    """Verify O(1) ring-buffer KV bytes remain strictly constant as sequence T grows 64 -> 2048."""
    target, drafter = _make_tiny_pair(
        tap_layers=(1, 2), context_window=64, bidirectional_block=True, draft_hidden_size=64
    )
    expected_bytes = drafter.persistent_kv_bytes
    assert expected_bytes == 2 * 2 * 2 * 64 * 16 * 4  # 32,768 bytes (< 512 KB!)
    assert expected_bytes < 512 * 1024

    drafter.reset()
    total_pushed = 0
    observed_bytes: dict[int, int] = {}
    for target_t in (64, 128, 512, 1024, 2048):
        while total_pushed < target_t:
            step_m = min(16, target_t - total_pushed)
            h_chunk = mx.random.normal((1, step_m, 64))
            t_chunk = mx.random.normal((1, step_m, 3, 64))
            drafter.push_context(h_chunk, taps_new=t_chunk)
            total_pushed += step_m
        mx.eval(*drafter._ring_k, *drafter._ring_v)
        observed_bytes[target_t] = drafter.live_kv_bytes
        assert drafter.live_kv_bytes == expected_bytes
        assert drafter.ring_valid_tokens == 64

    assert len(set(observed_bytes.values())) == 1, f"KV memory grew with T: {observed_bytes}"

    # Verify sliding-window forgetting invariance: only the last W=64 states determine output
    mx.random.seed(999)
    tail_h = mx.random.normal((1, 64, 64))
    tail_t = mx.random.normal((1, 64, 3, 64))
    prefix_h = mx.random.normal((1, 128, 64))
    prefix_t = mx.random.normal((1, 128, 3, 64))

    drafter.reset()
    drafter.push_context(tail_h, taps_new=tail_t)
    toks_a, _ = drafter.draft_block(tail_h[:, -1:], 7, target, taps=tail_t[:, -1:], block_size=8)

    drafter.reset()
    drafter.push_context(prefix_h, taps_new=prefix_t)
    drafter.push_context(tail_h, taps_new=tail_t)
    toks_b, _ = drafter.draft_block(tail_h[:, -1:], 7, target, taps=tail_t[:, -1:], block_size=8)
    assert toks_a == toks_b


def test_photon_draft_loss_lora_and_gradients():
    target, drafter = _make_tiny_pair(
        tap_layers=(1, 2), context_window=16, bidirectional_block=True, draft_hidden_size=64
    )
    target.freeze()
    n_lora = drafter.enable_lora(rank=8, alpha=8.0)
    assert n_lora == 6

    B, W, K, D = 4, 16, 8, 64
    taps_w = mx.random.normal((B, W, 3, D))
    tok_in = mx.array([1, 2, 3, 4], dtype=mx.int32)
    tgt_ids = mx.random.randint(0, 96, (B, K)).astype(mx.int32)
    tgt_h = mx.random.normal((B, K, D))
    top_ids = mx.random.randint(0, 96, (B, K, 8)).astype(mx.int32)
    top_probs = mx.softmax(mx.random.normal((B, K, 8)), axis=-1)

    def _loss(model):
        emb = target.embed_tokens(tok_in)
        logits, h_hat, conf_logit = model.forward_window_logits(
            taps_w, emb, target_model=target, block_size=K
        )
        loss, _ = compute_photon_draft_loss(
            logits,
            h_hat,
            tgt_ids,
            tgt_h,
            teacher_top_ids=top_ids,
            teacher_top_probs=top_probs,
            conf_logit=conf_logit,
            alpha_rec=0.3,
            kl_weight=0.5,
            conf_weight=0.15,
        )
        return loss

    loss, grads = nn.value_and_grad(drafter, _loss)(drafter)
    mx.eval(loss, grads)
    assert float(loss.item()) > 0.0
    from mlx.utils import tree_flatten

    grad_norms = [float(mx.linalg.norm(g).item()) for _, g in tree_flatten(grads)]
    assert any(gn > 0.0 for gn in grad_norms)

    # Verify LoRA merge produces clean deployable bf16 model without LoRA wrappers
    merged = drafter.export_merged_bf16()
    assert merged.config.dtype == "bfloat16"
    assert not any("lora_" in k for k, _ in tree_flatten(merged.parameters()))


def test_checkpoint_save_load_roundtrip(tmp_path: Path):
    target, drafter = _make_tiny_pair(
        tap_layers=(1, 2), context_window=32, bidirectional_block=True, draft_hidden_size=64
    )
    ckpt_dir = tmp_path / "photon_ckpt_v2"
    w_path, c_path = drafter.save_pretrained(ckpt_dir)
    assert w_path.exists() and w_path.name == "drafter.safetensors"
    assert c_path.exists() and c_path.name == "config.json"

    reloaded = PHOTONDrafter.from_pretrained(ckpt_dir)
    assert reloaded.persistent_kv_bytes == drafter.persistent_kv_bytes
    assert reloaded.config.tap_layers == (1, 2)
    assert reloaded.config.context_window == 32
    assert reloaded.config.architecture_version == 2

    tw = mx.random.normal((1, 32, 3, 64))
    e_t = target.embed_tokens(mx.array([[7]], dtype=mx.int32))
    lg1, hh1, cl1 = drafter.forward_window_logits(tw, e_t, target_model=target, block_size=8)
    lg2, hh2, cl2 = reloaded.forward_window_logits(tw, e_t, target_model=target, block_size=8)
    mx.eval(lg1, lg2, hh1, hh2, cl1, cl2)
    assert float(mx.max(mx.abs(hh1 - hh2)).item()) == 0.0
    assert float(mx.max(mx.abs(lg1 - lg2)).item()) == 0.0
    assert float(mx.max(mx.abs(cl1 - cl2)).item()) == 0.0


def test_adaptive_k_policy_and_strict_lossless_greedy_equivalence():
    # Verify Bayes-optimal block-size decision boundaries across confidence regimes
    assert select_adaptive_block_size([0.15, 0.12, 0.10, 0.08]) == 0
    assert select_adaptive_block_size([0.75, 0.65, 0.05, 0.02]) == 2
    assert select_adaptive_block_size([0.95, 0.94, 0.93, 0.92]) == 4
    assert select_adaptive_block_size([0.96] * 8) == 8

    target, drafter = _make_tiny_pair(
        tap_layers=(1, 2), context_window=32, bidirectional_block=True, draft_hidden_size=64
    )
    prompts = [
        [3, 11, 27, 42, 5, 19, 88, 12],  # Shorter than W=32
        [(i * 7 + 3) % 90 + 1 for i in range(48)],  # Longer than W=32
        [55, 12, 73, 4, 91, 20],
    ]
    for prompt in prompts:
        ar_toks, _ = vanilla_autoregressive_generate(
            target, prompt, max_tokens=44, temperature=0.0
        )
        for k, adp in [(4, False), (8, False), (8, True)]:
            sp_toks, sp_stats = photon_speculative_generate(
                target,
                drafter,
                prompt,
                max_tokens=44,
                block_size=k,
                adaptive_k=adp,
                temperature=0.0,
            )
            assert sp_toks == ar_toks, f"Greedy mismatch for K={k}, adaptive_k={adp}"
            assert sp_stats.drafter_kv_bytes == drafter.persistent_kv_bytes
            assert sp_stats.generated_tokens == 44
            assert sp_stats.verify_steps > 0
            assert sum(sp_stats.k_histogram.values()) == sp_stats.verify_steps


def test_spec_decode_opt_in_hook_and_stochastic():
    target, drafter = _make_tiny_pair(
        tap_layers=(), context_window=16, bidirectional_block=True, draft_hidden_size=64
    )
    prompt = [5, 10, 15, 20, 25, 30]
    ar_toks, _ = vanilla_autoregressive_generate(target, prompt, max_tokens=32, temperature=0.0)

    # 1. Via generate_stream(..., photon_drafter=..., drafter_kind="photon")
    st1 = GenStats()
    toks1 = list(
        generate_stream(
            target,
            prompt,
            max_tokens=32,
            max_draft=4,
            temperature=0.0,
            stats=st1,
            photon_drafter=drafter,
            drafter_kind="photon",
        )
    )
    assert toks1 == ar_toks
    assert st1.generated_tokens == 32
    assert st1.photon_drafts > 0

    # 2. Via generate_stream(..., photon_adaptive_k=True)
    st_adp = GenStats()
    toks_adp = list(
        generate_stream(
            target,
            prompt,
            max_tokens=32,
            max_draft=8,
            temperature=0.0,
            stats=st_adp,
            photon_drafter=drafter,
            drafter_kind="photon",
            photon_adaptive_k=True,
        )
    )
    assert toks_adp == ar_toks
    assert st_adp.generated_tokens == 32

    # 3. Via generate_stream_photon helper directly
    st2 = GenStats()
    toks2 = list(
        generate_stream_photon(
            target,
            prompt,
            drafter,
            max_tokens=32,
            block_size=8,
            adaptive_k=True,
            temperature=0.0,
            stats=st2,
        )
    )
    assert toks2 == ar_toks
    assert st2.verify_steps > 0

    # 4. Stochastic Leviathan rejection sampling smoke test (T > 0, top_p)
    st_s = PhotonGenStats()
    toks_s, st_s = photon_speculative_generate(
        target, drafter, prompt, max_tokens=24, block_size=4, temperature=0.8, top_p=0.9, stats=st_s
    )
    assert len(toks_s) == 24
    assert st_s.drafter_kv_bytes == drafter.persistent_kv_bytes


def test_real_trained_checkpoint_lossless_equivalence():
    """Verify real distilled v2 checkpoint on tb achieves 100% lossless match, O(1) KV < 512 KB, and strong tau."""
    repo_root = Path(__file__).resolve().parents[1]
    ckpt_dir = repo_root / "output" / "photon_draft"
    if not (ckpt_dir / "drafter.safetensors").exists():
        pytest.skip("Real trained checkpoint output/photon_draft/drafter.safetensors not present yet")

    import mlx_lm

    hub = (
        Path.home()
        / ".cache"
        / "huggingface"
        / "hub"
        / "models--mlx-community--Qwen2.5-Coder-1.5B-Instruct-4bit"
        / "snapshots"
    )
    snaps = sorted([p for p in hub.iterdir() if p.is_dir() and (p / "config.json").exists()])
    if not snaps:
        pytest.skip("Qwen2.5-Coder-1.5B-Instruct-4bit snapshot not cached locally")

    target_model, tokenizer = mlx_lm.load(str(snaps[-1]))
    drafter = PHOTONDrafter.from_pretrained(ckpt_dir, fuse_q8=True)
    assert drafter.persistent_kv_bytes < 512 * 1024

    eos_ids = set(getattr(tokenizer, "eos_token_ids", set()) or set())
    prompts = [
        "def binary_search(nums: list[int], target: int) -> int:\n    lo, hi = 0, len(nums) - 1\n",
        "class TokenBucket:\n    def __init__(self, rate: float, capacity: int):\n        ",
    ]
    taus = []
    for p in prompts:
        pids = tokenizer.encode(p)
        ar_toks, _ = vanilla_autoregressive_generate(
            target_model, pids, max_tokens=48, temperature=0.0, eos_token_ids=eos_ids
        )
        for k, adp in [(4, False), (8, False), (8, True)]:
            sp_toks, st = photon_speculative_generate(
                target_model,
                drafter,
                pids,
                max_tokens=48,
                block_size=k,
                adaptive_k=adp,
                temperature=0.0,
                eos_token_ids=eos_ids,
            )
            assert sp_toks == ar_toks, f"Real checkpoint greedy mismatch for K={k}, adp={adp}"
            assert st.drafter_kv_bytes == drafter.persistent_kv_bytes
            taus.append(st.mean_tokens_per_step)
    assert max(taus) > 1.5, f"Expected real trained v2 drafter tau > 1.5, got {taus}"


def test_photon_draft_loader_and_stack_wiring(tmp_path):
    """Verify load_photon_drafter dimension guard, server CLI flags, and start_apexswarm_stack.sh wiring."""
    import subprocess
    from inkling_lab.photon_draft import (
        PHOTONDraftConfig,
        PHOTONDrafter,
        find_local_photon_draft_dir,
        load_photon_drafter,
    )

    cfg = PHOTONDraftConfig(
        target_hidden_size=64,
        draft_hidden_size=64,
        u_bottleneck_dim=32,
        num_layers=1,
        num_heads=4,
        num_kv_heads=2,
        head_dim=16,
        intermediate_size=128,
        context_window=16,
        tap_layers=(0, 1),
        max_block_size=8,
        default_block_size=4,
        dtype="float32",
    )
    dr = PHOTONDrafter(cfg)
    ckpt = tmp_path / "photon_draft_mini"
    dr.save_pretrained(ckpt)

    assert find_local_photon_draft_dir(ckpt) == ckpt.resolve()
    loaded = load_photon_drafter(ckpt, fuse_bits=0, target_hidden_size=64, verbose=False)
    assert loaded.config.target_hidden_size == 64

    with pytest.raises(ValueError, match="does not match target model hidden_size=1536"):
        load_photon_drafter(ckpt, fuse_bits=0, target_hidden_size=1536, verbose=False)

    # Verify inkling_lab.server CLI exposes --drafter photon + --photon-adaptive-k
    help_out = subprocess.check_output(
        [sys.executable, "-m", "inkling_lab.server", "--help"],
        text=True,
        cwd=str(Path(__file__).resolve().parent.parent),
    )
    assert "--photon-adaptive-k" in help_out
    assert "--photon-draft-dir" in help_out
    assert "--photon-fuse-bits" in help_out
    assert "photon" in help_out

    # Verify start_apexswarm_stack.sh syntax and flags (and no undefined $APEX_DIR)
    sh_path = Path(__file__).resolve().parent.parent / "scripts" / "start_apexswarm_stack.sh"
    sh_txt = sh_path.read_text(encoding="utf-8")
    assert "$APEX_DIR" not in sh_txt
    assert "--photon-adaptive-k" in sh_txt
    assert "APEX_PHOTON_ADAPTIVE_K" in sh_txt
    assert "APEX_PHOTON_CODET" in sh_txt
    subprocess.check_call(["zsh", "-n", str(sh_path)])
