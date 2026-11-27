"""Native MLX implementation of `incoai/Inkling-2-Mini-DFlash2` (DFlash2DraftModel).

Ported directly from the official `DFlash2DraftModel` specification (`config.json` + `dflash2.cpp` / PR #33049):
  - 5-layer Qwen3-style bidirectional block drafter (`sliding_window=2048`, 32Q/8KV heads, head_dim=128)
  - Shared single context projection (`fc [2304, 9216]` + `hidden_norm`) from Inkling's 4 execution visits
    `(4, 22, 40, 48)` (= entering visits `[5, 23, 41]` + post-final-norm `48`)
  - Dual-side dynamic group-16 2-tap convolutions (`attention_conv` & `mlp_conv`)
  - Ultra-fast Top-16 bilinear `candidate_selector` (rank 256, post-correction softcap 30.0 -> 8x less
    bandwidth than DSpark's Top-128 Markov head and ~5.5-7.1 tok/step acceptance on code!)
  - Drop-in API compatible with both 1-lane `spec_decode.py` (`DFlash2Drafter`) and 2-20 lane
    `ContinuousBatchEngine` (`BatchedDFlash2Pool`).
"""

from __future__ import annotations

import json
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
from mlx import nn

from .model import Model

DEFAULT_DFLASH2_GLOB = (
    Path.home()
    / ".cache"
    / "huggingface"
    / "hub"
    / "models--incoai--Inkling-2-Mini-DFlash2"
    / "snapshots"
)


def find_local_dflash2_dir() -> Path | None:
    """Locate locally cached `incoai/Inkling-2-Mini-DFlash2` snapshot if present."""
    if not DEFAULT_DFLASH2_GLOB.exists():
        return None
    for snap in sorted(DEFAULT_DFLASH2_GLOB.iterdir(), reverse=True):
        if (snap / "model.safetensors").exists() and (snap / "config.json").exists():
            return snap
    return None


def _dflash2_conv(
    hidden: mx.array,
    dynamic: mx.array,
    base: mx.array,
    side: int,
    *,
    group_size: int = 16,
) -> mx.array:
    """Exact 2-tap group-16 dynamic convolution from `dflash2.cpp:build_dflash2_conv`.

    hidden:  [B, L, D]
    dynamic: [B, L, 2 * 2 * (D // group_size)] -> reshaped [B, L, 2, 2, n_groups]
    base:    [2, 2, D]  ([side, tap, D])
    """
    B, L, D = hidden.shape
    n_groups = D // group_size
    # [B, L, 2, 2, n_groups] -> pick side -> [B, L, 2, n_groups, 1] -> broadcast to [B, L, 2, D]
    dyn_side = dynamic.reshape(B, L, 2, 2, n_groups)[:, :, side, :, :]  # [B, L, 2, n_groups]
    dyn_exp = mx.broadcast_to(dyn_side[..., None], (B, L, 2, n_groups, group_size)).reshape(B, L, 2, D)
    w = (dyn_exp.astype(mx.float32) + base[side][None, None, :, :].astype(mx.float32))  # [B, L, 2, D]

    h_f = hidden.astype(mx.float32)
    out = w[:, :, 0, :] * h_f
    if L > 1:
        prev = mx.concatenate([mx.zeros((B, 1, D), dtype=mx.float32), h_f[:, :-1, :]], axis=1)
        out = out + w[:, :, 1, :] * prev
    return out.astype(hidden.dtype)


class DFlash2Layer(nn.Module):
    def __init__(
        self,
        *,
        hidden_size: int = 2304,
        intermediate_size: int = 6912,
        num_heads: int = 32,
        num_kv_heads: int = 8,
        head_dim: int = 128,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 10000.0,
        conv_group_size: int = 16,
        conv_kernel_size: int = 2,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.inter_dim = intermediate_size
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.q_dim = num_heads * head_dim
        self.kv_dim = num_kv_heads * head_dim
        self.scaling = head_dim ** -0.5
        self.conv_group_size = conv_group_size
        self.conv_kernel_size = conv_kernel_size
        conv_proj_dim = 2 * conv_kernel_size * (hidden_size // conv_group_size)

        self.input_layernorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.post_attention_layernorm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)

        self.attn_conv_base = mx.zeros((2, conv_kernel_size, hidden_size), dtype=mx.bfloat16)
        self.attn_conv_proj = nn.Linear(hidden_size, conv_proj_dim, bias=False)
        self.mlp_conv_base = mx.zeros((2, conv_kernel_size, hidden_size), dtype=mx.bfloat16)
        self.mlp_conv_proj = nn.Linear(hidden_size, conv_proj_dim, bias=False)

        self.q_proj = nn.Linear(hidden_size, self.q_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, self.kv_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, self.kv_dim, bias=False)
        self.o_proj = nn.Linear(self.q_dim, hidden_size, bias=False)
        self.q_norm = nn.RMSNorm(head_dim, eps=rms_norm_eps)
        self.k_norm = nn.RMSNorm(head_dim, eps=rms_norm_eps)

        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

        self.rope = nn.RoPE(head_dim, traditional=False, base=rope_theta)
        self._qkv_proj: nn.Module | None = None
        self._kv_proj: nn.Module | None = None
        self._gate_up_proj: nn.Module | None = None

    def fuse_and_quantize(self, *, quantize_bits: int | None = 8, group_size: int = 64):
        def _pack(weights: list[mx.array]) -> nn.Module:
            w = mx.concatenate([x.astype(mx.bfloat16) for x in weights], axis=0)
            lin = nn.Linear(w.shape[1], w.shape[0], bias=False)
            lin.weight = w
            if quantize_bits:
                lin = nn.QuantizedLinear.from_linear(lin, group_size=group_size, bits=quantize_bits)
            return lin

        self._qkv_proj = _pack([self.q_proj.weight, self.k_proj.weight, self.v_proj.weight])
        self._kv_proj = _pack([self.k_proj.weight, self.v_proj.weight])
        self._gate_up_proj = _pack([self.gate_proj.weight, self.up_proj.weight])
        if quantize_bits:
            self.o_proj = nn.QuantizedLinear.from_linear(self.o_proj, group_size=group_size, bits=quantize_bits)
            self.down_proj = nn.QuantizedLinear.from_linear(self.down_proj, group_size=group_size, bits=quantize_bits)
        mx.eval(
            self._qkv_proj.parameters(),
            self._kv_proj.parameters(),
            self._gate_up_proj.parameters(),
            self.o_proj.parameters(),
            self.down_proj.parameters(),
            self.attn_conv_proj.parameters(),
            self.mlp_conv_proj.parameters(),
            self.attn_conv_base,
            self.mlp_conv_base,
        )
        self.q_proj = self.k_proj = self.v_proj = None
        self.gate_proj = self.up_proj = None

    def encode_ctx_kv(self, ctx: mx.array, offset: int | mx.array) -> tuple[mx.array, mx.array]:
        B, T, _ = ctx.shape
        if self._kv_proj is not None:
            kv = self._kv_proj(ctx)
            k, v = kv[..., : self.kv_dim], kv[..., self.kv_dim :]
        else:
            k, v = self.k_proj(ctx), self.v_proj(ctx)
        k = k.reshape(B, T, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        k = self.rope(self.k_norm(k), offset=offset)
        v = v.reshape(B, T, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)
        return k, v

    def forward_block(
        self,
        x: mx.array,
        k_ctx: mx.array | None,
        v_ctx: mx.array | None,
        offset: int | mx.array,
        mask: mx.array | None = None,
    ) -> mx.array:
        B, L, _ = x.shape
        h = self.input_layernorm(x)
        attn_dyn = self.attn_conv_proj(h)
        h = _dflash2_conv(h, attn_dyn, self.attn_conv_base, side=0, group_size=self.conv_group_size)

        if self._qkv_proj is not None:
            qkv = self._qkv_proj(h)
            q = qkv[..., : self.q_dim]
            k = qkv[..., self.q_dim : self.q_dim + self.kv_dim]
            v = qkv[..., self.q_dim + self.kv_dim :]
        else:
            q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)

        q = self.rope(self.q_norm(q.reshape(B, L, self.num_heads, self.head_dim).transpose(0, 2, 1, 3)), offset=offset)
        k = self.rope(self.k_norm(k.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)), offset=offset)
        v = v.reshape(B, L, self.num_kv_heads, self.head_dim).transpose(0, 2, 1, 3)

        if k_ctx is not None:
            k_all = mx.concatenate([k_ctx, k], axis=2)
            v_all = mx.concatenate([v_ctx, v], axis=2)
        else:
            k_all, v_all = k, v

        attn_out = mx.fast.scaled_dot_product_attention(q, k_all, v_all, scale=self.scaling, mask=mask)
        attn_out = self.o_proj(attn_out.transpose(0, 2, 1, 3).reshape(B, L, -1))
        attn_out = _dflash2_conv(attn_out, attn_dyn, self.attn_conv_base, side=1, group_size=self.conv_group_size)
        x = x + attn_out

        f = self.post_attention_layernorm(x)
        mlp_dyn = self.mlp_conv_proj(f)
        f = _dflash2_conv(f, mlp_dyn, self.mlp_conv_base, side=0, group_size=self.conv_group_size)
        if self._gate_up_proj is not None:
            gu = self._gate_up_proj(f)
            act = nn.silu(gu[..., : self.inter_dim]) * gu[..., self.inter_dim :]
        else:
            act = nn.silu(self.gate_proj(f)) * self.up_proj(f)
        mlp_out = self.down_proj(act)
        mlp_out = _dflash2_conv(mlp_out, mlp_dyn, self.mlp_conv_base, side=1, group_size=self.conv_group_size)
        return x + mlp_out


class DFlash2Drafter(nn.Module):
    """5-layer `incoai/Inkling-2-Mini-DFlash2` drafter with Top-16 bilinear selector.

    Drop-in compatible with `spec_decode.py`'s `dspark` interface (`reset`, `add_ctx`, `draft`).
    """

    def __init__(self, cfg: dict[str, Any], *, unpadded_vocab_size: int):
        super().__init__()
        dcfg = cfg["dflash_config"]
        self.hidden_size = int(cfg["hidden_size"])
        self.num_layers = int(cfg["num_hidden_layers"])
        self.num_kv_heads = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.sliding_window = int(cfg.get("sliding_window", 2048))
        self.block_size = int(dcfg.get("block_size", 8))
        self.mask_token_id = int(dcfg.get("mask_token_id", 200056))
        self.selector_rank = int(dcfg.get("selector_rank", 256))
        self.selector_top_k = int(dcfg.get("selector_top_k", 16))
        self.softcap = float(dcfg.get("final_logit_softcapping", 30.0))
        self.softcap_after = dcfg.get("selector_softcap_mode", "after_correction") == "after_correction"
        self.unpadded_vocab_size = unpadded_vocab_size
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        rope_theta = float((cfg.get("rope_parameters") or {}).get("rope_theta", 10000.0))

        self.fc = nn.Linear(4 * self.hidden_size, self.hidden_size, bias=False)
        self.hidden_norm = nn.RMSNorm(self.hidden_size, eps=eps)
        self.norm = nn.RMSNorm(self.hidden_size, eps=eps)
        self.layers = [
            DFlash2Layer(
                hidden_size=self.hidden_size,
                intermediate_size=int(cfg["intermediate_size"]),
                num_heads=int(cfg["num_attention_heads"]),
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                rms_norm_eps=eps,
                rope_theta=rope_theta,
                conv_group_size=int(dcfg.get("conv_group_size", 16)),
                conv_kernel_size=int(dcfg.get("conv_kernel_size", 2)),
            )
            for _ in range(self.num_layers)
        ]

        # Top-16 bilinear selector weights
        self.sel_hidden_proj = nn.Linear(self.hidden_size, self.selector_rank, bias=False)
        self.pred_codebook = mx.zeros((unpadded_vocab_size, self.selector_rank), dtype=mx.bfloat16)
        self.succ_codebook = mx.zeros((unpadded_vocab_size, self.selector_rank), dtype=mx.bfloat16)

        # Per-session context KV state
        self.ctx_k: list[mx.array | None] = [None] * self.num_layers
        self.ctx_v: list[mx.array | None] = [None] * self.num_layers
        self.ctx_len: int = 0
        self.last_stochastic: tuple[mx.array, mx.array] | None = None

    def reset(self):
        self.ctx_k = [None] * self.num_layers
        self.ctx_v = [None] * self.num_layers
        self.ctx_len = 0
        self.last_stochastic = None

    def project_taps(self, taps_4: mx.array) -> mx.array:
        """taps_4: [B, T, 4, D] -> normalized context [B, T, D]."""
        B, T, _, D = taps_4.shape
        cat = taps_4.reshape(B, T, 4 * D).astype(mx.bfloat16)
        return self.hidden_norm(self.fc(cat))

    def add_ctx(self, taps_4: mx.array):
        T = taps_4.shape[1]
        if T <= 0:
            return
        offset = self.ctx_len
        ctx = self.project_taps(taps_4)
        for l, layer in enumerate(self.layers):
            k, v = layer.encode_ctx_kv(ctx, offset=offset)
            if self.ctx_k[l] is None:
                self.ctx_k[l], self.ctx_v[l] = k, v
            else:
                self.ctx_k[l] = mx.concatenate([self.ctx_k[l], k], axis=2)
                self.ctx_v[l] = mx.concatenate([self.ctx_v[l], v], axis=2)
            if self.ctx_k[l].shape[2] > self.sliding_window:
                self.ctx_k[l] = self.ctx_k[l][:, :, -self.sliding_window :, :]
                self.ctx_v[l] = self.ctx_v[l][:, :, -self.sliding_window :, :]
        self.ctx_len += T

    def draft(
        self,
        anchor_token: int,
        target_model: Model,
        *,
        max_draft: int = 7,
        adaptive: bool = True,
        min_cum_prob: float = 0.0,
        step_base_ms: float = 16.0,
        step_per_tok_ms: float = 3.1,
        draft_overhead_ms: float = 3.2,
        temperature: float = 0.0,
        top_p: float | None = None,
    ) -> tuple[list[int], list[float]]:
        blk = self.block_size
        max_draft = min(max_draft, blk - 1)
        T = self.ctx_len

        # Target's embed() applies tok_norm (critical fix from PR #33049!)
        tok_row = mx.array([[anchor_token] + [self.mask_token_id] * (blk - 1)], dtype=mx.int32)
        x = target_model.language_model.embed(tok_row)  # [1, 8, D]
        for l, layer in enumerate(self.layers):
            x = layer.forward_block(x, self.ctx_k[l], self.ctx_v[l], offset=T)

        hidden = self.norm(x)[0, 1 : 1 + max_draft, :]  # [max_draft, D]
        base_logits = target_model.lm_head(hidden)[:, : self.unpadded_vocab_size].astype(mx.float32)
        if not self.softcap_after and self.softcap > 0.0:
            base_logits = mx.tanh(base_logits / self.softcap) * self.softcap

        K = self.selector_top_k  # 16!
        cand_ids = mx.argpartition(-base_logits, kth=K - 1, axis=-1)[:, :K]  # [max_draft, 16]
        unary = mx.take_along_axis(base_logits, cand_ids, axis=-1)           # [max_draft, 16]
        gate = self.sel_hidden_proj(hidden).astype(mx.float32)               # [max_draft, 256]
        succ_all = mx.take(self.succ_codebook, cand_ids, axis=0).astype(mx.float32)  # [max_draft, 16, 256]

        prev = mx.array(anchor_token, dtype=mx.int32)
        draft_toks = []
        draft_probs = []
        draft_q_rows = [] if temperature > 0.0 else None
        inv_t = (1.0 / temperature) if temperature > 0.0 else 1.0

        for i in range(max_draft):
            pred_v = self.pred_codebook[prev].astype(mx.float32)  # [256]
            cond = pred_v * gate[i]                               # [256]
            lg = unary[i] + (succ_all[i] @ cond)                  # [16]
            if self.softcap_after and self.softcap > 0.0:
                lg = mx.tanh(lg / self.softcap) * self.softcap
            if temperature <= 0.0:
                i0 = mx.argmax(lg)
                best_lg = lg[i0]
                p1 = 1.0 / mx.sum(mx.exp(lg - best_lg))
                best = cand_ids[i, i0]
                draft_toks.append(best)
                draft_probs.append(p1)
                prev = best
            else:
                q = mx.softmax(lg * inv_t, axis=-1)
                if top_p is not None and 0.0 < top_p < 1.0:
                    order = mx.argsort(-q)
                    qs = q[order]
                    cum_q = mx.cumsum(qs)
                    qs = mx.where((cum_q - qs) < top_p, qs, 0.0)
                    qs = qs / mx.maximum(mx.sum(qs), 1e-12)
                    qf = mx.zeros_like(q)
                    q = qf.at[order].add(qs)
                idx_s = mx.random.categorical(mx.log(mx.maximum(q, 1e-30)))
                tok_s = cand_ids[i, idx_s]
                draft_toks.append(tok_s)
                draft_probs.append(q[idx_s])
                draft_q_rows.append(q)
                prev = tok_s

        toks_arr = mx.stack(draft_toks)
        probs_arr = mx.stack(draft_probs)
        if draft_q_rows is not None:
            q_mat = mx.stack(draft_q_rows)
            mx.eval(toks_arr, probs_arr, cand_ids, q_mat)
            self.last_stochastic = (cand_ids, q_mat)
        else:
            mx.eval(toks_arr, probs_arr)
            self.last_stochastic = None

        toks_list = toks_arr.tolist()
        probs_list = probs_arr.tolist()
        if not adaptive:
            return toks_list, probs_list

        best_k = 1
        best_tps = 0.0
        cum = 1.0
        exp_acc = 1.0
        for k in range(1, len(toks_list) + 1):
            p_acc = probs_list[k - 1] if temperature <= 0.0 else min(0.95, probs_list[k - 1] ** 0.5)
            cum *= p_acc
            if min_cum_prob > 0.0 and cum < min_cum_prob and k >= 2:
                break
            exp_acc += cum
            tps = exp_acc / (step_base_ms + (1 + k) * step_per_tok_ms + draft_overhead_ms)
            if tps >= best_tps:
                best_tps = tps
                best_k = k
        return toks_list[:best_k], probs_list[:best_k]


def load_dflash2(
    target_model: Model,
    dflash2_dir: str | Path | None = None,
    *,
    quantize_bits: int | None = 8,
    verbose: bool = True,
) -> DFlash2Drafter:
    t0 = time.perf_counter()
    d_path = Path(dflash2_dir) if dflash2_dir is not None else find_local_dflash2_dir()
    if d_path is None or not (d_path / "model.safetensors").exists():
        raise FileNotFoundError(
            f"incoai/Inkling-2-Mini-DFlash2 not found locally (checked {d_path or DEFAULT_DFLASH2_GLOB})"
        )
    cfg = json.loads((d_path / "config.json").read_text(encoding="utf-8"))
    raw = mx.load(str(d_path / "model.safetensors"))

    unpadded_v = target_model.args.text.unpadded_vocab_size
    drafter = DFlash2Drafter(cfg, unpadded_vocab_size=unpadded_v)

    drafter.fc.weight = raw["fc.weight"]
    drafter.hidden_norm.weight = raw["hidden_norm.weight"]
    drafter.norm.weight = raw["norm.weight"]
    drafter.sel_hidden_proj.weight = raw["candidate_selector.hidden_projection.weight"]
    drafter.pred_codebook = raw["candidate_selector.predecessor_codebook"][:unpadded_v].astype(mx.bfloat16)
    drafter.succ_codebook = raw["candidate_selector.successor_codebook"][:unpadded_v].astype(mx.bfloat16)

    for l in range(drafter.num_layers):
        lay = drafter.layers[l]
        p = f"layers.{l}."
        lay.input_layernorm.weight = raw[p + "input_layernorm.weight"]
        lay.post_attention_layernorm.weight = raw[p + "post_attention_layernorm.weight"]
        lay.attn_conv_base = raw[p + "attention_conv.base_kernel"].astype(mx.bfloat16)
        lay.attn_conv_proj.weight = raw[p + "attention_conv.kernel_projection.weight"]
        lay.mlp_conv_base = raw[p + "mlp_conv.base_kernel"].astype(mx.bfloat16)
        lay.mlp_conv_proj.weight = raw[p + "mlp_conv.kernel_projection.weight"]
        lay.q_proj.weight = raw[p + "self_attn.q_proj.weight"]
        lay.k_proj.weight = raw[p + "self_attn.k_proj.weight"]
        lay.v_proj.weight = raw[p + "self_attn.v_proj.weight"]
        lay.o_proj.weight = raw[p + "self_attn.o_proj.weight"]
        lay.q_norm.weight = raw[p + "self_attn.q_norm.weight"]
        lay.k_norm.weight = raw[p + "self_attn.k_norm.weight"]
        lay.gate_proj.weight = raw[p + "mlp.gate_proj.weight"]
        lay.up_proj.weight = raw[p + "mlp.up_proj.weight"]
        lay.down_proj.weight = raw[p + "mlp.down_proj.weight"]
        lay.fuse_and_quantize(quantize_bits=quantize_bits, group_size=64)

    if quantize_bits:
        drafter.fc = nn.QuantizedLinear.from_linear(drafter.fc, group_size=64, bits=quantize_bits)

    del raw
    mx.eval(
        drafter.parameters(),
        drafter.pred_codebook,
        drafter.succ_codebook,
    )
    mx.clear_cache()

    if verbose:
        print(
            f"[inkling_lab] Loaded DFlash2 drafter (5L, Top-{drafter.selector_top_k}, q{quantize_bits or 16}) "
            f"in {time.perf_counter() - t0:.2f}s | active GPU mem = {mx.get_active_memory()/1e9:.2f} GB"
        )
    return drafter


class BatchedDFlash2Pool:
    """Pooled per-slot context KV for Batched DFlash2 Speculative Decoding (B = 2..20 lanes!).

    Drop-in equivalent of `BatchedDSparkPool`, using DFlash2's 5-layer bidirectional block drafter
    and Top-16 bilinear selector (8x less selector bandwidth than DSpark's Top-128 Markov head!).
    """

    def __init__(self, drafter: DFlash2Drafter, max_slots: int = 64, ctx_window: int = 512, slack: int = 8):
        self.drafter = drafter
        self.max_slots = max_slots
        self.ctx_window = ctx_window
        self.slack = slack
        self.W = ctx_window + slack
        self.n_layers = drafter.num_layers
        self.hkv = drafter.num_kv_heads
        self.head_dim = drafter.head_dim

        self.ctx_k: list[mx.array | None] = [None] * self.n_layers
        self.ctx_v: list[mx.array | None] = [None] * self.n_layers
        self.slot_ctx_len: list[int] = [0] * max_slots
        self._w_arange = mx.arange(self.W, dtype=mx.int32)[None, :]
        mx.eval(self._w_arange)

    def _ensure_alloc(self):
        if self.ctx_k[0] is not None:
            return
        for l in range(self.n_layers):
            self.ctx_k[l] = mx.zeros((self.max_slots, self.hkv, self.W, self.head_dim), dtype=mx.bfloat16)
            self.ctx_v[l] = mx.zeros((self.max_slots, self.hkv, self.W, self.head_dim), dtype=mx.bfloat16)
        mx.eval(self.ctx_k, self.ctx_v)

    def encode_prefix_tail(
        self, tail_taps_4: mx.array, tail_start_offset: int
    ) -> tuple[list[mx.array], list[mx.array], mx.array]:
        T = tail_taps_4.shape[1]
        if T > self.ctx_window:
            drop = T - self.ctx_window
            tail_taps_4 = tail_taps_4[:, drop:, :, :]
            tail_start_offset += drop
        ctx = self.drafter.project_taps(tail_taps_4)  # [1, T, D]
        pk_list, pv_list = [], []
        for layer in self.drafter.layers:
            k, v = layer.encode_ctx_kv(ctx, offset=tail_start_offset)
            pk_list.append(k)
            pv_list.append(v)
        dummy_last = tail_taps_4[0, -1].astype(mx.bfloat16)
        mx.eval(pk_list, pv_list, dummy_last)
        return pk_list, pv_list, dummy_last

    def seed_slots_from_prefix(
        self,
        slots: list[int],
        pk_list: list[mx.array],
        pv_list: list[mx.array],
        prefix_len: int,
        last_taps: mx.array,
    ):
        if not slots:
            return
        self._ensure_alloc()
        M = len(slots)
        T = pk_list[0].shape[2]
        W = self.W
        start_pos = prefix_len - T
        wps = [(start_pos + j) % W for j in range(T)]
        is_contig_slots = slots == list(range(M))
        is_contig_pos = T > 0 and wps[0] + T <= W and wps == list(range(wps[0], wps[0] + T))
        for l in range(self.n_layers):
            ks = mx.broadcast_to(pk_list[l], (M, self.hkv, T, self.head_dim))
            vs = mx.broadcast_to(pv_list[l], (M, self.hkv, T, self.head_dim))
            if is_contig_slots and is_contig_pos:
                p0 = wps[0]
                self.ctx_k[l][:M, :, p0 : p0 + T, :] = ks
                self.ctx_v[l][:M, :, p0 : p0 + T, :] = vs
            else:
                s_idx = mx.array(slots, dtype=mx.int32)[:, None, None]
                h_idx = mx.arange(self.hkv, dtype=mx.int32)[None, :, None]
                p_idx = mx.array(wps, dtype=mx.int32)[None, None, :]
                self.ctx_k[l][s_idx, h_idx, p_idx, :] = ks
                self.ctx_v[l][s_idx, h_idx, p_idx, :] = vs
        for s in slots:
            self.slot_ctx_len[s] = prefix_len

    def add_ctx_single_slot(self, slot: int, tail_taps_4: mx.array, total_len: int):
        self._ensure_alloc()
        T = tail_taps_4.shape[1]
        if T <= 0:
            return
        pk_list, pv_list, last_taps = self.encode_prefix_tail(tail_taps_4, total_len - T)
        self.seed_slots_from_prefix([slot], pk_list, pv_list, total_len, last_taps)

    def add_ctx_batched(self, slots: list[int], taps_4: mx.array, n_accepts: list[int]):
        self._ensure_alloc()
        B, L, _, _ = taps_4.shape
        W = self.W
        offsets = [self.slot_ctx_len[s] for s in slots]
        off_arr = mx.array(offsets, dtype=mx.int32)
        ctx = self.drafter.project_taps(taps_4)  # [B, L, D]

        write_starts = [o % W for o in offsets]
        any_wrap = any((ws + L) > W for ws in write_starts)
        is_contig = (not any_wrap) and len(set(write_starts)) == 1 and slots == list(range(B))
        if not is_contig:
            wps = [[(o + j) % W for j in range(L)] for o in offsets]
            s_idx = mx.array(slots, dtype=mx.int32)[:, None, None]
            h_idx = mx.arange(self.hkv, dtype=mx.int32)[None, :, None]
            p_idx = mx.array(wps, dtype=mx.int32)[:, None, :]

        for l, layer in enumerate(self.drafter.layers):
            k, v = layer.encode_ctx_kv(ctx, offset=off_arr)
            if is_contig:
                wp0 = write_starts[0]
                self.ctx_k[l][:B, :, wp0 : wp0 + L, :] = k
                self.ctx_v[l][:B, :, wp0 : wp0 + L, :] = v
            else:
                self.ctx_k[l][s_idx, h_idx, p_idx, :] = k
                self.ctx_v[l][s_idx, h_idx, p_idx, :] = v

        for s, a in zip(slots, n_accepts):
            self.slot_ctx_len[s] += a

    def draft_batched(
        self,
        slots: list[int],
        anchor_tokens: list[int],
        target_model: Model,
        *,
        n_draft: int = 7,
    ) -> list[list[int]]:
        self._ensure_alloc()
        B = len(slots)
        dr = self.drafter
        blk = dr.block_size
        n_draft = max(1, min(n_draft, blk - 1))

        tok_mat = mx.array([[a] + [dr.mask_token_id] * (blk - 1) for a in anchor_tokens], dtype=mx.int32)
        x = target_model.language_model.embed(tok_mat)  # [B, 8, D] with tok_norm!

        offsets = mx.array([self.slot_ctx_len[s] for s in slots], dtype=mx.int32)
        anchors = mx.array(anchor_tokens, dtype=mx.int32)
        is_contig = slots == list(range(B))
        s_idx = None if is_contig else mx.array(slots, dtype=mx.int32)

        k_list = [self.ctx_k[l][:B] if is_contig else mx.take(self.ctx_k[l], s_idx, axis=0) for l in range(self.n_layers)]
        v_list = [self.ctx_v[l][:B] if is_contig else mx.take(self.ctx_v[l], s_idx, axis=0) for l in range(self.n_layers)]

        # Vectorized GPU mask construction (eliminates 10,000+ Python bool loop every step, zero mx.compile recompile stalls!)
        W = self.W
        cl = offsets[:, None]
        short_mask = self._w_arange < cl
        full_mask = ((self._w_arange - (cl % W) + W) % W) >= self.slack
        mask = mx.concatenate([mx.where(cl < self.ctx_window, short_mask, full_mask), mx.ones((B, blk), dtype=mx.bool_)], axis=1)[:, None, None, :]
        for l, layer in enumerate(dr.layers):
            x = layer.forward_block(x, k_list[l], v_list[l], offset=offsets, mask=mask)
        hidden_pred = dr.norm(x)[:, 1 : 1 + n_draft, :]
        base_logits = target_model.lm_head(hidden_pred)[..., : dr.unpadded_vocab_size].astype(mx.float32)
        if not dr.softcap_after and dr.softcap > 0.0:
            base_logits = mx.tanh(base_logits / dr.softcap) * dr.softcap
        K = dr.selector_top_k
        cand_ids = mx.argpartition(-base_logits, kth=K - 1, axis=-1)[..., :K]
        unary = mx.take_along_axis(base_logits, cand_ids, axis=-1)
        gate = dr.sel_hidden_proj(hidden_pred).astype(mx.float32)
        succ_all = mx.take(dr.succ_codebook, cand_ids, axis=0).astype(mx.float32)
        prev = anchors
        b_idx = mx.arange(B, dtype=mx.int32)
        draft_cols = []
        for i in range(n_draft):
            pred_v = dr.pred_codebook[prev].astype(mx.float32)
            cond = pred_v * gate[:, i, :]
            delta = (succ_all[:, i, :, :] @ cond[:, :, None]).squeeze(-1)
            lg = unary[:, i, :] + delta
            if dr.softcap_after and dr.softcap > 0.0:
                lg = mx.tanh(lg / dr.softcap) * dr.softcap
            i0 = mx.argmax(lg, axis=-1)
            best = cand_ids[b_idx, i, i0]
            draft_cols.append(best)
            prev = best
        draft_mat = mx.stack(draft_cols, axis=1)
        mx.eval(draft_mat)
        return draft_mat.tolist()
