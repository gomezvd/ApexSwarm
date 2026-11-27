"""Inkling-2-Mini looped transformer model with quantized KV cache, exact rollback, and loop probes."""

from __future__ import annotations

from typing import Any

import mlx.core as mx
from mlx import nn
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache

from .config import ModelArgs, TextArgs
from .kv_cache import HadamardQuantKVCache, QuantRotatingKVCache, SinkWindowQuantKVCache
from .layers import (
    BlockAttentionResidual,
    DecoderLayer,
    FullDecoderLayer,
    MessageInput,
    SlidingDecoderLayer,
    unweighted_rms_norm,
)


class TextModel(nn.Module):
    def __init__(self, args: TextArgs, *, layer_quant_modes: dict[int, str] | None = None):
        super().__init__()
        self.args = args
        layer_quant_modes = layer_quant_modes or {}
        self.embed_tokens = nn.Embedding(args.vocab_size, args.hidden_size)
        self.embed_norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        self.layers = [
            (
                SlidingDecoderLayer(args, i, quant_mode=layer_quant_modes.get(i, "nvfp4"))
                if i in args.local_layer_ids
                else FullDecoderLayer(args, i, quant_mode=layer_quant_modes.get(i, "nvfp4"))
            )
            for i in range(args.num_hidden_layers)
        ]
        self.final_input = BlockAttentionResidual(args.hidden_size)
        self.norm = nn.RMSNorm(args.hidden_size, eps=args.rms_norm_eps)
        if args.loop_config is not None:
            self.message_input = MessageInput(args.hidden_size, len(args.loop_core))

    def embed(self, inputs: mx.array) -> mx.array:
        return self.embed_norm(self.embed_tokens(inputs))

    @property
    def layer_visits(self) -> list[DecoderLayer]:
        return self.layer_visits_for(self.args.num_passes)

    def layer_visits_for(self, num_passes: int) -> list[DecoderLayer]:
        if self.args.loop_config is None:
            return self.layers
        core = self.args.loop_core
        return (
            self.layers[: core.start]
            + self.layers[core.start : core.stop] * num_passes
            + self.layers[core.stop :]
        )

    def _run_coda_and_norm(
        self,
        hidden_states: mx.array,
        block_states: mx.array,
        coda_caches: list[Any],
        conv_mask: mx.array | None,
        *,
        probe: dict | None = None,
        visit_offset: int = 0,
        tap_indices: set[int] | None = None,
        taps: dict[int, mx.array] | None = None,
        record_conv_windows: list | None = None,
        top_k: int | None = None,
    ) -> mx.array:
        core = self.args.loop_core
        dtype = hidden_states.dtype
        for j, layer in enumerate(self.layers[core.stop :]):
            visit_idx = visit_offset + j
            hidden_states, block_states = layer(
                hidden_states,
                block_states,
                cache=coda_caches[j],
                conv_mask=conv_mask,
                probe=probe,
                probe_key=f"coda_L{layer.layer_idx}" if probe is not None else None,
                record_conv_windows=record_conv_windows,
                top_k=top_k,
            )
            if tap_indices and visit_idx in tap_indices and taps is not None:
                taps[visit_idx] = hidden_states
        normed_states = unweighted_rms_norm(hidden_states.astype(mx.float32))
        hidden_states = self.final_input(block_states, normed_states)[..., 0, :]
        hidden_states = self.norm(hidden_states).astype(dtype)
        final_visit = visit_offset + len(self.layers[core.stop :])
        if tap_indices and final_visit in tap_indices and taps is not None:
            taps[final_visit] = hidden_states
        return hidden_states

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        *,
        num_passes: int | None = None,
        probe: dict | None = None,
        tap_indices: set[int] | None = None,
        taps: dict[int, mx.array] | None = None,
        bank_extrap_alpha: float = 0.0,
        record_conv_windows: list | None = None,
        k_schedule: tuple[int, int, int, int, int] | None = None,
    ) -> mx.array:
        if input_embeddings is None:
            input_embeddings = self.embed(inputs)
        hidden_states = input_embeddings
        n_passes = self.args.num_passes if num_passes is None else num_passes
        visits = self.layer_visits_for(n_passes)
        if cache is None:
            cache = [None] * len(visits)
        conv_mask = None
        if cache[0] is not None:
            conv_mask = cache[0][1].make_mask(hidden_states.shape[1])

        core = self.args.loop_core
        c_idx = 0
        block_states = None
        k_pre = k_schedule[0] if k_schedule is not None else None
        k_passes = k_schedule[1:4] if k_schedule is not None else (None, None, None)
        k_coda = k_schedule[4] if k_schedule is not None else None

        # Prelude: layers[0 : core.start] (visits 0..5)
        for layer in self.layers[: core.start]:
            hidden_states, block_states = layer(
                hidden_states,
                block_states,
                cache=cache[c_idx],
                conv_mask=conv_mask,
                probe=probe,
                probe_key=f"pre_L{layer.layer_idx}" if probe is not None else None,
                record_conv_windows=record_conv_windows,
                top_k=k_pre,
            )
            if tap_indices and c_idx in tap_indices and taps is not None:
                taps[c_idx] = hidden_states
            c_idx += 1

        prelude = (hidden_states, block_states)
        prev_bank = None

        # Looped core: layers[core.start : core.stop] x n_passes
        for loop_pass in range(n_passes):
            bank = None
            if loop_pass > 0:
                curr_bank = (
                    block_states[prelude[1].shape[0] + 1 :],
                    unweighted_rms_norm(hidden_states.astype(mx.float32)),
                )
                if bank_extrap_alpha != 0.0 and prev_bank is not None and loop_pass == n_passes - 1:
                    bank = (
                        curr_bank[0] + bank_extrap_alpha * (curr_bank[0] - prev_bank[0]),
                        curr_bank[1] + bank_extrap_alpha * (curr_bank[1] - prev_bank[1]),
                    )
                else:
                    bank = curr_bank
                prev_bank = curr_bank
                hidden_states, block_states = prelude

            kp = k_passes[min(loop_pass, len(k_passes) - 1)]
            for i, layer in enumerate(self.layers[core.start : core.stop]):
                messages = None if bank is None else self.message_input(bank, i)
                slot = cache[c_idx] if c_idx < len(cache) - (len(self.layers) - core.stop) else None
                hidden_states, block_states = layer(
                    hidden_states,
                    block_states,
                    cache=slot,
                    conv_mask=conv_mask,
                    messages=messages,
                    probe=probe,
                    probe_key=f"p{loop_pass}_L{layer.layer_idx}" if probe is not None else None,
                    record_conv_windows=record_conv_windows,
                    top_k=kp,
                )
                if tap_indices and c_idx in tap_indices and taps is not None:
                    taps[c_idx] = hidden_states
                c_idx += 1

            if probe is not None:
                probe.setdefault("pass_hidden", []).append(hidden_states)
                probe.setdefault("pass_blocks", []).append(block_states)

        coda_len = len(self.layers) - core.stop
        coda_caches = cache[-coda_len:]
        return self._run_coda_and_norm(
            hidden_states,
            block_states,
            coda_caches,
            conv_mask,
            probe=probe,
            visit_offset=c_idx,
            tap_indices=tap_indices,
            taps=taps,
            record_conv_windows=record_conv_windows,
            top_k=k_coda,
        )


def rollback_inkling_cache(
    cache: list[CacheList],
    conv_windows: list[tuple[Any, ...]],
    n_reject: int,
    chunk_len: int,
) -> None:
    if n_reject <= 0:
        return
    n_accept = chunk_len - n_reject
    for v_idx, c_pair in enumerate(cache):
        kv_c, conv_c = c_pair[0], c_pair[1]
        kv_c.trim(n_reject)
        wins = conv_windows[v_idx]
        for i in range(4):
            w = wins[i]
            if isinstance(w, tuple):
                w = mx.concatenate([w[0], w[1]], axis=1)
            conv_c[i] = w[:, n_accept : n_accept + 3, :]


class Model(nn.Module):
    def __init__(self, args: ModelArgs, *, layer_quant_modes: dict[int, str] | None = None):
        super().__init__()
        self.args = args
        self.model_type = args.model_type
        self.language_model = TextModel(args.text, layer_quant_modes=layer_quant_modes)
        self.lm_head = nn.Linear(args.text.hidden_size, args.text.vocab_size, bias=False)

    def project_logits(self, hidden_states: mx.array) -> mx.array:
        logits = self.lm_head(hidden_states)
        text = self.args.text
        softcap = text.final_logit_softcapping
        logits = logits.astype(mx.float32)
        logits = mx.tanh(logits / softcap) * softcap
        return logits[..., : text.unpadded_vocab_size]

    def __call__(
        self,
        inputs: mx.array,
        cache: list[Any] | None = None,
        input_embeddings: mx.array | None = None,
        *,
        num_passes: int | None = None,
        probe: dict | None = None,
        tap_indices: set[int] | None = None,
        taps: dict[int, mx.array] | None = None,
        bank_extrap_alpha: float = 0.0,
        record_conv_windows: list | None = None,
        k_schedule: tuple[int, int, int, int, int] | None = None,
        return_logits: bool = True,
        last_token_only: bool = False,
    ) -> mx.array | None:
        hidden_states = self.language_model(
            inputs,
            cache=cache,
            input_embeddings=input_embeddings,
            num_passes=num_passes,
            probe=probe,
            tap_indices=tap_indices,
            taps=taps,
            bank_extrap_alpha=bank_extrap_alpha,
            record_conv_windows=record_conv_windows,
            k_schedule=k_schedule,
        )
        if not return_logits:
            return None
        if last_token_only:
            hidden_states = hidden_states[:, -1:, :]
        return self.project_logits(hidden_states)

    def make_cache(
        self,
        num_passes: int | None = None,
        *,
        kv_mode: str = "bf16",
        sliding_kv_mode: str = "bf16",
        early_pass_window: int = 4096,
    ) -> list[CacheList]:
        """kv_mode (global layers 5, 11x3, 17x3, 23):
          - 'bf16': standard KVCache
          - 'q8': int8 K + int8 V global KV (1.88x smaller)
          - 'k8v4': int8 K + Hadamard int4 V global KV (2.46x smaller, KL ~0.0017)
          - 'tiered': p0/p1=k4v4H, pre/p2/coda=k8v4H (2.91x smaller, KL ~0.0026)
          - 'tiered_sparse': p0/p1=Sink(64)+Window(4096) k4v4H, pre/p2/coda=full k8v4H (4.5x-4.8x smaller at 32K-128K!)
          - 'k4v4': Hadamard int4 K + int4 V global KV (3.56x smaller)
        sliding_kv_mode (40 sliding visits, window=1024):
          - 'bf16': standard RotatingKVCache (168 MB/lane -> 10.74 GB at B=64)
          - 'k8v4': QuantRotatingKVCache k8v4H (69 MB/lane -> 4.42 GB at B=64, -6.32 GB!)
          - 'k4v4': QuantRotatingKVCache k4v4H (49 MB/lane -> 3.15 GB at B=64, -7.59 GB!)
        """
        window = self.args.text.sliding_window_size
        n_passes = self.args.text.num_passes if num_passes is None else num_passes
        visits = self.language_model.layer_visits_for(n_passes)
        core = self.args.text.loop_core
        core_len = len(core)
        caches = []
        for v_idx, layer in enumerate(visits):
            if isinstance(layer, SlidingDecoderLayer):
                if sliding_kv_mode == "bf16":
                    kv = RotatingKVCache(max_size=window)
                elif sliding_kv_mode == "k8v4":
                    kv = QuantRotatingKVCache(max_size=window, k_bits=8, v_bits=4, rotate_k=False, rotate_v=True)
                elif sliding_kv_mode == "k4v4":
                    kv = QuantRotatingKVCache(max_size=window, k_bits=4, v_bits=4, rotate_k=True, rotate_v=True)
                else:
                    raise ValueError(f"Unknown sliding_kv_mode: {sliding_kv_mode}")
            else:
                if kv_mode == "bf16":
                    kv = KVCache()
                elif kv_mode == "q8":
                    kv = HadamardQuantKVCache(8, 8, rotate_k=False, rotate_v=False)
                elif kv_mode == "k8v4":
                    kv = HadamardQuantKVCache(8, 4, rotate_k=False, rotate_v=True)
                elif kv_mode == "k4v4":
                    kv = HadamardQuantKVCache(4, 4, rotate_k=True, rotate_v=True)
                elif kv_mode == "tiered":
                    in_early_pass = core.start <= v_idx < core.start + (n_passes - 1) * core_len
                    if in_early_pass:
                        kv = HadamardQuantKVCache(4, 4, rotate_k=True, rotate_v=True)
                    else:
                        kv = HadamardQuantKVCache(8, 4, rotate_k=False, rotate_v=True)
                elif kv_mode == "tiered_sparse":
                    in_early_pass = core.start <= v_idx < core.start + (n_passes - 1) * core_len
                    if in_early_pass:
                        kv = SinkWindowQuantKVCache(window=early_pass_window, sink_keep=64, k_bits=4, v_bits=4, rotate_k=True, rotate_v=True)
                    else:
                        kv = HadamardQuantKVCache(8, 4, rotate_k=False, rotate_v=True)
                else:
                    raise ValueError(f"Unknown kv_mode: {kv_mode}")
            caches.append(CacheList(kv, ArraysCache(4)))
        return caches
