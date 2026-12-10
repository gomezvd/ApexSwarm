"""Inkling-2-Mini looped transformer model with quantized KV cache, exact rollback, and loop probes."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import mlx.core as mx
from mlx import nn
from mlx_lm.models.cache import ArraysCache, CacheList, KVCache, RotatingKVCache

from .config import ModelArgs, TextArgs
from .loopcd import LoopCDConfig, compute_loopcd_logits
from .kv_cache import (
    ConvexHierarchicalKVCache,
    HadamardQuantKVCache,
    QuantRotatingKVCache,
    SinkWindowQuantKVCache,
)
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
        expert_bias_masks: dict[str | int, mx.array] | None = None,
    ) -> mx.array:
        core = self.args.loop_core
        dtype = hidden_states.dtype
        for j, layer in enumerate(self.layers[core.stop :]):
            visit_idx = visit_offset + j
            v_key = f"coda_L{layer.layer_idx}"
            b_ovr = None
            if expert_bias_masks is not None:
                b_ovr = expert_bias_masks.get(v_key, expert_bias_masks.get(layer.layer_idx))
            hidden_states, block_states = layer(
                hidden_states,
                block_states,
                cache=coda_caches[j],
                conv_mask=conv_mask,
                probe=probe,
                probe_key=v_key if probe is not None else None,
                record_conv_windows=record_conv_windows,
                top_k=top_k,
                bias_override=b_ovr,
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
        expert_bias_masks: dict[str | int, mx.array] | None = None,
        capture_amateur_pass: int | None = None,
    ) -> mx.array | tuple[mx.array, tuple[mx.array, mx.array] | None]:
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
            v_key = f"pre_L{layer.layer_idx}"
            b_ovr = None
            if expert_bias_masks is not None:
                b_ovr = expert_bias_masks.get(v_key, expert_bias_masks.get(layer.layer_idx))
            hidden_states, block_states = layer(
                hidden_states,
                block_states,
                cache=cache[c_idx],
                conv_mask=conv_mask,
                probe=probe,
                probe_key=v_key if probe is not None else None,
                record_conv_windows=record_conv_windows,
                top_k=k_pre,
                bias_override=b_ovr,
            )
            if tap_indices and c_idx in tap_indices and taps is not None:
                taps[c_idx] = hidden_states
            c_idx += 1

        prelude = (hidden_states, block_states)
        prev_bank = None
        amateur_core: tuple[mx.array, mx.array] | None = None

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
                v_key = f"p{loop_pass}_L{layer.layer_idx}"
                b_ovr = None
                if expert_bias_masks is not None:
                    b_ovr = expert_bias_masks.get(v_key, expert_bias_masks.get(layer.layer_idx))
                hidden_states, block_states = layer(
                    hidden_states,
                    block_states,
                    cache=slot,
                    conv_mask=conv_mask,
                    messages=messages,
                    probe=probe,
                    probe_key=v_key if probe is not None else None,
                    record_conv_windows=record_conv_windows,
                    top_k=kp,
                    bias_override=b_ovr,
                )
                if tap_indices and c_idx in tap_indices and taps is not None:
                    taps[c_idx] = hidden_states
                c_idx += 1

            if capture_amateur_pass is not None and loop_pass == capture_amateur_pass and loop_pass < n_passes - 1:
                amateur_core = (hidden_states, block_states)

            if probe is not None:
                probe.setdefault("pass_hidden", []).append(hidden_states)
                probe.setdefault("pass_blocks", []).append(block_states)

        coda_len = len(self.layers) - core.stop
        coda_caches = cache[-coda_len:]
        final_h = self._run_coda_and_norm(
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
            expert_bias_masks=expert_bias_masks,
        )
        if capture_amateur_pass is not None:
            return final_h, amateur_core
        return final_h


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
        moe_top_k: int | None = None,
        expert_bias_masks: dict[str | int, mx.array] | None = None,
        loop_cd: LoopCDConfig | None = None,
        loop_cd_policies: Sequence[tuple[bool, float]] | None = None,
        return_logits: bool = True,
        last_token_only: bool = False,
    ) -> mx.array | None:
        eff_k_sched = k_schedule
        if eff_k_sched is None and moe_top_k is not None:
            k_val = max(1, min(int(moe_top_k), self.args.text.n_routed_experts))
            eff_k_sched = (k_val, k_val, k_val, k_val, k_val)

        n_passes = self.args.text.num_passes if num_passes is None else num_passes
        cd_active = (
            return_logits
            and loop_cd is not None
            and loop_cd.is_active
            and n_passes >= 2
            and (
                loop_cd_policies is None
                or any(allow and sc > 0.0 for allow, sc in loop_cd_policies)
            )
        )
        if not cd_active:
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
                k_schedule=eff_k_sched,
                expert_bias_masks=expert_bias_masks,
            )
            if not return_logits:
                return None
            if last_token_only:
                hidden_states = hidden_states[:, -1:, :]
            return self.project_logits(hidden_states)

        am_pass = max(0, min(loop_cd.amateur_pass, n_passes - 2))
        out_pair = self.language_model(
            inputs,
            cache=cache,
            input_embeddings=input_embeddings,
            num_passes=num_passes,
            probe=probe,
            tap_indices=tap_indices,
            taps=taps,
            bank_extrap_alpha=bank_extrap_alpha,
            record_conv_windows=record_conv_windows,
            k_schedule=eff_k_sched,
            expert_bias_masks=expert_bias_masks,
            capture_amateur_pass=am_pass,
        )
        hidden_states, amateur_core = out_pair  # type: ignore[misc]
        if amateur_core is None:
            if last_token_only:
                hidden_states = hidden_states[:, -1:, :]
            return self.project_logits(hidden_states)

        am_h, am_blocks = amateur_core
        am_normed = unweighted_rms_norm(am_h.astype(mx.float32))
        am_out = self.language_model.final_input(am_blocks, am_normed)[..., 0, :]
        h_amateur = self.language_model.norm(am_out).astype(hidden_states.dtype)

        if last_token_only:
            hidden_states = hidden_states[:, -1:, :]
            h_amateur = h_amateur[:, -1:, :]
            if loop_cd_policies is not None and len(loop_cd_policies) > 1:
                loop_cd_policies = [loop_cd_policies[-1]]

        # Single-read fused lm_head projection (zero extra 926 MB DRAM read!)
        L_seq = hidden_states.shape[1]
        both_logits = self.project_logits(mx.concatenate([hidden_states, h_amateur], axis=1))
        z_final = both_logits[:, :L_seq, :]
        z_amateur = both_logits[:, L_seq:, :]
        return compute_loopcd_logits(z_final, z_amateur, loop_cd, policies=loop_cd_policies)

    def set_moespec_budget(self, budget: int) -> int:
        """Set verification-time MoE-Spec expert budget across all routed MoE layers (0 disables)."""
        b = max(0, int(budget))
        for layer in self.language_model.layers:
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "moespec_budget"):
                layer.mlp.moespec_budget = b
        return b

    def get_moespec_budget(self) -> int:
        for layer in self.language_model.layers:
            if hasattr(layer, "mlp") and hasattr(layer.mlp, "moespec_budget"):
                return int(layer.mlp.moespec_budget)
        return 0

    def prune_experts_physical(self, keep_map: dict[int | str, list[int]]) -> dict[int, int]:
        """Physically slice routed experts per layer along axis 0 (e.g. 128 -> 64 saves ~7.3 GiB)."""
        kept: dict[int, int] = {}
        for i, layer in enumerate(self.language_model.layers):
            inds = keep_map.get(i) or keep_map.get(str(i))
            if inds is not None:
                kept[i] = layer.prune_physical(inds)
        if self.language_model.layers:
            self.args.text.n_routed_experts = min(
                layer.mlp.gate.weight.shape[0] for layer in self.language_model.layers
            )
        mx.eval(self.parameters())
        mx.clear_cache()
        return kept

    def prefill_kva(
        self,
        prompt_ids: Sequence[int],
        caches: list[Any],
        *,
        mode: str = "coda_slide_skip",
        chunk_size: int = 512,
        exact_suffix: int = 512,
        min_prompt: int = 4096,
        has_images: bool = False,
        tokenizer: Any | None = None,
        query_text: str | None = None,
    ):
        """Opt-in KVA Split Prefill (`coda_slide_skip` passes ParityGate ε_A with KL < 0.01 & 100% top-1)."""
        from .kva_prefill import prefill_inkling_kva

        return prefill_inkling_kva(
            self,
            prompt_ids,
            caches,
            mode=mode,  # type: ignore[arg-type]
            chunk_size=chunk_size,
            exact_suffix=exact_suffix,
            min_prompt=min_prompt,
            has_images=has_images,
            tokenizer=tokenizer,
            query_text=query_text,
        )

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
                elif kv_mode == "convex":
                    kv = ConvexHierarchicalKVCache(
                        sink_tokens=64,
                        recent_window=512,
                        block_size=32,
                        parent_group_size=16,
                        rope_mode="nope",
                        backing_store="k8v4",
                    )
                elif kv_mode == "tiered_convex":
                    in_early_pass = core.start <= v_idx < core.start + (n_passes - 1) * core_len
                    if in_early_pass:
                        kv = ConvexHierarchicalKVCache(
                            sink_tokens=64,
                            recent_window=512,
                            block_size=32,
                            parent_group_size=16,
                            rope_mode="nope",
                            backing_store="k8v4",
                        )
                    else:
                        kv = HadamardQuantKVCache(8, 4, rotate_k=False, rotate_v=True)
                else:
                    raise ValueError(f"Unknown kv_mode: {kv_mode}")
            caches.append(CacheList(kv, ArraysCache(4)))
        return caches
