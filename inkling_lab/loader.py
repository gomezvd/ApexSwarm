"""Fast checkpoint loader for Inkling-2-Mini NVFP4+MXFP8 with surgical quantization & layer fusion."""

from __future__ import annotations

import json
from pathlib import Path
import re
import time
from typing import Any

import mlx.core as mx
from mlx import nn
from transformers import AutoTokenizer

from .config import ModelArgs
from .model import Model

DEFAULT_MODEL_DIR = str(Path.home() / ".cache/kapitsa/models/inkling-2-mini-nvfp4")

_RENAMES = [
    (r"^model\.llm\.unembed\.", "lm_head."),
    (r"^model\.llm\.embed\.", "language_model.embed_tokens."),
    (r"^model\.llm\.", "language_model."),
    (r"\.attn_res\.mlp_queries\.(\d+)$", r".layers.\1.mlp_input.query"),
    (r"\.attn_res\.output_query$", ".final_input.query"),
    (r"\.attn\.wq_du\.", ".self_attn.q_proj."),
    (r"\.attn\.wk_dv\.", ".self_attn.k_proj."),
    (r"\.attn\.wv_dv\.", ".self_attn.v_proj."),
    (r"\.attn\.wr_du\.", ".self_attn.r_proj."),
    (r"\.attn\.wo_ud\.", ".self_attn.o_proj."),
    (r"\.attn\.gate_attn\.", ".self_attn.gate_proj."),
    (r"\.attn\.attn_sink_proj\.", ".self_attn.sink_proj."),
    (r"\.controllers\.attn\.", ".q_message_gate."),
    (r"\.controllers\.(k|v|mlp)\.", r".\1_message_gate."),
    (r"_message_gate\.down_weight$", "_message_gate.down_proj.weight"),
    (r"_message_gate\.forget_weight$", "_message_gate.forget_gate_proj.weight"),
    (r"_message_gate\.gain_weight$", "_message_gate.message_gate_proj.weight"),
    (r"\.attn\.", ".self_attn."),
    (r"\.attn_sconv\.", ".post_attention_convolution."),
    (r"\.mlp_sconv\.", ".post_mlp_convolution."),
    (r"sconv\.weight$", "sconv.conv1d.weight"),
    (r"convolution\.weight$", "convolution.conv1d.weight"),
    (r"sconv\.static_w$", "sconv.static_weight"),
    (r"sconv\.weight_proj$", "sconv.weight_proj.weight"),
    (r"\.mlp_norm\.", ".post_attention_layernorm."),
    (r"\.attn_norm\.", ".input_layernorm."),
    (r"\.(q|k|v)_input_norm\.", r".\1_input_layernorm."),
    (r"\.mlp\.gate\.bias$", ".mlp.gate.e_score_correction_bias"),
]


def _rename(key: str) -> str:
    if m := re.match(r"model\.llm\.attn_res\.attn_queries\.(\d+)$", key):
        layer = int(m.group(1)) + 1
        return f"language_model.layers.{layer}.attention_input.query"
    for pattern, replacement in _RENAMES:
        key = re.sub(pattern, replacement, key)
    return key


def load_inkling(
    model_dir: str | Path = DEFAULT_MODEL_DIR,
    *,
    quantize_dense_bits: int | None = None,
    quantize_dense_group_size: int = 64,
    quantize_lm_head_bits: int | None = None,
    quantize_embed_bits: int | None = None,
    quantize_mxfp8_bits: int | None = None,
    fuse: bool = False,
    verbose: bool = True,
) -> tuple[Model, Any]:
    t0 = time.perf_counter()
    if mx.metal.is_available():
        mx.set_wired_limit(mx.device_info()["max_recommended_working_set_size"])
    model_dir = Path(model_dir)
    config_dict = json.loads((model_dir / "config.json").read_text())
    args = ModelArgs.from_dict(config_dict)

    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        weight_files = sorted(set(json.loads(index_path.read_text())["weight_map"].values()))
    else:
        weight_files = sorted(p.name for p in model_dir.glob("*.safetensors") if p.name != "mtp.safetensors")

    raw_weights: dict[str, mx.array] = {}
    for wf in weight_files:
        raw_weights.update(mx.load(str(model_dir / wf)))

    layer_quant_modes: dict[int, str] = {}
    for i in range(args.text.num_hidden_layers):
        if f"model.llm.layers.{i}.mlp.experts.w13_weight_amax" in raw_weights:
            layer_quant_modes[i] = "nvfp4"
        else:
            layer_quant_modes[i] = "mxfp8"

    model = Model(args, layer_quant_modes=layer_quant_modes)

    experts_re = re.compile(r"^(.+\.mlp\.experts)\.(w13|w2)_weight(\w*)$")
    amax: dict[str, mx.array] = {}
    denom: dict[str, mx.array] = {}
    message_queries: dict[str, mx.array] = {}
    sanitized: dict[str, mx.array] = {}

    for k, v in raw_weights.items():
        if k.startswith("model.visual."):
            continue
        if k.startswith("model.llm."):
            k = _rename(k)
            if k.endswith("conv1d.weight"):
                v = v.swapaxes(1, 2)
        if k.endswith(("cross_pass_queries", "cross_pass_kv_queries")):
            message_queries["kv" if "_kv_" in k else "q"] = v
            continue
        if k.endswith(
            (
                ".mlp.gate.weight",
                ".forget_gate_proj.weight",
                ".message_gate_proj.weight",
            )
        ):
            v = v.astype(mx.float32)
        elif m := experts_re.match(k):
            prefix, which, suffix = m.groups()
            name = f"{prefix}.{'gate_up_proj' if which == 'w13' else 'down_proj'}"
            if suffix == "_amax":
                amax[name] = v
            elif suffix == "_outer_scale_denominator":
                denom[name] = v
            elif suffix == "_scale":
                sanitized[f"{name}.scales"] = v
            else:
                sanitized[f"{name}.weight"] = v.view(mx.uint32)
            continue
        sanitized[k] = v

    if message_queries:
        dims = message_queries["q"].shape[-1]
        q = message_queries["q"].reshape(-1, 2, dims)
        kv = message_queries["kv"].reshape(-1, 2, dims)
        sanitized["language_model.message_input.query"] = mx.concatenate(
            [q[:, :1], kv, q[:, 1:]], axis=1
        )

    for name in amax.keys() & denom.keys():
        sanitized[f"{name}.expert_scale"] = (
            amax[name].astype(mx.float32) / denom[name].astype(mx.float32)
        )

    del raw_weights
    model.load_weights(list(sanitized.items()), strict=False)
    del sanitized

    # Optional surgical compression of L20-23 MXFP8 experts -> affine 5-bit/4-bit (saves 1.4-1.9 GB, KL ~0.0001)
    if quantize_mxfp8_bits is not None:
        for i, qm in layer_quant_modes.items():
            if qm != "mxfp8":
                continue
            ex = model.language_model.layers[i].mlp.experts
            for proj in (ex.gate_up_proj, ex.down_proj):
                deq = mx.dequantize(proj.weight, proj.scales, group_size=32, bits=8, mode="mxfp8", dtype=mx.bfloat16)
                wq, sc, bi = mx.quantize(deq, group_size=64, bits=quantize_mxfp8_bits, mode="affine")
                proj.weight, proj.scales, proj.biases = wq, sc, bi
                proj.mode, proj.group_size, proj.bits = "affine", 64, quantize_mxfp8_bits

    # Optional surgical quantization of dense projections / lm_head / embed
    if quantize_dense_bits or quantize_lm_head_bits or quantize_embed_bits:
        def _qpred(path: str, module: nn.Module):
            if not isinstance(module, (nn.Linear, nn.Embedding)):
                return False
            if "_message_gate" in path or "weight_proj" in path or "sink_proj" in path:
                return False
            if path == "lm_head":
                if quantize_lm_head_bits:
                    return {"group_size": quantize_dense_group_size, "bits": quantize_lm_head_bits}
                return False
            if path == "language_model.embed_tokens":
                if quantize_embed_bits:
                    return {"group_size": quantize_dense_group_size, "bits": quantize_embed_bits}
                return False
            if quantize_dense_bits and ".self_attn." in path and any(
                path.endswith(s) for s in ("q_proj", "k_proj", "v_proj", "r_proj", "o_proj", "gate_proj")
            ):
                return {"group_size": quantize_dense_group_size, "bits": quantize_dense_bits}
            return False

        nn.quantize(model, class_predicate=_qpred)

    # Optional layer fusion: batched BF16 MessageGates + fused QKVRG + fast 4-tap conv
    if fuse:
        for layer in model.language_model.layers:
            layer.prepare_fast(quant_dense_bits=quantize_dense_bits, group_size=quantize_dense_group_size)
            # Drop unfused copies to save memory!
            attn = layer.self_attn
            if attn._qkvrg_proj is not None:
                del attn.q_proj, attn.r_proj, attn.gate_proj
            elif attn._qrg_proj is not None:
                del attn.q_proj, attn.r_proj, attn.gate_proj
            if layer._qkv_mg_wd is not None:
                del layer.q_message_gate, layer.k_message_gate, layer.v_message_gate, layer.mlp_message_gate

    mx.eval(model.parameters())
    mx.clear_cache()

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir))
    if verbose:
        active_gb = mx.get_active_memory() / 1e9
        print(
            f"[inkling_lab] Loaded Inkling-2-Mini in {time.perf_counter() - t0:.2f}s | "
            f"active GPU mem = {active_gb:.2f} GB | fuse={fuse} | "
            f"dense={quantize_dense_bits or 'bf16'} head={quantize_lm_head_bits or 'bf16'} mxfp8->{quantize_mxfp8_bits or 'mxfp8'}"
        )
    return model, tokenizer


def save_expert_adapter(
    model: Model,
    out_path: str | Path,
    keep_map: dict[int, list[int]],
    *,
    metadata: dict[str, str] | None = None,
) -> Path:
    """Save physically pruned MoE keep-indices + KL-healed router weights/biases (~13.5 MB)."""
    dst = Path(out_path)
    if dst.suffix != ".safetensors":
        dst.mkdir(parents=True, exist_ok=True)
        sf_file = dst / "router_code_m64.safetensors"
    else:
        dst.parent.mkdir(parents=True, exist_ok=True)
        sf_file = dst

    tensors: dict[str, mx.array] = {}
    for i, layer in enumerate(model.language_model.layers):
        inds = keep_map.get(i)
        if inds is not None:
            tensors[f"layers.{i}.keep_indices"] = mx.array([int(x) for x in inds], dtype=mx.int32)
        tensors[f"layers.{i}.gate.weight"] = layer.mlp.gate.weight.astype(mx.float32)
        tensors[f"layers.{i}.gate.e_score_correction_bias"] = (
            layer.mlp.gate.e_score_correction_bias.astype(mx.float32)
        )
    mx.save_safetensors(str(sf_file), tensors, metadata=metadata or {"format": "inkling_moe_router_adapter_v1"})
    return sf_file


def apply_expert_adapter(
    model: Model,
    adapter_path: str | Path,
    *,
    verbose: bool = True,
) -> dict[str, Any]:
    """Apply physical MoE expert compaction + KL-healed router weights/biases in place."""
    t0 = time.perf_counter()
    p = Path(adapter_path).expanduser()
    if p.is_dir():
        cand = p / "router_code_m64.safetensors"
        if not cand.is_file():
            sfs = sorted(p.glob("*.safetensors"))
            if not sfs:
                raise FileNotFoundError(f"No .safetensors adapter found in {p}")
            cand = sfs[0]
        sf_file = cand
    else:
        if not p.is_file():
            raise FileNotFoundError(f"Expert adapter file not found: {p}")
        sf_file = p

    before_gb = mx.get_active_memory() / 1e9
    tensors = mx.load(str(sf_file))
    keep_map: dict[int, list[int]] = {}
    for i in range(len(model.language_model.layers)):
        k_idx = f"layers.{i}.keep_indices"
        if k_idx in tensors:
            keep_map[i] = [int(x) for x in tensors[k_idx].tolist()]

    kept_counts = model.prune_experts_physical(keep_map) if keep_map else {}
    restored_layers = 0
    for i, layer in enumerate(model.language_model.layers):
        kw = f"layers.{i}.gate.weight"
        kb = f"layers.{i}.gate.e_score_correction_bias"
        if kw in tensors:
            w = tensors[kw].astype(mx.float32)
            if w.shape != layer.mlp.gate.weight.shape:
                raise ValueError(
                    f"Layer {i} router weight shape mismatch: {w.shape} vs {layer.mlp.gate.weight.shape}"
                )
            layer.mlp.gate.weight = w
            restored_layers += 1
        if kb in tensors:
            b = tensors[kb].astype(mx.float32)
            if b.shape != layer.mlp.gate.e_score_correction_bias.shape:
                raise ValueError(
                    f"Layer {i} router bias shape mismatch: {b.shape} vs {layer.mlp.gate.e_score_correction_bias.shape}"
                )
            layer.mlp.gate.e_score_correction_bias = b

    mx.eval(model.parameters())
    mx.clear_cache()
    after_gb = mx.get_active_memory() / 1e9
    elapsed = time.perf_counter() - t0
    if verbose:
        print(
            f"[inkling_lab] Applied expert adapter {sf_file.name} in {elapsed:.2f}s | "
            f"experts={model.args.text.n_routed_experts} | restored_routers={restored_layers} | "
            f"active GPU mem {before_gb:.2f} -> {after_gb:.2f} GB ({after_gb - before_gb:+.2f} GB)"
        )
    return {
        "adapter_file": str(sf_file),
        "n_routed_experts": model.args.text.n_routed_experts,
        "kept_counts": kept_counts,
        "restored_routers": restored_layers,
        "active_gb_before": round(before_gb, 3),
        "active_gb_after": round(after_gb, 3),
    }
