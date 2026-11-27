"""Configuration dataclasses for Inkling-2-Mini (looped MoE + native DSpark MTP)."""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect


class _BaseArgs:
    @classmethod
    def from_dict(cls, params: dict):
        return cls(
            **{
                k: v
                for k, v in params.items()
                if k in inspect.signature(cls).parameters
            }
        )


@dataclass
class TextArgs(_BaseArgs):
    hidden_size: int
    num_hidden_layers: int
    vocab_size: int
    unpadded_vocab_size: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    swa_num_attention_heads: int
    swa_num_key_value_heads: int
    swa_head_dim: int
    sliding_window_size: int
    local_layer_ids: list[int]
    d_rel: int
    rel_extent: int
    log_scaling_n_floor: int
    log_scaling_alpha: float
    rms_norm_eps: float
    qk_l2_clip_threshold: float
    rel_l2_clip_threshold: float
    sconv_kernel_size: int
    n_layers_per_attn_res_block: int
    n_routed_experts: int
    num_experts_per_tok: int
    intermediate_size: int
    mlp_gate_softcap: float
    mlp_up_softcap: float
    route_scale: float
    final_logit_softcapping: float
    loop_config: dict | None = None

    def __post_init__(self):
        loop = self.loop_config or {}
        self.loop_core = range(loop.get("core_start", 0), loop.get("core_end", 0))
        self.num_passes = int(loop.get("num_passes", 1))
        self.gate_rank = int(loop.get("gate_rank", 64))


@dataclass
class MTPArgs(_BaseArgs):
    hidden_size: int = 2304
    num_hidden_layers: int = 3
    num_attention_heads: int = 24
    num_key_value_heads: int = 8
    head_dim: int = 128
    intermediate_size: int = 9216
    max_position_embeddings: int = 1048576
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    local_layer_ids: list[int] = field(default_factory=lambda: [0, 2])
    sliding_window_size: int = 1024
    block_size: int = 8
    markov_rank: int = 256
    markov_head_type: str = "rnn_hidden"
    target_layer_ids: list[int] = field(default_factory=lambda: [5, 23, 41, 48])


@dataclass
class ModelArgs(_BaseArgs):
    model_type: str
    text_config: dict
    vision_config: dict | None = None
    mtp_config: dict | None = None
    eos_token_id: int = 200006
    image_token_id: int = 200054

    def __post_init__(self):
        self.text = TextArgs.from_dict(self.text_config)
        self.mtp = MTPArgs.from_dict(self.mtp_config) if self.mtp_config else None
