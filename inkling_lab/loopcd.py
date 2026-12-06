"""Loop-Wise Contrastive Decoding (LoopCD) & 6-State Native Token Guards for Inkling-2-Mini.

Implements arXiv:2610.02185 (`LoopCD-Logits` & `logits_skip_coda`) adapted for Inkling-2-Mini's
Prelude-Core-Coda recurrent topology and lossless DFlash2 speculative decoding:
- Defaults to `Post-Think-Only` (`bypass_thinking=True` + `logits_skip_coda`): zero overhead
  and 100% DFlash2 draft acceptance inside `<|content_thinking|>`, activating single-read
  contrastive readout strictly on `<|content_text|>` tokens while protecting `199998..200057`
  control transitions, JSON structure, and tool calls.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

import mlx.core as mx

CTRL_TOKEN_START = 199998
CTRL_TOKEN_END = 200057  # inclusive

TOK_MESSAGE_MODEL = 200001
TOK_CONTENT_TEXT = 200004
TOK_END_SAMPLING = 200006
TOK_CONTENT_THINKING = 200008
TOK_END_MESSAGE = 200010
TOK_INVOKE_TOOL_JSON = 200049
TOK_INVOKE_TOOL_TEXT = 200057


@dataclass(frozen=True)
class LoopCDConfig:
    enabled: bool = False
    mode: Literal["off", "logits", "logits_skip_coda"] = "off"
    amateur_pass: int = 0
    omega_max: float = 0.5
    apc_beta: float = 0.10
    bypass_thinking: bool = True
    guard_thinking_ctrl: bool = True
    guard_tools_and_json: bool = True
    strict_json_mode: bool = False

    @property
    def is_active(self) -> bool:
        return bool(self.enabled and self.mode != "off" and self.omega_max > 0.0)


def parse_loopcd_config(
    raw: Any,
    *,
    omega_max: float | None = None,
    apc_beta: float | None = None,
    bypass_thinking: bool | None = None,
    strict_json_mode: bool = False,
) -> LoopCDConfig | None:
    """Parse HTTP/CLI `loop_cd` parameter into `LoopCDConfig` (or `None` when off)."""
    if raw is None or raw is False:
        return None
    om = 0.5 if omega_max is None else max(0.0, float(omega_max))
    beta = 0.10 if apc_beta is None else min(1.0, max(1e-6, float(apc_beta)))
    if raw is True:
        return LoopCDConfig(
            enabled=True,
            mode="logits_skip_coda",
            omega_max=om,
            apc_beta=beta,
            bypass_thinking=True if bypass_thinking is None else bool(bypass_thinking),
            strict_json_mode=strict_json_mode,
        )
    if isinstance(raw, dict):
        return parse_loopcd_config(
            raw.get("mode", "post_think" if raw.get("enabled", True) else "off"),
            omega_max=raw.get("omega_max", omega_max),
            apc_beta=raw.get("apc_beta", apc_beta),
            bypass_thinking=raw.get("bypass_thinking", bypass_thinking),
            strict_json_mode=bool(raw.get("strict_json_mode", strict_json_mode)),
        )
    s = str(raw).strip().lower()
    if s in ("", "0", "false", "off", "none", "disabled"):
        return None
    if s in ("1", "true", "on", "post_think", "post_think_only", "post-think"):
        return LoopCDConfig(
            enabled=True,
            mode="logits_skip_coda",
            omega_max=om,
            apc_beta=beta,
            bypass_thinking=True if bypass_thinking is None else bool(bypass_thinking),
            strict_json_mode=strict_json_mode,
        )
    if s in ("logits_skip_coda", "skip_coda"):
        return LoopCDConfig(
            enabled=True,
            mode="logits_skip_coda",
            omega_max=om,
            apc_beta=beta,
            bypass_thinking=True if bypass_thinking is None else bool(bypass_thinking),
            strict_json_mode=strict_json_mode,
        )
    if s in ("logits", "coda_readonly", "full_logits"):
        return LoopCDConfig(
            enabled=True,
            mode="logits",
            omega_max=om,
            apc_beta=beta,
            bypass_thinking=(s != "full_logits") if bypass_thinking is None else bool(bypass_thinking),
            strict_json_mode=strict_json_mode,
        )
    raise ValueError(f"Unsupported loop_cd mode: {raw!r}")


class GuardState(str, Enum):
    S0_ROLE_HEADER = "S0_ROLE_HEADER"
    S1_THINKING = "S1_THINKING"
    S2_CONTENT_TEXT = "S2_CONTENT_TEXT"
    S3_TOOL_NAME_HDR = "S3_TOOL_NAME_HDR"
    S4_JSON_STRUCT = "S4_JSON_STRUCT"
    S5_JSON_VAL_STR = "S5_JSON_VAL_STR"


class LoopCDGuardState:
    """O(1)-cloneable deterministic transducer protecting Inkling control tokens & JSON/tools."""

    __slots__ = (
        "cfg",
        "state",
        "in_json_string",
        "json_escape",
        "json_str_chars",
        "json_brace_depth",
    )

    def __init__(
        self,
        cfg: LoopCDConfig,
        *,
        state: GuardState = GuardState.S0_ROLE_HEADER,
    ):
        self.cfg = cfg
        self.state = state
        self.in_json_string = False
        self.json_escape = False
        self.json_str_chars = 0
        self.json_brace_depth = 0

    def clone(self) -> LoopCDGuardState:
        c = LoopCDGuardState.__new__(LoopCDGuardState)
        c.cfg = self.cfg
        c.state = self.state
        c.in_json_string = self.in_json_string
        c.json_escape = self.json_escape
        c.json_str_chars = self.json_str_chars
        c.json_brace_depth = self.json_brace_depth
        return c

    def step_policy(self) -> tuple[bool, float]:
        """Return `(allow_loopcd, omega_scale)` for predicting the NEXT token from current state."""
        if not self.cfg.is_active:
            return False, 0.0
        st = self.state
        if st == GuardState.S0_ROLE_HEADER:
            return False, 0.0
        if st == GuardState.S1_THINKING:
            if self.cfg.bypass_thinking:
                return False, 0.0
            return True, 1.0
        if st in (GuardState.S3_TOOL_NAME_HDR, GuardState.S4_JSON_STRUCT):
            return (not self.cfg.guard_tools_and_json), (0.0 if self.cfg.guard_tools_and_json else 1.0)
        if st == GuardState.S5_JSON_VAL_STR:
            if self.cfg.guard_tools_and_json and self.json_str_chars < 16:
                return False, 0.0
            return True, 0.70
        # S2_CONTENT_TEXT
        return True, 1.0

    def advance_token(self, token_id: int, token_text: str = "") -> None:
        tid = int(token_id)
        if tid == TOK_MESSAGE_MODEL:
            self.state = GuardState.S0_ROLE_HEADER
            self._reset_json()
            return
        if tid == TOK_CONTENT_THINKING:
            self.state = GuardState.S1_THINKING
            self._reset_json()
            return
        if tid == TOK_CONTENT_TEXT:
            if self.cfg.strict_json_mode:
                self.state = GuardState.S4_JSON_STRUCT
            else:
                self.state = GuardState.S2_CONTENT_TEXT
            self._reset_json()
            return
        if tid in (TOK_INVOKE_TOOL_JSON, TOK_INVOKE_TOOL_TEXT):
            self.state = GuardState.S4_JSON_STRUCT
            self._reset_json()
            return
        if tid in (TOK_END_MESSAGE, TOK_END_SAMPLING):
            self.state = GuardState.S0_ROLE_HEADER
            self._reset_json()
            return
        if self.state == GuardState.S0_ROLE_HEADER and not (CTRL_TOKEN_START <= tid <= CTRL_TOKEN_END):
            # Model emitted tool identifier header tokens before 200049
            self.state = GuardState.S3_TOOL_NAME_HDR
            return
        if token_text and self.state in (GuardState.S4_JSON_STRUCT, GuardState.S5_JSON_VAL_STR):
            self._feed_json_chars(token_text)

    def _reset_json(self) -> None:
        self.in_json_string = False
        self.json_escape = False
        self.json_str_chars = 0
        self.json_brace_depth = 0

    def _feed_json_chars(self, text: str) -> None:
        for ch in text:
            if self.in_json_string:
                if self.json_escape:
                    self.json_escape = False
                    self.json_str_chars += 1
                elif ch == "\\":
                    self.json_escape = True
                elif ch == '"':
                    self.in_json_string = False
                    self.json_str_chars = 0
                    self.state = GuardState.S4_JSON_STRUCT
                else:
                    self.json_str_chars += 1
            else:
                if ch == "{":
                    self.json_brace_depth += 1
                elif ch == "}":
                    self.json_brace_depth = max(0, self.json_brace_depth - 1)
                elif ch == '"':
                    self.in_json_string = True
                    self.json_escape = False
                    self.json_str_chars = 0
                    self.state = GuardState.S5_JSON_VAL_STR

    def preview_chunk_policies(
        self,
        chunk_ids: Sequence[int],
        tok_decoder: Any = None,
    ) -> list[tuple[bool, float]]:
        """Simulate causal state transitions across `[anchor] + draft_toks` without mutating `self`."""
        sim = self.clone()
        out: list[tuple[bool, float]] = []
        for tid in chunk_ids:
            txt = ""
            if tok_decoder is not None and sim.state in (GuardState.S4_JSON_STRUCT, GuardState.S5_JSON_VAL_STR):
                if not (CTRL_TOKEN_START <= int(tid) <= CTRL_TOKEN_END):
                    txt = tok_decoder.decode([int(tid)], skip_special_tokens=False)
            sim.advance_token(int(tid), txt)
            out.append(sim.step_policy())
        return out


def compute_loopcd_logits(
    z_final: mx.array,
    z_amateur: mx.array,
    cfg: LoopCDConfig,
    *,
    policies: Sequence[tuple[bool, float]] | None = None,
) -> mx.array:
    """Apply Top-2 margin adaptive LoopCD + APC plausibility mask & 2000xx control guards.

    `z_final`, `z_amateur`: `[B, L, V]` float32 softcapped logits.
    """
    if not cfg.is_active:
        return z_final
    zf = z_final.astype(mx.float32)
    za = z_amateur.astype(mx.float32)
    V = zf.shape[-1]

    # Partition function & top-2 probabilities of expert pass R
    log_z = mx.logsumexp(zf, axis=-1, keepdims=True)  # [B, L, 1]
    top2_neg = mx.partition(-zf, kth=1, axis=-1)[..., :2]
    z1 = -mx.min(top2_neg, axis=-1, keepdims=True)
    z2 = -mx.max(top2_neg, axis=-1, keepdims=True)
    p1 = mx.exp(z1 - log_z)
    p2 = mx.exp(z2 - log_z)
    margin = mx.clip(p1 - p2, 0.0, 1.0)
    omega = cfg.omega_max * (1.0 - margin)  # [B, L, 1]

    # Global step bypass when control-token probability mass > 0.10
    if cfg.guard_thinking_ctrl and V > CTRL_TOKEN_START:
        c_end = min(V, CTRL_TOKEN_END + 1)
        ctrl_probs = mx.sum(mx.exp(zf[..., CTRL_TOKEN_START:c_end] - log_z), axis=-1, keepdims=True)
        omega = mx.where(ctrl_probs > 0.10, 0.0, omega)

    # Apply per-position causal policy scales (for DFlash2 chunk verify)
    L = zf.shape[1]
    if policies is not None and len(policies) == L:
        scales = mx.array([sc if allow else 0.0 for allow, sc in policies], dtype=mx.float32).reshape(1, L, 1)
        omega = omega * scales

    delta = zf - za
    if cfg.guard_thinking_ctrl and V > CTRL_TOKEN_START:
        c_end = min(V, CTRL_TOKEN_END + 1)
        parts = [delta[..., :CTRL_TOKEN_START], mx.zeros_like(delta[..., CTRL_TOKEN_START:c_end])]
        if c_end < V:
            parts.append(delta[..., c_end:])
        delta = mx.concatenate(parts, axis=-1)

    z_cd = zf + omega * delta

    # Adaptive Plausibility Constraint (APC): z_R >= z_R_max + ln(beta)
    if 0.0 < cfg.apc_beta < 1.0:
        thresh = z1 + math.log(cfg.apc_beta)
        apc_keep = zf >= thresh
        if cfg.guard_thinking_ctrl and V > CTRL_TOKEN_START:
            # Never truncate plausible control tokens to -inf when guarded
            idx_v = mx.arange(V)
            is_ctrl = (idx_v >= CTRL_TOKEN_START) & (idx_v <= CTRL_TOKEN_END)
            apc_keep = apc_keep | (is_ctrl.reshape(1, 1, V) & (zf >= z1 - 8.0))
        z_cd_masked = mx.where(apc_keep, z_cd, -1e9)
        return mx.where(omega > 0.0, z_cd_masked, zf)

    return mx.where(omega > 0.0, z_cd, zf)
