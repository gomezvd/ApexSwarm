"""System-1 Jev-style 3-way Cascade Router for ApexSwarm.

Supports two zero-prose System-1 backends:
  1. `openai_1tok` (default unified mode): sends 1-token (`max_tokens=1, temperature=0.0,
     reasoning_effort="none"`) classification calls directly to the resident compact fast
     backend (e.g. Kapitsa `Qwen3.5-4B-4bit + DFlash2`, ~4.5 GB RAM shared with Tier-0).
     Zero extra RAM, zero extra Python processes, ~61 ms p50 latency, 20/20 (100%) accuracy.
  2. `semif`: sends a single shared-prefix forward pass to a SemIf `/score_shared` sidecar
     reading exact softmax probabilities over typed options.

Decides per turn:
  - `fast_direct`    : route directly to the compact fast model (Tier 0, ~32 ms TTFT, ~540 tok/s)
  - `hybrid_cascade` : verifiable medium task -> Inkling 8L fast-cascade (for <=4B fast models)
                       or Dual-Brain Wave 1A + Inkling SpecVerify (for 35B fast models)
  - `strong_direct`  : frontier / open design / subtle trap -> skip fast draft, go straight to
                       Inkling-2-Mini full depth (12L)

Design invariants:
  1. O(1) bounded router state (<= 2200 chars head+tail + structural metadata) + `\\n---END---`
     sentinel preventing BPE cross-boundary merges in prefix slicing.
  2. Strict fail-open fallback with short cooldown: if the router endpoint is down or times out,
     returns `None` so proxy requests seamlessly fall back to deterministic `classify_turn()`.
  3. Explicit user overrides (`/fast`, `/apex`, `/swarm`, `apex-swarm-fast`, `apex-swarm-max`,
     `reasoning_effort`, tool error recovery, death-spiral rescue, multimodal images) always win.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import os
from pathlib import Path
import re
import time
from typing import Any

import aiohttp

VALID_POLICIES = ("conservative", "balanced", "aggressive")
VALID_MODES = ("auto", "openai_1tok", "semif", "decisions", "photon")

# Calibrated SemIf softmax thresholds on Qwen3.5-4B-4bit / 8bit (E[diff] in [1.0, 4.0])
POLICY_THRESHOLDS: dict[str, tuple[float, float, float]] = {
    # policy: (t_fast_max, t_strong_max, p_verifiable_min)
    "conservative": (1.80, 2.65, 0.60),
    "balanced": (1.98, 2.85, 0.50),
    "aggressive": (2.15, 3.05, 0.45),
}

_SMALL_FAST_MODEL_RE = re.compile(
    r"(?:^|[-_/:])(0\.5b|0\.8b|1b|1\.5b|1\.7b|2b|2\.6b|3b|4b|7b|8b|9b|qwen35-4b|qwen3\.5-4b|qwen35-9b|qwen3\.5-9b|smollm|dory|nano-4b)(?:$|[-_/:.])",
    re.I,
)

# Unified 1-token System-1 prompts for OpenAI-compatible compact fast backends (e.g. Kapitsa Qwen3.5-4B).
# Empirically verified: 20/20 (100%) on everyday/coding/trap suite, 0/24 FAST_DIRECT on v3.1-extreme, 61 ms p50.
_SYS_JEV_1TOK = (
    "You are a strict System-1 task difficulty classifier. "
    "Read the user request carefully and reply with ONLY a single capital letter (A, B, or C) and nothing else."
)

_COMPLEXITY_1TOK_SUFFIX = (
    "\n\nClassify the difficulty of the USER_PROMPT above:\n"
    "A = Trivial/fast: greeting, short explanation, title, bash one-liner, log summary, simple JSON extraction, "
    "routine read/grep file lookup, or tiny <=10-line helper function.\n"
    "B = Medium verifiable engineering: self-contained data structure/utility (IntervalSet, LRU cache, cron parser, "
    "CSV parser), straightforward single-file bug fix, or standard computable math problem with clear specs.\n"
    "C = Hard/extreme coding or reasoning: olympiad math proof, subtle edge-case/spec traps, formal logic/VM semantics, "
    "compiler/interpreter, lock-free/Raft architecture, multi-file refactor, or rich interactive HTML5/WebGL app.\n"
    "Reply with ONE letter (A, B, or C):"
)

_VERIF_1TOK_SUFFIX = (
    "\n\nCan candidate solutions to the USER_PROMPT above be verified objectively by automated tests/sandbox/exact math?\n"
    "A = YES (self-contained executable code, unit-testable algorithm, exact integer/JSON output).\n"
    "B = NO (open-ended architecture, prose explanation, visual UI craft, informal proof, or multi-file design).\n"
    "Reply with ONE letter (A or B):"
)

# Optimal 2-question shared-prefix bundle for SemIf `/score_shared`.
JEV_ROUTER_QUESTIONS: list[dict[str, Any]] = [
    {
        "id": "complexity",
        "question": "Rate the reasoning and engineering difficulty of this user request.",
        "options": [
            {
                "id": "L1_trivial",
                "description": (
                    "Trivial chat, greeting, short title, simple bash one-liner, simple summary, "
                    "basic JSON extraction, or routine read/grep file lookup."
                ),
            },
            {
                "id": "L2_standard",
                "description": (
                    "Standard self-contained utility function, classic textbook algorithm "
                    "(bisect, LRU, Tarjan, MCMF, segment tree), or straightforward bug fix with clear specs."
                ),
            },
            {
                "id": "L3_hard",
                "description": (
                    "Hard algorithmic/debugging/math task with multiple interacting constraints, "
                    "subtle edge cases, multi-hop code audit, or strict parser/spec compliance."
                ),
            },
            {
                "id": "L4_extreme",
                "description": (
                    "Extreme/frontier task: olympiad proof, language interpreter with closures, "
                    "formal logic/VM semantics, lock-free/Raft architecture, multi-file refactor, "
                    "or rich interactive WebGL/HTML5 app."
                ),
            },
        ],
    },
    {
        "id": "verifiability",
        "question": (
            "Can candidate solutions to this request be verified objectively by automated execution, "
            "unit tests, exact math check, or strict schema validation?"
        ),
        "options": [
            {
                "id": "OBJECTIVE_ORACLE",
                "description": (
                    "Yes: self-contained code, algorithm, bug fix, math computation, or exact structured "
                    "output where tests/sandbox objectively catch wrong drafts."
                ),
            },
            {
                "id": "OPEN_SUBJECTIVE",
                "description": (
                    "No: open-ended architecture, prose explanation, visual/UI/game craft, multi-file "
                    "refactoring design, or informal proof where automated unit tests cannot catch subtle flaws."
                ),
            },
        ],
    },
]


@dataclass(frozen=True)
class JevRouteResult:
    route: str  # "fast_direct" | "hybrid_cascade" | "strong_direct" | "specialist_rescue"
    e_diff: float
    p_verifiable: float
    latency_ms: float
    policy: str
    mode: str = "openai_1tok"
    cached: bool = False
    probs: dict[str, dict[str, float]] = field(default_factory=dict)
    intent: str | None = None
    death_spiral_prob: float = 0.0
    compressed_units: int = 0


def _extract_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict) and p.get("type") == "text":
                parts.append(str(p.get("text") or ""))
            elif isinstance(p, str):
                parts.append(p)
        return "\n".join(parts)
    return ""


def _has_images(messages: list[dict[str, Any]]) -> bool:
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if isinstance(p, dict) and p.get("type") in ("image_url", "input_image", "image"):
                    return True
    return False


def is_small_fast_model(model_name: str | None) -> bool:
    """Return True if the fast backend is a compact <=4B model suited for Tier-0 but NOT hard Wave-1A code drafts."""
    if not model_name:
        return False
    return bool(_SMALL_FAST_MODEL_RE.search(str(model_name).strip()))


def build_compact_router_state(body: dict[str, Any], *, max_body_chars: int = 2200) -> str:
    """Build an O(1) bounded router state with trailing sentinel preventing BPE boundary merges."""
    messages = body.get("messages") or []
    tools = body.get("tools") or []
    last_user = ""
    for m in reversed(messages):
        if m.get("role") == "user":
            last_user = _extract_text(m.get("content")).strip()
            break
    sys_parts = [_extract_text(m.get("content")).strip() for m in messages if m.get("role") in ("system", "developer")]
    sys_hint = " ".join(p for p in sys_parts if p)[:220]
    n_chars = len(last_user)
    est_tokens = max(1, n_chars // 4)
    has_code = ("```" in last_user) or ("def " in last_user) or ("class " in last_user) or ("function " in last_user)
    has_imgs = _has_images(messages)
    if n_chars <= max_body_chars:
        snippet = last_user
    else:
        head_len = int(max_body_chars * 0.64)
        tail_len = max_body_chars - head_len - 80
        omitted = max(0, n_chars - head_len - tail_len)
        snippet = (
            last_user[:head_len]
            + f"\n\n[... TRUNCATED {omitted} CHARS FOR ROUTER ...]\n\n"
            + last_user[-tail_len:]
        )
    header = (
        f"REQUEST_METADATA: chars={n_chars}, est_tokens={est_tokens}, "
        f"has_tools={bool(tools)}, has_code={has_code}, has_images={has_imgs}\n"
    )
    if sys_hint:
        header += f"SYSTEM_HINT: {sys_hint}\n"
    return header + "USER_PROMPT:\n" + snippet + "\n---END---"


def decide_jev_route(
    probs: dict[str, dict[str, float]],
    *,
    policy: str = "balanced",
    prompt_chars: int | None = None,
    jev_mode: str | None = None,
) -> tuple[str, float, float]:
    """Compute (route_mode, e_diff, p_verifiable) from SemIf or PHOTON-JEV probability maps."""
    pol = policy if policy in POLICY_THRESHOLDS else "balanced"

    # PHOTON-JEV hierarchical encoder probability map path
    is_photon = (jev_mode == "photon") or (
        "complexity" not in probs and ("photon_route" in probs or "route" in probs)
    )
    if is_photon:
        r_map = probs.get("photon_route") or probs.get("route") or {}
        p_fast = float(r_map.get("fast_direct", 0.0))
        p_hyb = float(r_map.get("hybrid_cascade", 0.0))
        p_strong = float(r_map.get("strong_direct", 0.0))
        p_rescue = float(r_map.get("specialist_rescue", 0.0))
        r_sum = p_fast + p_hyb + p_strong + p_rescue
        if r_sum <= 1e-6:
            return "strong_direct", 4.0, 0.0
        p_fast /= r_sum
        p_hyb /= r_sum
        p_strong /= r_sum
        p_rescue /= r_sum

        i_map = probs.get("intent") or {}
        s_map = probs.get("death_spiral") or {}
        p_spiral = float(s_map.get("prob", 0.0))
        base_spiral_thr = float(s_map.get("threshold", 0.5))

        e_diff = 1.0 * p_fast + 2.3 * p_hyb + 3.5 * p_strong + 4.0 * p_rescue
        p_verif = min(
            1.0,
            max(0.0, p_hyb + 0.45 * float(i_map.get("code_hard", 0.0)) + 0.20 * p_rescue),
        )

        if pol == "conservative":
            fast_min = 0.65
            spiral_thr = max(0.35, base_spiral_thr - 0.10)
        elif pol == "aggressive":
            fast_min = 0.38
            spiral_thr = min(0.80, base_spiral_thr + 0.10)
        else:
            fast_min = 0.48
            spiral_thr = base_spiral_thr

        if p_spiral >= spiral_thr or (p_rescue >= max(p_fast, p_hyb, p_strong) and p_rescue >= 0.45):
            return "specialist_rescue", round(e_diff, 3), round(p_verif, 3)
        if p_fast >= fast_min and p_fast >= max(p_hyb, p_strong):
            return "fast_direct", round(e_diff, 3), round(p_verif, 3)
        if p_hyb >= p_strong and p_hyb >= 0.35:
            return "hybrid_cascade", round(e_diff, 3), round(p_verif, 3)
        return "strong_direct", round(e_diff, 3), round(p_verif, 3)

    t_fast, t_strong, verif_min = POLICY_THRESHOLDS[pol]

    # Tiny helper boost: allow <=260-char simple helpers (like chunk_list at E[diff]=2.00) into fast_direct
    if prompt_chars is not None and prompt_chars <= 260 and pol == "balanced":
        t_fast = max(t_fast, 2.02)

    c = probs.get("complexity") or {}
    p_l1 = float(c.get("L1_trivial", 0.0))
    p_l2 = float(c.get("L2_standard", 0.0))
    p_l3 = float(c.get("L3_hard", 0.0))
    p_l4 = float(c.get("L4_extreme", 0.0))
    c_sum = p_l1 + p_l2 + p_l3 + p_l4
    if c_sum <= 1e-6:
        return "strong_direct", 4.0, 0.0
    e_diff = (1.0 * p_l1 + 2.0 * p_l2 + 3.0 * p_l3 + 4.0 * p_l4) / c_sum

    v = probs.get("verifiability") or {}
    p_obj = float(v.get("OBJECTIVE_ORACLE", 0.0))

    if e_diff <= t_fast:
        return "fast_direct", round(e_diff, 3), round(p_obj, 3)
    if e_diff <= t_strong and p_obj >= verif_min:
        return "hybrid_cascade", round(e_diff, 3), round(p_obj, 3)
    return "strong_direct", round(e_diff, 3), round(p_obj, 3)


def parse_semif_response(payload: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Normalize SemIf `/score_shared` response into `{question_id: {option_id: prob}}`."""
    rows = payload.get("results") or []
    out: dict[str, dict[str, float]] = {}
    for row in rows:
        qid = str(row.get("id") or "")
        if not qid:
            continue
        raw_probs = row.get("probabilities")
        opt_ids = row.get("option_ids")
        if isinstance(raw_probs, dict):
            out[qid] = {str(k): float(v) for k, v in raw_probs.items()}
        elif isinstance(raw_probs, list) and isinstance(opt_ids, list) and len(raw_probs) == len(opt_ids):
            out[qid] = {str(k): float(v) for k, v in zip(opt_ids, raw_probs)}
    return out


def should_skip_jev(body: dict[str, Any], heuristic_decision: Any) -> bool:
    """Return True when deterministic rules/overrides must take precedence over Jev routing."""
    reason = str(getattr(heuristic_decision, "reason", "") or "")
    if reason in (
        "explicit_fast_model_or_tag",
        "explicit_max_with_tools",
        "explicit_max_deep",
        "explicit_research_tag",
        "explicit_research_with_tools",
        "deep_research_turn",
        "utility_or_micro_turn",
        "low_effort_passthrough",
        "multimodal_vision_turn",
        "multimodal_deep_synthesis",
        "image_gen_turn",
    ):
        return True
    if reason.startswith(("clean_tool_continuation:", "bugfix_read_continuation:", "tool_error_recovery:", "shell_first_error_fast:", "presubmit_takeover_followup:", "death_spiral:", "death_spiral_rescue:")):
        return True
    p_kind = str(getattr(heuristic_decision, "problem_kind", "") or "")
    _tools_jev = body.get("tools") or []
    if not _tools_jev and p_kind in ("web_app", "svg", "research", "image_gen", "patch"):
        return True
    if not _tools_jev:
        _last_user_len = 0
        for _m in reversed(body.get("messages") or []):
            if isinstance(_m, dict) and _m.get("role") == "user":
                _mc = _m.get("content")
                if isinstance(_mc, str):
                    _last_user_len = len(_mc)
                elif isinstance(_mc, list):
                    _last_user_len = sum(len(str(x.get("text") or "")) for x in _mc if isinstance(x, dict))
                break
        if _last_user_len >= 12000:
            return True
    effort = str(body.get("reasoning_effort") or "").strip().lower()
    if effort in ("none", "off", "minimal", "high", "xhigh", "max"):
        return True
    explicit_compute = str(body.get("apex_compute") or "").strip().lower()
    if explicit_compute in ("deep", "ultra"):
        return True
    if _has_images(body.get("messages") or []):
        return True
    return False


def apply_jev_override(
    heuristic_decision: Any,
    jev_res: JevRouteResult,
    body: dict[str, Any],
    *,
    is_hybrid: bool,
    fast_backend_model: str | None,
    default_deep_lanes: int,
    default_tool_lanes: int,
    route_decision_cls: Any,
) -> Any:
    """Map a 3-way Jev decision onto an ApexSwarm RouteDecision."""
    tools = body.get("tools") or []
    p_kind = getattr(heuristic_decision, "problem_kind", "general")
    small_fast = is_small_fast_model(fast_backend_model)
    tag = f"jev:{jev_res.route}(d={jev_res.e_diff:.2f},v={jev_res.p_verifiable:.2f})"

    if jev_res.route == "fast_direct":
        _last_user_len_ovr = 0
        if not tools:
            for _m in reversed(body.get("messages") or []):
                if isinstance(_m, dict) and _m.get("role") == "user":
                    _mc = _m.get("content")
                    if isinstance(_mc, str):
                        _last_user_len_ovr = len(_mc)
                    elif isinstance(_mc, list):
                        _last_user_len_ovr = sum(len(str(x.get("text") or "")) for x in _mc if isinstance(x, dict))
                    break
        if not tools and (p_kind in ("web_app", "svg", "research", "image_gen", "patch") or _last_user_len_ovr >= 12000):
            lanes_pick = min(default_deep_lanes, 6 if p_kind == "svg" else 8) if p_kind in ("web_app", "svg", "research") else default_deep_lanes
            preserve_tag = p_kind if p_kind in ("web_app", "svg", "research", "image_gen", "patch") else "longctx"
            return route_decision_cls(
                tier="apex_deep",
                lanes=lanes_pick,
                reason=f"{tag}:preserved_{preserve_tag}",
                problem_kind=p_kind,
                route_mode="strong_direct",
                use_fast_wave1a=False,
            )
        return route_decision_cls(
            tier="fast",
            lanes=1,
            reason=tag,
            problem_kind=p_kind,
            route_mode="fast_direct",
            use_fast_wave1a=True,
        )

    if jev_res.route == "hybrid_cascade":
        # Compact <=4B fast models excel at Tier-0 & Jev routing but should NOT run Wave-1A code drafts;
        # in that case hybrid_cascade runs a lightweight Inkling 8L cascade instead of 12L deep lanes.
        allow_fast_w1a = bool(is_hybrid and not small_fast)
        if tools:
            lanes_pick = min(default_tool_lanes, 4)
            return route_decision_cls(
                tier="tool_swarm",
                lanes=lanes_pick,
                reason=tag,
                problem_kind=p_kind,
                route_mode="hybrid_cascade",
                use_fast_wave1a=allow_fast_w1a,
            )
        lanes_pick = min(default_deep_lanes, 8)
        return route_decision_cls(
            tier="apex_deep",
            lanes=lanes_pick,
            reason=tag,
            problem_kind=p_kind,
            route_mode="hybrid_cascade",
            use_fast_wave1a=allow_fast_w1a,
        )

    if jev_res.route == "specialist_rescue":
        rescue_tag = f"{tag}:spiral={jev_res.death_spiral_prob:.2f}" if jev_res.death_spiral_prob > 0.0 else tag
        if tools:
            lanes_pick = max(3, min(default_tool_lanes, 6))
            return route_decision_cls(
                tier="tool_swarm",
                lanes=lanes_pick,
                reason=rescue_tag,
                problem_kind=p_kind,
                route_mode="specialist_rescue",
                use_fast_wave1a=False,
            )
        return route_decision_cls(
            tier="apex_deep",
            lanes=default_deep_lanes,
            reason=rescue_tag,
            problem_kind=p_kind,
            route_mode="specialist_rescue",
            use_fast_wave1a=False,
        )

    # strong_direct: skip fast backend completely and go straight to strong brain at full depth!
    if tools:
        return route_decision_cls(
            tier="tool_swarm",
            lanes=default_tool_lanes,
            reason=tag,
            problem_kind=p_kind,
            route_mode="strong_direct",
            use_fast_wave1a=False,
        )
    lanes_pick = (
        min(default_deep_lanes, 6 if p_kind == "svg" else 8)
        if p_kind in ("web_app", "svg")
        else default_deep_lanes
    )
    return route_decision_cls(
        tier="apex_deep",
        lanes=lanes_pick,
        reason=tag,
        problem_kind=p_kind,
        route_mode="strong_direct",
        use_fast_wave1a=False,
    )


def _discover_default_photon_dir() -> str | None:
    """Locate bundled or locally trained PHOTON-JEV checkpoint directory if present."""
    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        repo_root / "assets" / "photon_jev",
        repo_root / "output" / "photon_jev",
        repo_root.parent / "assets" / "photon_jev",
    ]
    for cand in candidates:
        if (cand / "config.json").is_file() and (cand / "model.safetensors").is_file():
            return str(cand)
    return None


class JevRouterClient:
    """Fail-open async System-1 Jev router supporting both unified OpenAI 1-token and SemIf `/score_shared`."""

    def __init__(
        self,
        endpoint: str | None,
        *,
        model: str | None = None,
        mode: str = "auto",
        policy: str = "balanced",
        timeout_s: float | None = None,
        cooldown_s: float = 15.0,
        cache_size: int = 256,
        photon_dir: str | os.PathLike[str] | None = None,
    ) -> None:
        ep = endpoint.rstrip("/") if endpoint else None
        is_photon_sentinel = bool(ep and ep.lower() == "photon")
        self.endpoint = (
            ep
            if (ep and ep.lower() not in ("off", "none", "disabled", "photon"))
            else None
        )
        self.model = model or "qwen35-4b"
        env_photon_dir = os.environ.get("APEX_PHOTON_JEV_DIR", "").strip() or None
        raw_mode = (mode or "auto").strip().lower()
        if raw_mode not in VALID_MODES:
            raw_mode = "auto"
        if raw_mode == "auto":
            if is_photon_sentinel or (photon_dir is not None) or (not self.endpoint and env_photon_dir):
                self.mode = "photon"
            elif self.endpoint and (self.endpoint.endswith("/score_shared") or ":8099" in self.endpoint):
                self.mode = "semif"
            else:
                self.mode = "openai_1tok"
        else:
            self.mode = raw_mode
        if photon_dir is not None:
            self.photon_dir = os.fspath(photon_dir)
        elif self.mode == "photon":
            if "APEX_PHOTON_JEV_DIR" in os.environ:
                self.photon_dir = env_photon_dir
            else:
                self.photon_dir = _discover_default_photon_dir()
        else:
            self.photon_dir = None
        self._photon_classifier: Any | None = None
        self._photon_load_failed: bool = False
        pol = (policy or "balanced").strip().lower()
        self.policy = pol if pol in VALID_POLICIES else "balanced"
        env_to = os.environ.get("APEX_JEV_TIMEOUT_S", "").strip()
        self.timeout_s = float(timeout_s if timeout_s is not None else (float(env_to) if env_to else 2.5))
        self.cooldown_s = max(0.0, float(cooldown_s))
        self.cache_size = max(1, int(cache_size))
        self._cache: OrderedDict[str, JevRouteResult] = OrderedDict()
        self._down_until: float = 0.0

    def _photon_dir_ready(self) -> bool:
        if self._photon_classifier is not None:
            return True
        if self._photon_load_failed or not self.photon_dir:
            return False
        return (
            os.path.isfile(os.path.join(self.photon_dir, "config.json"))
            and os.path.isfile(os.path.join(self.photon_dir, "model.safetensors"))
        )

    def _ensure_photon_classifier(self) -> Any | None:
        if self._photon_classifier is not None:
            return self._photon_classifier
        if self._photon_load_failed or not self.photon_dir:
            return None
        if not self._photon_dir_ready():
            self._photon_load_failed = True
            return None
        try:
            from inkling_lab.photon_jev import PhotonJevClassifier

            self._photon_classifier = PhotonJevClassifier.load(self.photon_dir)
            return self._photon_classifier
        except Exception:
            self._photon_load_failed = True
            return None

    @property
    def enabled(self) -> bool:
        if self.mode == "photon" and self._photon_dir_ready():
            return True
        return bool(self.endpoint)

    def _cache_key(self, state: str) -> str:
        return hashlib.sha256(f"{self.mode}:{self.policy}:{state}".encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> JevRouteResult | None:
        hit = self._cache.get(key)
        if hit is not None:
            self._cache.move_to_end(key)
        return hit

    def _cache_put(self, key: str, val: JevRouteResult) -> None:
        self._cache[key] = val
        self._cache.move_to_end(key)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)

    async def _ask_1tok(
        self,
        session: aiohttp.ClientSession,
        state: str,
        suffix: str,
        *,
        system_prompt: str = _SYS_JEV_1TOK,
        allowed: tuple[str, ...] = ("A", "B", "C"),
        model_override: str | None = None,
    ) -> str | None:
        assert self.endpoint is not None
        url = (
            self.endpoint
            if self.endpoint.endswith("/chat/completions")
            else (f"{self.endpoint}/chat/completions" if self.endpoint.endswith("/v1") else f"{self.endpoint}/v1/chat/completions")
        )
        payload = {
            "model": model_override or self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": state + suffix},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        async with session.post(
            url,
            json=payload,
            headers={"Connection": "close"},
            timeout=aiohttp.ClientTimeout(total=self.timeout_s),
        ) as resp:
            if resp.status != 200:
                return None
            data = await resp.json()
        ch0 = (data.get("choices") or [{}])[0]
        msg = ch0.get("message") or {}
        txt = str(msg.get("content") or "").strip().upper()
        if not txt:
            return None
        # Only accept a standalone single token (e.g. "A", "1", "2.") — never match a letter inside a word like "HOLA!"
        if len(txt) == 1 and txt in allowed:
            return txt
        if len(txt) >= 2 and txt[0] in allowed and txt[1] in (".", ")", ":", " ", "\n", "\t"):
            return txt[0]
        return None

    async def _classify_openai_1tok(
        self,
        state: str,
        session: aiohttp.ClientSession,
        prompt_chars: int,
    ) -> JevRouteResult | None:
        t0 = time.perf_counter()
        try:
            letter = await self._ask_1tok(session, state, _COMPLEXITY_1TOK_SUFFIX)
            if letter is None:
                self._down_until = time.monotonic() + self.cooldown_s
                return None
            if letter == "A":
                # Conservative policy blocks long or suspicious prompts from A -> escalate to B check
                if self.policy == "conservative" and prompt_chars > 400:
                    letter = "B"
                else:
                    dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                    return JevRouteResult(
                        route="fast_direct",
                        e_diff=1.0,
                        p_verifiable=0.5,
                        latency_ms=dt_ms,
                        policy=self.policy,
                        mode="openai_1tok",
                    )
            if letter == "B":
                ver = await self._ask_1tok(session, state, _VERIF_1TOK_SUFFIX)
                dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
                if ver == "A":
                    return JevRouteResult(
                        route="hybrid_cascade",
                        e_diff=2.4,
                        p_verifiable=1.0,
                        latency_ms=dt_ms,
                        policy=self.policy,
                        mode="openai_1tok",
                    )
                return JevRouteResult(
                    route="strong_direct",
                    e_diff=2.9,
                    p_verifiable=0.0,
                    latency_ms=dt_ms,
                    policy=self.policy,
                    mode="openai_1tok",
                )
            # C or D -> strong_direct (never wastes a 2nd call!)
            dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
            return JevRouteResult(
                route="strong_direct",
                e_diff=3.5,
                p_verifiable=0.0,
                latency_ms=dt_ms,
                policy=self.policy,
                mode="openai_1tok",
            )
        except Exception:
            self._down_until = time.monotonic() + self.cooldown_s
            return None

    async def _classify_semif(
        self,
        state: str,
        session: aiohttp.ClientSession,
        prompt_chars: int,
    ) -> JevRouteResult | None:
        assert self.endpoint is not None
        url = self.endpoint if self.endpoint.endswith("/score_shared") else f"{self.endpoint}/score_shared"
        payload = {
            "state": state,
            "questions": JEV_ROUTER_QUESTIONS,
            "max_tokens": 2048,
        }
        t0 = time.perf_counter()
        try:
            async with session.post(
                url,
                json=payload,
                timeout=aiohttp.ClientTimeout(total=self.timeout_s),
            ) as resp:
                if resp.status != 200:
                    self._down_until = time.monotonic() + self.cooldown_s
                    return None
                data = await resp.json()
        except Exception:
            self._down_until = time.monotonic() + self.cooldown_s
            return None

        dt_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        probs = parse_semif_response(data)
        if "complexity" not in probs:
            return None
        route, e_diff, p_verif = decide_jev_route(probs, policy=self.policy, prompt_chars=prompt_chars)
        return JevRouteResult(
            route=route,
            e_diff=e_diff,
            p_verifiable=p_verif,
            latency_ms=dt_ms,
            policy=self.policy,
            mode="semif",
            probs=probs,
        )

    def _classify_photon(
        self,
        body: dict[str, Any],
        prompt_chars: int,
    ) -> JevRouteResult | None:
        clf = self._ensure_photon_classifier()
        if clf is None:
            return None
        try:
            out = clf.classify_messages(body.get("messages") or [], body)
        except Exception:
            return None
        probs: dict[str, dict[str, float]] = {
            "photon_route": dict(out.get("route_probs") or {}),
            "intent": dict(out.get("intent_probs") or {}),
            "death_spiral": {
                "prob": float(out.get("death_spiral_prob", 0.0)),
                "threshold": float(getattr(clf.config, "death_spiral_threshold", 0.5)),
            },
        }
        route, e_diff, p_verif = decide_jev_route(
            probs,
            policy=self.policy,
            prompt_chars=prompt_chars,
            jev_mode="photon",
        )
        return JevRouteResult(
            route=route,
            e_diff=e_diff,
            p_verifiable=p_verif,
            latency_ms=float(out.get("latency_ms", 0.0)),
            policy=self.policy,
            mode="photon",
            probs=probs,
            intent=str(out.get("intent") or "general"),
            death_spiral_prob=float(out.get("death_spiral_prob", 0.0)),
            compressed_units=int(out.get("compressed_units", 0)),
        )

    async def classify(
        self,
        body: dict[str, Any],
        session: aiohttp.ClientSession | None = None,
    ) -> JevRouteResult | None:
        last_user = ""
        for m in reversed(body.get("messages") or []):
            if m.get("role") == "user":
                last_user = _extract_text(m.get("content")).strip()
                break
        prompt_chars = len(last_user)

        if self.mode == "photon":
            if self._ensure_photon_classifier() is not None:
                from inkling_lab.photon_jev import format_messages_for_photon

                full_state = format_messages_for_photon(body.get("messages") or [], body)
                ck = self._cache_key(full_state)
                cached = self._cache_get(ck)
                if cached is not None:
                    return JevRouteResult(
                        route=cached.route,
                        e_diff=cached.e_diff,
                        p_verifiable=cached.p_verifiable,
                        latency_ms=0.0,
                        policy=cached.policy,
                        mode=cached.mode,
                        cached=True,
                        probs=cached.probs,
                        intent=cached.intent,
                        death_spiral_prob=cached.death_spiral_prob,
                        compressed_units=cached.compressed_units,
                    )
                res = self._classify_photon(body, prompt_chars)
                if res is not None:
                    self._cache_put(ck, res)
                    return res
            # Clean fallback to openai_1tok if configured, else fail-open to heuristics
            if not self.endpoint or session is None:
                return None

        if not self.endpoint or session is None:
            return None
        now = time.monotonic()
        if now < self._down_until:
            return None

        state = build_compact_router_state(body)
        ck = self._cache_key(state)
        cached = self._cache_get(ck)
        if cached is not None:
            return JevRouteResult(
                route=cached.route,
                e_diff=cached.e_diff,
                p_verifiable=cached.p_verifiable,
                latency_ms=0.0,
                policy=cached.policy,
                mode=cached.mode,
                cached=True,
                probs=cached.probs,
                intent=cached.intent,
                death_spiral_prob=cached.death_spiral_prob,
                compressed_units=cached.compressed_units,
            )

        if self.mode == "semif":
            res = await self._classify_semif(state, session, prompt_chars)
        else:
            res = await self._classify_openai_1tok(state, session, prompt_chars)

        if res is not None:
            self._cache_put(ck, res)
        return res


    async def classify_intent(
        self,
        body: dict[str, Any],
        session: aiohttp.ClientSession | None = None,
    ) -> str | None:
        """Semantic intent classification via local PHOTON-JEV or 1-token JEV (digits 1-5)."""
        if self.mode == "photon":
            clf = self._ensure_photon_classifier()
            if clf is not None:
                msgs = body.get("messages") or []
                if not msgs:
                    return None
                try:
                    from inkling_lab.document_parser import has_attached_documents, strip_attached_documents  # noqa: PLC0415
                    last_txt = _extract_text(msgs[-1].get("content"))
                    if has_attached_documents(last_txt):
                        stripped_u = strip_attached_documents(last_txt) or "Analiza el documento adjunto."
                        msgs = list(msgs[:-1]) + [dict(msgs[-1], content=f"{stripped_u}\n[attached document]")]
                except Exception:
                    pass
                try:
                    out = clf.classify_messages(msgs, body)
                    intent = str(out.get("intent") or "general")
                    ip = out.get("intent_probs") or {}
                    conf = float(ip.get(intent, 0.0))
                    # Only promote into heavy specialized pipelines on high-confidence match;
                    # return None otherwise so routing.py heuristics (incl. image_gen/web_app) stay intact.
                    if intent in ("web_app", "svg", "research") and conf < 0.80:
                        return "general"
                    return intent
                except Exception:
                    return None
            if not self.endpoint:
                return None
        if not self.enabled or not self.endpoint or self.mode not in ("openai_1tok", "decisions", "photon"):
            return None
        if time.monotonic() < self._down_until:
            return None
        if body.get("tools"):
            return None
        msgs = [m for m in (body.get("messages") or []) if m.get("role") == "user"]
        if not msgs:
            return None
        last_u = _extract_text(msgs[-1].get("content")).strip()
        try:
            from inkling_lab.document_parser import strip_attached_documents  # noqa: PLC0415
            last_u = strip_attached_documents(last_u) or last_u
        except Exception:
            pass
        if not last_u or len(last_u) > 1500:
            return None

        cache: OrderedDict[str, str] = getattr(self, "_intent_cache", None)  # type: ignore[assignment]
        if cache is None:
            cache = OrderedDict()
            self._intent_cache = cache  # type: ignore[attr-defined]
        ck = hashlib.sha256(last_u.encode("utf-8")).hexdigest()
        cached = cache.get(ck)
        if cached is not None:
            cache.move_to_end(ck)
            return cached

        sys_prompt = "You are a strict intent router. Reply with ONLY a single digit (1, 2, 3, 4, or 5). No explanation."
        suffix = (
            "\n\nChoose the SINGLE best route for the user request above:\n"
            "1 = IMAGE_GEN: Generate a standalone raster image, drawing, painting, illustration, photo, portrait, caricature, poster, or artwork (NOT HTML/web/3D/SVG code).\n"
            "2 = WEB_APP: Build an interactive HTML5 webpage, web app, landing page, calculator, browser game, or 3D Three.js/WebGL scene — ONLY when the user is NOT asking to research, investigate, check the internet/news/rumors, or write an analytical report.\n"
            "3 = SVG: Create a standalone vector SVG graphic, logo, icon, badge, or vector diagram explicitly requested as SVG or vector.\n"
            "4 = RESEARCH: Deep research, internet/news/rumor investigation, exhaustive multi-source analysis, comparative study, or state-of-the-art report — EVEN IF the user asks to deliver or format the report as an HTML page or dashboard.\n"
            "5 = GENERAL: Everything else — greetings, chat, factual questions, explanations, summaries, translations, writing emails/essays, math problems, Python/JS/SQL/Swift coding, debugging, code review, or asking about images without generating one.\n"
            "Reply with ONE digit (1, 2, 3, 4, or 5):"
        )
        intent_model = (
            os.environ.get("APEXSWARM_INTENT_MODEL") or os.environ.get("APEXSWARM_FAST_MODEL", "qwen3-6-35b-a3b")
            if self.mode == "decisions"
            else None
        )
        own_sess = session is None
        sess = session or aiohttp.ClientSession()
        try:
            ch = await self._ask_1tok(
                sess,
                f"User request: {last_u[:900]}",
                suffix,
                system_prompt=sys_prompt,
                allowed=("1", "2", "3", "4", "5"),
                model_override=intent_model,
            )
        except Exception:
            return None
        finally:
            if own_sess:
                await sess.close()
        intent = {"1": "image_gen", "2": "web_app", "3": "svg", "4": "research", "5": "general"}.get(ch or "")
        if intent is not None:
            cache[ck] = intent
            cache.move_to_end(ck)
            while len(cache) > self.cache_size:
                cache.popitem(last=False)
        return intent

    def cached_e_diff(self, body: dict[str, Any]) -> float | None:
        """Return cached e_diff for this request in O(1) without making any network/model call."""
        try:
            ck = self._cache_key(build_compact_router_state(body))
            cached = self._cache_get(ck)
            return float(cached.e_diff) if cached is not None else None
        except Exception:
            return None

    async def classify_creative_evolve(
        self,
        prompt: str,
        *,
        session: aiohttp.ClientSession | None = None,
        endpoint_override: str | None = None,
        model_override: str | None = None,
        timeout_s: float = 4.0,
    ) -> str:
        """1-token JEV semantic gate deciding whether a prompt truly needs ApexForge (~2-3 min compute).

        Returns:
          - "architecture_design" (only on explicit 'B')
          - "strategy_economic"   (only on explicit 'C')
          - "none"                (on 'A', ambiguity, timeout, or error — strict fail-safe!)
        """
        txt = (prompt or "").strip()
        if not txt:
            return "none"
        # Fast-path Tier-1 native PHOTON-JEV v2 apexforge_head (~2ms local, 0/566 FP, zero LLM call!)
        if os.environ.get("APEX_PHOTON_APEXFORGE_HEAD", "1").strip().lower() not in ("0", "false", "no", "off"):
            try:
                _pclf = self._ensure_photon_classifier()
                if _pclf is not None and bool(getattr(getattr(_pclf, "config", None), "apexforge_enabled", False)):
                    _pres = _pclf.classify_messages([{"role": "user", "content": txt}])
                    _mode = str(_pres.get("apexforge_creation_mode") or "none").strip()
                    if _mode in ("architecture_design", "strategy_economic", "none"):
                        return _mode
            except Exception:
                pass
        target_ep = (endpoint_override or self.endpoint or "").rstrip("/")
        if not target_ep:
            return "none"
        target_model = (model_override or "").strip() or (
            os.environ.get("APEXSWARM_INTENT_MODEL") or os.environ.get("APEXSWARM_FAST_MODEL") or self.model
        )
        if not target_model or target_model.lower() == "d3":
            return "none"

        cache: OrderedDict[str, str] = getattr(self, "_ce_cache", None)  # type: ignore[assignment]
        if cache is None:
            cache = OrderedDict()
            self._ce_cache = cache  # type: ignore[attr-defined]
        ck = hashlib.sha256(f"{target_model}::{txt[:1800]}".encode("utf-8")).hexdigest()
        cached = cache.get(ck)
        if cached is not None:
            cache.move_to_end(ck)
            return cached

        sys_prompt = "You are a strict compute-budget gatekeeper. Reply with ONLY ONE letter (A, B, or C). No explanation."
        suffix = (
            "\n\nDecide whether the user request above truly requires a heavy multi-family 4-stage evolutionary "
            "design tournament (~2-3 min compute), OR should be answered normally by the standard swarm:\n"
            "A = STANDARD (DEFAULT — choose A whenever in doubt!):\n"
            "  - Explanations, summaries, definitions, conceptual Q&A, 'what is', 'how does X work'\n"
            "  - Brief comparisons ('X vs Y', 'compare briefly', 'which architecture do you recommend?')\n"
            "  - Simple/single-axis advice, quick follow-up questions, short checklists, moderate tasks\n"
            "  - Executable code/algorithm implementation, debugging, diffs, math problems, or HTML5/web apps\n"
            "B = DEEP_ARCHITECTURE_FORGE (ONLY for high-stakes, multi-constraint greenfield systems/architecture design):\n"
            "  - User explicitly asks to DESIGN/ARCHITECT a complex system, platform, distributed engine, or migration\n"
            "    under MULTIPLE competing hard constraints (throughput/latency/RAM budgets, partition/failover, residency, sizing/cost).\n"
            "C = DEEP_STRATEGY_FORGE (ONLY for high-stakes, multi-constraint executive/business/product strategy):\n"
            "  - User explicitly asks to FORMULATE a comprehensive strategy, turnaround, roadmap, or pricing model\n"
            "    under MULTIPLE competing economic/operational constraints (unit economics, runway/burn, scenarios, kill-criteria, risk matrix).\n"
            "When unsure, ALWAYS reply A. Reply with ONE letter (A, B, or C):"
        )
        url = (
            target_ep
            if target_ep.endswith("/chat/completions")
            else (f"{target_ep}/chat/completions" if target_ep.endswith("/v1") else f"{target_ep}/v1/chat/completions")
        )
        payload = {
            "model": target_model,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": f"User request:\n{txt[:1400]}{suffix}"},
            ],
            "max_tokens": 1,
            "temperature": 0.0,
            "reasoning_effort": "none",
            "chat_template_kwargs": {"enable_thinking": False},
        }
        own_sess = session is None
        sess = session or aiohttp.ClientSession()
        verdict = "none"
        try:
            async with sess.post(
                url,
                json=payload,
                headers={"Connection": "close"},
                timeout=aiohttp.ClientTimeout(total=timeout_s),
            ) as resp:
                if resp.status == 200:
                    data = await resp.json()
                    ch0 = (data.get("choices") or [{}])[0]
                    raw = str((ch0.get("message") or {}).get("content") or "").strip().upper()
                    letter = raw[0] if raw and (len(raw) == 1 or raw[1] in (".", ")", ":", " ", "\n", "\t")) else ""
                    verdict = {"B": "architecture_design", "C": "strategy_economic"}.get(letter, "none")
        except Exception:
            verdict = "none"
        finally:
            if own_sess:
                await sess.close()

        cache[ck] = verdict
        cache.move_to_end(ck)
        while len(cache) > self.cache_size:
            cache.popitem(last=False)
        return verdict
