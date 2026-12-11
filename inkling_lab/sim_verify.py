"""Domain-agnostic Behavioral Micro-Simulator, Archetype Guard & Formal Invariants.

Production module for ApexSwarm (zero task hardcoding):
  1. Structural Prompt Archetype Classifier & Component-Swarm Bypass:
     Detects tightly coupled stateful protocols, closed-loop controllers, and
     state machines so monolithic stateful designs are not sliced into broken
     multi-class boilerplate.
  2. Formal Numeric & Mathematical Invariant Checker (<5 ms CPU):
     Rejects physically/mathematically impossible structured JSON outputs
     (NaN/Inf, negative variance/std/rmse/makespan/latency/count, out-of-range
     probabilities/rates/coverage) before voting or returning to the user.
  3. SimVerify Behavioral Gate (Executable Micro-Simulators + 5-Tick Trace
     Extraction + Zero-Token AST Micro-Polish):
     For closed-loop controllers and distributed protocols, synthesizes up to 2
     independent executable micro-simulators in the sandbox, rejects vacuous
     simulators via a dummy-stub sanity gate, ranks/promotes candidates on
     dynamic multi-step behavior, extracts a concise 5-tick failure trace for
     surgical repair, and optionally runs <1s zero-token CPU AST micro-polish.
"""

from __future__ import annotations

import ast
import asyncio
from dataclasses import dataclass, field
from enum import Enum
from fractions import Fraction
import json
import math
import os
import re
import time
from typing import Any, Awaitable, Callable, Sequence


# ---------------------------------------------------------------------------
# 1. Structural Prompt Archetype & Component-Swarm Bypass
# ---------------------------------------------------------------------------


class PromptArchetype(str, Enum):
    DISTRIBUTED_PROTOCOL = "distributed_protocol"
    CLOSED_LOOP_CONTROLLER = "closed_loop_controller"
    STATEFUL_SIMULATION = "stateful_simulation"
    GENERAL = "general"


@dataclass(frozen=True)
class PromptContract:
    classes: tuple[str, ...]
    methods: tuple[str, ...]
    functions: tuple[str, ...]
    archetype: PromptArchetype
    bypass_component_swarm: bool
    bypass_reason: str
    cues: tuple[str, ...]


_DISTRIBUTED_CUES = (
    r"\bbyzantine\b",
    r"\bbft\b",
    r"\braft\b",
    r"\bpaxos\b",
    r"\bquorum\b",
    r"\bview[_\s-]?change\b",
    r"\bprepare\b.*\bcommit\b",
    r"\bappend[_\s-]?entries\b",
    r"\brequest[_\s-]?vote\b",
    r"\bon[_\s-]?message\b",
    r"\bon[_\s-]?tick\b",
    r"\bpartition\b.*\b(?:leader|node|replica|quorum)\b",
    r"\bequivocat",
    r"\bconsensus\b",
    r"\breplicated\s+(?:log|kv|state)\b",
)

_CONTROLLER_CUES = (
    r"\bstep\s*\(",
    r"\bon[_\s-]?step\b",
    r"\bselect[_\s-]?action\b",
    r"\bchoose[_\s-]?action\b",
    r"\bdecide\s*\(",
    r"\bobserve\s*\(",
    r"\bupdate\s*\(",
    r"\bcircuit[_\s-]?breaker\b",
    r"\brate[_\s-]?limit(?:er)?\b",
    r"\btoken[_\s-]?bucket\b",
    r"\bsliding[_\s-]?window\b",
    r"\bfeedback\s+loop\b",
    r"\bclosed[_\s-]?loop\b",
    r"\bhysteresis\b",
    r"\btipping\s+point\b",
    r"\bearly[_\s-]?warning\b",
    r"\bdrift\s+detect",
    r"\banomaly\s+detect",
    r"\bbandit\b",
    r"\bpomdp\b",
    r"\bthrottl",
    r"\bbackpressure\b",
    r"\bcongestion\s+control\b",
    r"\bpid\s+controller\b",
    r"\badaptive\s+(?:\w+\s+)?(?:controller|policy|scheduler|throttl|allocator|agent|pricing)",
    r"\bchoose[_\s-]?[a-z]+\s*\(",
    r"\b(?:act|allocate|control)\s*\(",
    r"\bat\s+each\s+(?:discrete\s+)?(?:tick|step|round|epoch|time\s*step)\b",
    r"\bobs\s*=\s*\{",
    r"\bnon[_\s-]?stationary\b",
    r"\b(?:regime[_\s-]?shift|structural\s+break)\b",
    r"\bonline\s+(?:strategic|adaptive|control|decision|pricing|allocation|learning|policy)\b",
    r"\bhidden\s+(?:dynamics|parameters|state|regime|market)\b",
)

_SIMULATION_CUES = (
    r"\bsimulat(?:e|ion|or)\b",
    r"\bdiscrete[_\s-]?event\b",
    r"\bevent[_\s-]?loop\b",
    r"\bstate[_\s-]?machine\b",
    r"\border[_\s-]?book\b",
    r"\bmatching[_\s-]?engine\b",
    r"\bscheduler\b",
    r"\bworkflow[_\s-]?engine\b",
)

_CLASS_RE = re.compile(
    r"(?:class\s+([A-Z][A-Za-z0-9_]{1,40})\b|`([A-Z][A-Za-z0-9_]{1,40})\s*\(|implement\s+(?:a\s+|the\s+)?(?:class\s+)?`?([A-Z][A-Za-z0-9_]{1,40})`?)"
)
_METHOD_RE = re.compile(r"\b(?:def\s+|method\s+`?|\.)([a-z_][a-z0-9_]{1,36})\s*\(")
_DEF_RE = re.compile(r"\bdef\s+([a-z_][a-z0-9_]{1,36})\s*\(")

_IGNORE_CLASSES = {
    "Any", "Optional", "Union", "List", "Dict", "Tuple", "Set", "Callable", "Sequence",
    "Mapping", "Iterable", "Iterator", "NamedTuple", "TypedDict", "Protocol", "Enum",
    "IntEnum", "BaseModel", "Exception", "ValueError", "TypeError", "KeyError",
    "RuntimeError", "NotImplementedError", "Python", "JSON", "HTTP", "API", "SQL",
    "URL", "UUID", "UTC", "ISO", "README", "TODO", "NOTE", "IMPORTANT", "WARNING",
    "False", "True", "None", "Return", "Input", "Output", "Example", "Constraints",
}


def classify_prompt_archetype(prompt: str) -> tuple[PromptArchetype, tuple[str, ...]]:
    """Classify structural problem archetype purely from prompt text (0 hardcoding)."""
    low = (prompt or "").lower()
    if len(low) < 80:
        return PromptArchetype.GENERAL, ()

    dist_hits = tuple(p for p in _DISTRIBUTED_CUES if re.search(p, low, re.S))
    if len(dist_hits) >= 2:
        return PromptArchetype.DISTRIBUTED_PROTOCOL, dist_hits

    ctrl_hits = tuple(p for p in _CONTROLLER_CUES if re.search(p, low, re.S))
    if len(ctrl_hits) >= 2:
        return PromptArchetype.CLOSED_LOOP_CONTROLLER, ctrl_hits

    sim_hits = tuple(p for p in _SIMULATION_CUES if re.search(p, low, re.S))
    if len(sim_hits) >= 2 and (len(ctrl_hits) >= 1 or len(dist_hits) >= 1):
        return PromptArchetype.STATEFUL_SIMULATION, sim_hits + ctrl_hits + dist_hits

    return PromptArchetype.GENERAL, ()


def should_bypass_component_swarm(
    prompt: str,
    archetype: PromptArchetype | None = None,
    classes: tuple[str, ...] | None = None,
) -> tuple[bool, str]:
    """Return (True, reason) when slicing a tightly coupled state machine hurts reliability."""
    if os.environ.get("APEX_COMPONENT_SWARM_BYPASS", "1").strip().lower() in ("0", "false", "no", "off"):
        return False, ""
    if archetype is None:
        archetype, _ = classify_prompt_archetype(prompt)
    if classes is None:
        found: list[str] = []
        for m in _CLASS_RE.finditer(prompt or ""):
            name = m.group(1) or m.group(2) or m.group(3)
            if name and name not in _IGNORE_CLASSES and name not in found:
                found.append(name)
        classes = tuple(found)
    non_sol = tuple(c for c in classes if c != "Solution")

    if archetype == PromptArchetype.DISTRIBUTED_PROTOCOL and len(non_sol) <= 2:
        return (
            True,
            "monolithic_distributed_protocol (shared state machine breaks under multi-slot slicing)",
        )
    if archetype == PromptArchetype.CLOSED_LOOP_CONTROLLER and len(non_sol) <= 2:
        return (
            True,
            "tightly_coupled_online_controller (single coherent policy class beats multi-slot slicing)",
        )
    if archetype == PromptArchetype.STATEFUL_SIMULATION and len(non_sol) <= 1:
        return (
            True,
            "single_class_stateful_simulation (coupled state transitions belong in one cohesive class)",
        )
    return False, ""


def extract_prompt_contract(prompt: str) -> PromptContract:
    archetype, cues = classify_prompt_archetype(prompt)
    classes: list[str] = []
    for m in _CLASS_RE.finditer(prompt or ""):
        name = m.group(1) or m.group(2) or m.group(3)
        if name and name not in _IGNORE_CLASSES and name not in classes:
            classes.append(name)
    methods: list[str] = []
    for m in _METHOD_RE.finditer(prompt or ""):
        name = m.group(1)
        if name and name not in {"init", "print", "dict", "list", "set", "len", "sum", "max", "min", "float", "int", "str"} and name not in methods:
            methods.append(name)
    funcs: list[str] = []
    for m in _DEF_RE.finditer(prompt or ""):
        name = m.group(1)
        if name and not name.startswith("__") and name not in funcs:
            funcs.append(name)
    cls_tuple = tuple(classes)
    bypass, reason = should_bypass_component_swarm(prompt, archetype, cls_tuple)
    return PromptContract(
        classes=cls_tuple,
        methods=tuple(methods),
        functions=tuple(funcs),
        archetype=archetype,
        bypass_component_swarm=bypass,
        bypass_reason=reason,
        cues=cues,
    )


# ---------------------------------------------------------------------------
# 2. Domain-Agnostic Formal & Mathematical Invariants (<5 ms CPU)
# ---------------------------------------------------------------------------

# Strictly unambiguous probability/metric keys bounded in [0, 1].
# Deliberately excludes ambiguous keys like "rate" (growth_rate=-0.05) or "ratio" (sharpe_ratio=2.4).
_PROB_KEY_RE = re.compile(
    r"(?:^|_)(?:prob|probability|p_win|win_prob|p_success|p_fail|p_hit|confidence|"
    r"accuracy|precision|recall|f1|f1_score|fpr|tpr|auc|roc_auc|coverage)(?:$|_)"
)

# Strictly unambiguous non-negative physical/statistical quantities (>= 0).
# Deliberately excludes delta/change/profit/gain/error/score/balance/temp.
_NONNEG_KEY_RE = re.compile(
    r"(?:^|_)(?:var|variance|std|stddev|stdev|mse|rmse|mae|brier|makespan|"
    r"latency|latency_ms|wall_sec|elapsed_s|expected_time|distance|count|num_steps|total_steps)(?:$|_)"
)

# Exclude signed derivative/difference suffixes even if a base term appears (e.g. latency_delta, count_diff).
_SIGNED_DIFF_KEY_RE = re.compile(
    r"(?:^|_)(?:delta|diff|change|gain|improvement|reduction|savings|offset|shift|bias|skew|margin)(?:$|_)"
)

_RATIONAL_RE = re.compile(r"^\s*-?\d+(?:/\d+)?\s*$")


def is_formal_invariants_enabled() -> bool:
    return os.environ.get("APEX_FORMAL_INVARIANTS", "1").strip().lower() not in ("0", "false", "no", "off")


def _parse_numeric(val: Any) -> float | None:
    if isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return float(val)
    if isinstance(val, str) and _RATIONAL_RE.match(val):
        try:
            return float(Fraction(val.strip()))
        except (ValueError, ZeroDivisionError):
            return None
    return None


def check_structured_math_invariants(
    payload: Any, *, require_rationals: bool = False
) -> tuple[bool, list[str]]:
    """Verify generic physical & mathematical invariants on a structured JSON payload."""
    violations: list[str] = []

    def _walk(obj: Any, path: str) -> None:
        if isinstance(obj, dict):
            if not obj and path == "$":
                violations.append("root_empty_dict")
            for k, v in obj.items():
                key_low = str(k).lower()
                child_path = f"{path}.{k}"
                num = _parse_numeric(v)
                if num is not None:
                    if not math.isfinite(num):
                        violations.append(f"{child_path}: non-finite value {v!r}")
                    elif not _SIGNED_DIFF_KEY_RE.search(key_low):
                        if _PROB_KEY_RE.search(key_low):
                            # Allow percentages if key explicitly indicates pct/percent
                            hi = 100.0 if ("pct" in key_low or "percent" in key_low) else 1.0
                            if not (-1e-9 <= num <= hi + 1e-9):
                                violations.append(f"{child_path}: probability/metric out of [0,{int(hi)}] ({v!r})")
                        elif _NONNEG_KEY_RE.search(key_low) and num < -1e-9:
                            violations.append(f"{child_path}: non-negative quantity is negative ({v!r})")
                if isinstance(v, str) and "/" in v and require_rationals:
                    try:
                        f = Fraction(v.strip())
                        if f.denominator <= 0:
                            violations.append(f"{child_path}: non-positive denominator ({v!r})")
                    except (ValueError, ZeroDivisionError):
                        violations.append(f"{child_path}: invalid rational string ({v!r})")
                if isinstance(v, (dict, list)):
                    _walk(v, child_path)
        elif isinstance(obj, list):
            for idx, item in enumerate(obj):
                _walk(item, f"{path}[{idx}]")

    if payload is None:
        return False, ["payload_is_none"]
    _walk(payload, "$")
    return len(violations) == 0, violations


# ---------------------------------------------------------------------------
# 3. Executable Behavioral Micro-Simulator + Trace Extraction + AST Micro-Polish
# ---------------------------------------------------------------------------

SIM_RESULT_SENTINEL = "__APEX_SIM_VERIFY_JSON__="


_BLIND_DYNAMICS_CUES = (
    r"\bunknown\s+(?:parameters|dynamics|regime|hidden|elasticity|environment|transition|model)\b",
    r"\bhidden\s+(?:parameters|dynamics|regime|state|market|tipping|bifurcation)\b",
    r"\bblind\b.*\b(?:control|oracle|world|dynamics|regime|pricing|tipping|sensor)\b",
    r"\bnon[\s-]?stationary\b.*\b(?:adversar|demand|pricing|regime|shift|break|dynamics)\b",
    r"\bstructural\s+break\b",
    r"\btipping\s+point\b",
    r"\buncalibrated\s+sensor\b",
)


def is_blind_unknown_dynamics(prompt: str, archetype: PromptArchetype | None = None) -> bool:
    """Return True when a closed-loop problem hides its true world physics (blind oracle).

    For such problems, synthetic micro-simulators cannot know the hidden ground-truth
    parameters; mutating a working adaptive policy for multiple rounds to chase 0.99 on
    a hallucinated synthetic curve causes severe synthetic-oracle overfitting!
    Instead, synthetic sims act strictly as crash/safety/no-op sanity gates.
    """
    arch = archetype if archetype is not None else classify_prompt_archetype(prompt)[0]
    if arch == PromptArchetype.DISTRIBUTED_PROTOCOL:
        return False
    low = (prompt or "").lower()
    hits = sum(1 for p in _BLIND_DYNAMICS_CUES if re.search(p, low, re.S))
    return hits >= 1


def is_sim_verify_enabled() -> bool:
    """Default ON in production for stateful/closed-loop/protocol prompts; skipped in unit tests unless forced."""
    if os.environ.get("APEX_SIM_VERIFY", "1").strip().lower() in ("0", "false", "no", "off"):
        return False
    if os.environ.get("PYTEST_CURRENT_TEST") and os.environ.get(
        "APEX_FORCE_SIM_VERIFY", ""
    ).strip().lower() not in ("1", "true", "yes"):
        return False
    return True


@dataclass
class SimEvalResult:
    ok: bool
    score: float
    hard_ok: bool
    trace: str
    error: str
    elapsed_ms: float
    metrics: dict[str, float] = field(default_factory=dict)
    series: dict[str, list[float]] = field(default_factory=dict)
    witnesses: list[dict[str, Any]] = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""



def build_simulator_prompt(prompt: str, archetype: PromptArchetype, angle_idx: int) -> str:
    """Build a domain-agnostic SimVerify v2 Adversarial Multi-World Stress Matrix simulator (<135 LOC)."""
    focus = (
        "adversarial multi-world stress matrix: 5-6 diverse regimes with shifted unknown parameters, "
        "unannounced mid-episode structural breaks, reactive adversaries, or fault injection (leader crash / partition / Byzantine flood)"
        if angle_idx == 0
        else "worst-case tail stability & falsification: healthy no-failure confounder worlds (strict 0 false positives), "
        "extreme out-of-distribution parameter shifts, and long-horizon safety/lock-in prevention"
    )
    extra = (
        "For distributed protocols, test at least 4 distinct fault worlds: (1) happy path, (2) double leader crash, "
        "(3) Byzantine view-change flood/equivocation, and (4) asymmetric partition with packet drop/reorder. "
        "Set `hard_ok = False` and cap `score <= 0.20` on ANY conflicting commit/safety violation or happy-path stall; "
        "record the first 5 failing ticks (tick, node, view/term, msg_type, decided) in `trace`."
        if archetype == PromptArchetype.DISTRIBUTED_PROTOCOL
        else "For closed-loop controllers/non-stationary/blind-oracle tasks, run 5-6 distinct randomized worlds with DIFFERENT hidden parameters "
        "(including mid-episode structural break at t*, reactive competitor or sensor bias, and a healthy benign regime). "
        "Score strictly via `0.5 * mean(world_scores) + 0.5 * mean(sorted(world_scores)[:2])` (worst-2 quartile stress!). "
        "Set `hard_ok = False` and cap `score <= 0.20` if irreversible collapse/lock-in, false alarm on healthy regime, NaN/Inf, or hardcoded-constant failure occurs; "
        "include a compact 5-step failing state trace in `trace`."
    )
    return (
        "Write a concise, self-contained Python 3 Adversarial Multi-World behavioral micro-simulator (<135 lines, pure stdlib only; no time/os/sys) "
        "that will be appended AFTER a candidate implementation of the problem below.\n"
        f"Focus on: {focus}.\n"
        f"{extra}\n"
        "Requirements:\n"
        "1. Do NOT redefine the candidate's classes or functions — call the candidate's exact API directly.\n"
        "2. Run 4-6 deterministic multi-step adversarial worlds (fixed random.Random seeds) designed to SEPARATE robust adaptive algorithms from naive/brittle heuristics.\n"
        "3. Compute a normalized float `score` in [0.0, 1.0] (fusing mean + worst-2 regime performance), boolean `hard_ok` (True iff all safety/no-crash/no-lockin/no-FP invariants hold), "
        "and a compact string `trace` (<= 350 chars) describing the worst failing world & first failing ticks.\n"
        "4. A trivial stub / constant no-op candidate MUST score < 0.30.\n"
        f"5. Print EXACTLY one final line: `{SIM_RESULT_SENTINEL}` + json.dumps({{\"score\": ..., \"hard_ok\": ..., \"trace\": ..., \"metrics\": {{...}}}}).\n"
        "Output ONLY valid Python code inside ```python ... ```.\n\n"
        f"<problem>\n{prompt[:5500]}\n</problem>"
    )


def _extract_python_code(text: str) -> str:
    if not text:
        return ""
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.S | re.I)
    if m:
        return max(m, key=len).strip()
    return text.strip()


def _coerce_metrics_dict(raw_metrics: Any) -> dict[str, float]:
    out: dict[str, float] = {}
    if not isinstance(raw_metrics, dict):
        return out
    for k, v in raw_metrics.items():
        if isinstance(v, bool):
            continue
        if isinstance(v, (int, float)) and math.isfinite(float(v)):
            out[str(k)] = float(v)
    return out


def _coerce_series_dict(raw_series: Any) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {}
    if not isinstance(raw_series, dict):
        return out
    for k, seq in raw_series.items():
        if not isinstance(seq, (list, tuple)) or not seq:
            continue
        vals: list[float] = []
        for item in seq[:256]:
            if isinstance(item, bool):
                continue
            if isinstance(item, (int, float)):
                vals.append(float(item))
        if vals:
            out[str(k)] = vals
    return out


def parse_sim_output(stdout: str, stderr: str, returncode: int, elapsed_ms: float) -> SimEvalResult:
    out_trim = (stdout or "")[-4000:]
    err_trim = (stderr or "")[-2000:]
    if returncode != 0:
        err = (stderr or stdout or f"exit_code={returncode}").strip()[-320:]
        return SimEvalResult(
            False, 0.0, False, "", err, elapsed_ms,
            stdout=out_trim, stderr=err_trim,
        )
    for line in reversed((stdout or "").splitlines()):
        if SIM_RESULT_SENTINEL in line:
            raw = line.split(SIM_RESULT_SENTINEL, 1)[1].strip()
            try:
                d = json.loads(raw)
                score = float(d.get("score", 0.0))
                if not math.isfinite(score):
                    score = 0.0
                score = max(0.0, min(1.0, score))
                hard_ok = bool(d.get("hard_ok", score >= 0.5))
                trace = str(d.get("trace") or "")[:800]
                metrics = _coerce_metrics_dict(d.get("metrics"))
                series = _coerce_series_dict(d.get("series"))
                raw_w = d.get("witnesses") or d.get("failures") or []
                witnesses = [w for w in raw_w if isinstance(w, dict)][:12] if isinstance(raw_w, list) else []
                return SimEvalResult(
                    True, score, hard_ok, trace, "", elapsed_ms,
                    metrics=metrics, series=series, witnesses=witnesses,
                    stdout=out_trim, stderr=err_trim,
                )
            except Exception as exc:
                return SimEvalResult(
                    False, 0.0, False, "", f"json_parse_error: {exc}", elapsed_ms,
                    stdout=out_trim, stderr=err_trim,
                )
    return SimEvalResult(
        False, 0.0, False, "", "missing_sim_sentinel", elapsed_ms,
        stdout=out_trim, stderr=err_trim,
    )


def build_dummy_stub_for_candidate(candidate_code: str) -> str:
    """Synthesize a minimal API-compatible no-op stub from a real candidate's AST for sanity-gating simulators."""
    try:
        tree = ast.parse(candidate_code)
    except SyntaxError:
        return ""
    lines: list[str] = ["from typing import Any"]
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            lines.append(f"class {node.name}:")
            methods = [n for n in node.body if isinstance(n, ast.FunctionDef)]
            if not methods:
                lines.append("    pass")
            else:
                for fn in methods:
                    if fn.name == "__init__":
                        lines.append("    def __init__(self, *args, **kwargs): pass")
                    else:
                        lines.append(f"    def {fn.name}(self, *args, **kwargs): return None")
        elif isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            lines.append(f"def {node.name}(*args, **kwargs): return None")
    return "\n".join(lines) + "\n"


def run_simulator_sync(
    candidate_code: str,
    sim_code: str,
    executor: Callable[..., Any],
    *,
    timeout: int = 4,
) -> SimEvalResult:
    """Execute `candidate_code + sim_code` inside the given sandbox executor."""
    combined = f"{candidate_code}\n\n# --- APEX SIM VERIFY ---\n{sim_code}\n"
    t0 = time.perf_counter()
    try:
        proc = executor(combined, timeout=timeout)
    except Exception as exc:
        return SimEvalResult(False, 0.0, False, "", f"exec_error: {exc}", (time.perf_counter() - t0) * 1000.0)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    rc = int(getattr(proc, "returncode", -1))
    out = str(getattr(proc, "stdout", "") or "")
    err = str(getattr(proc, "stderr", "") or "")
    return parse_sim_output(out, err, rc, dt_ms)


def sanity_gate_simulator(
    sim_code: str,
    reference_candidate: str,
    executor: Callable[..., Any],
    *,
    timeout: int = 4,
) -> tuple[bool, str]:
    """Reject syntactically invalid, broken, or vacuous simulators (must fail dummy stub < 0.45)."""
    if not sim_code or SIM_RESULT_SENTINEL not in sim_code:
        return False, "missing_sentinel"
    try:
        ast.parse(sim_code)
    except SyntaxError as exc:
        return False, f"sim_syntax_error:{exc.msg}"

    # 1. Must execute cleanly against the real reference candidate (no NameError/ImportError in simulator itself)
    ref_res = run_simulator_sync(reference_candidate, sim_code, executor, timeout=timeout)
    if not ref_res.ok:
        return False, f"sim_runtime_error:{ref_res.error[:120]}"

    # 2. Must NOT vacuously pass a trivial no-op stub
    stub = build_dummy_stub_for_candidate(reference_candidate)
    if stub:
        stub_res = run_simulator_sync(stub, sim_code, executor, timeout=timeout)
        if stub_res.ok and stub_res.score >= 0.45 and stub_res.hard_ok:
            return False, f"vacuous_sim_passed_stub(score={stub_res.score:.2f})"
    return True, "ok"


# ---------------------------------------------------------------------------
# 3b. Rich Counterexample Diagnostic Engine (Numeric Failure Signatures)
# ---------------------------------------------------------------------------


@dataclass
class FailureWitness:
    seed: int | str | None = None
    scenario: str = ""
    step: int | None = None
    expected: str = ""
    actual: str = ""
    detail: str = ""

    def format_compact(self) -> str:
        parts: list[str] = []
        if self.scenario:
            parts.append(f"scenario={self.scenario}")
        if self.seed is not None:
            parts.append(f"seed={self.seed}")
        if self.step is not None:
            parts.append(f"step={self.step}")
        if self.expected or self.actual:
            parts.append(f"expected={self.expected or '?'} vs actual={self.actual or '?'}")
        if self.detail:
            parts.append(self.detail)
        return " | ".join(parts)


@dataclass
class SimCounterexampleTrace:
    score: float
    hard_ok: bool
    archetype: str = PromptArchetype.GENERAL.value
    failure_modes: list[str] = field(default_factory=list)
    collapse_step: int | None = None
    monotonic_decay_detected: bool = False
    floor_pinned: bool = False
    zero_action_deadlock: bool = False
    constant_action_detected: bool = False
    divergence_detected: bool = False
    metrics: dict[str, float] = field(default_factory=dict)
    witnesses: list[FailureWitness] = field(default_factory=list)
    raw_traces: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    prev_score: float | None = None
    delta_vs_prev: float | None = None
    metric_deltas: dict[str, float] = field(default_factory=dict)

    def summary(self) -> str:
        modes = ",".join(self.failure_modes) if self.failure_modes else "none"
        step_s = f" step={self.collapse_step}" if self.collapse_step is not None else ""
        delta_s = f" delta={self.delta_vs_prev:+.3f}" if self.delta_vs_prev is not None else ""
        return f"score={self.score:.3f} hard_ok={self.hard_ok}{delta_s}{step_s} modes=[{modes}]"


_KV_NUM_RE = re.compile(
    r"\b([a-zA-Z][a-zA-Z0-9_]{1,28})\s*=\s*(-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
)
_INLINE_SERIES_RE = re.compile(
    r"\b([a-zA-Z][a-zA-Z0-9_]{1,24})\s*=\s*\[\s*(-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){2,})\s*\]"
)
_TICK_SERIES_RE = re.compile(
    r"(?:\b(?:t|tick|step)\s*=?\s*(\d+))[^;\n]{0,40}?\b([a-zA-Z][a-zA-Z0-9_]{1,20})\s*=\s*(-?\d+(?:\.\d+)?)"
)
_STEP_MENTION_RE = re.compile(
    r"(?:\b(?:at\s+)?(?:t|tick|step)\s*=?\s*(\d+)|\bafter\s+(\d+)\s+(?:ticks?|steps?)\b)",
    re.I,
)
_SEED_RE = re.compile(r"\bseed\s*=?\s*(\d+)\b", re.I)
_SCENARIO_RE = re.compile(r"(?:\[([A-Za-z0-9_\-]{2,36})\]|\b(S\d+(?:_[A-Za-z0-9_]+)?)(?=[:\s]))")
_EXP_ACT_RE = re.compile(
    r"expected\s+([^,;\n|]{1,60}?)(?:,\s*|\s+)(?:got|actual(?:=|\s+))\s*([^;\n|]{1,60})",
    re.I,
)
_ACT_EXP_RE = re.compile(
    r"([a-zA-Z_][a-zA-Z0-9_]*\s*=\s*\[[^\]]{1,60}\]|actual\s*=\s*[^,;\n|]{1,40})\s+expected\s+([^;\n|]{1,60})",
    re.I,
)

_COLLAPSE_TEXT_RE = re.compile(
    r"(?:collaps|floor\s*=?\s*\d|pinned\s+at|self[-_\s]?throttl|shed\s+to\s+0?\.\d|cap_min|monotonic\s+decay|ema\s+collapse)",
    re.I,
)
_DEADLOCK_TEXT_RE = re.compile(
    r"(?:deadlock|stalled|no\s+terminal\s+action|0\s+probes|zero\s+probe|probe_gain\s*=?\s*0(?:\.0+)?\b|"
    r"probes?\s*=?\s*0(?:\.0+)?\b|gain\s*=?\s*0(?:\.0+)?\b|no\s+leader|0/\d+\s+decided|"
    r"decided\s*=\s*\[\s*None|undecided|never\s+decided|constant\s+action)",
    re.I,
)
_DIVERGENCE_TEXT_RE = re.compile(
    r"(?:diverg|oscillat|livelock|runaway|blow\s*up|\bnan\b|\binf\b|view\s*\d+\s*->\s*\d+)",
    re.I,
)
_FP_TEXT_RE = re.compile(
    r"(?:\bfp\s+at\b|healthy_fp|false\s+positive|false\s+alarm|healthy\s+world.*alarm)",
    re.I,
)
_CONSENSUS_TEXT_RE = re.compile(
    r"(?:quorum|equivocat|split[-\s]?brain|stale\s+(?:term|view)|forged|locked_value|invalid\s+qc|"
    r"no\s+leader|expected\s+1\s+leader|partition|kv\s+mismatch|byzantine|view\s+change)",
    re.I,
)
_EXC_TEXT_RE = re.compile(
    r"(?:Traceback|SyntaxError|AttributeError|TypeError|ValueError|KeyError|IndexError|"
    r"ZeroDivisionError|NameError|ModuleNotFoundError|RuntimeError|AssertionError|exec_error|exit_code=)",
)
_ACTION_SERIES_KEY_RE = re.compile(
    r"(?:action|probe|decision|choice|cmd|vote|alert)",
    re.I,
)
_IGNORE_METRIC_KEYS = {"score", "worst", "seed", "t", "tick", "step", "exit_code", "line"}


def _analyze_numeric_series(
    series_map: dict[str, list[float]],
) -> tuple[bool, bool, bool, bool, int | None]:
    """Inspect trajectory arrays for monotonic decay, floor pinning, constant action, and divergence."""
    monotonic_decay = False
    floor_pinned = False
    constant_action = False
    divergence = False
    earliest_step: int | None = None

    for key, vals in series_map.items():
        if len(vals) < 3:
            continue
        # 1. Divergence / NaN / Inf / unbounded explosion
        for idx, v in enumerate(vals):
            if not math.isfinite(v):
                divergence = True
                earliest_step = idx if earliest_step is None else min(earliest_step, idx)
                break
        finite_vals = [v for v in vals if math.isfinite(v)]
        if len(finite_vals) < 3:
            continue

        start_v = finite_vals[0]
        end_v = finite_vals[-1]
        min_v = min(finite_vals)
        max_v = max(finite_vals)
        span = max_v - min_v

        if abs(start_v) > 1e-6 and abs(end_v) > 5.0 * abs(start_v) and max_v > 5.0 * abs(start_v):
            divergence = True
            for idx, v in enumerate(finite_vals):
                if abs(v) > 3.0 * abs(start_v):
                    earliest_step = idx if earliest_step is None else min(earliest_step, idx)
                    break

        # 2. Constant action / zero-action deadlock on action/probe series
        if len(finite_vals) >= 4 and span <= 1e-9:
            if _ACTION_SERIES_KEY_RE.search(key) or all(abs(v) <= 1e-9 for v in finite_vals):
                constant_action = True
                if earliest_step is None:
                    earliest_step = 0

        # 3. Monotonic decay & floor pinning (classic EMA / self-throttling collapse)
        diffs = [finite_vals[i + 1] - finite_vals[i] for i in range(len(finite_vals) - 1)]
        non_inc = sum(1 for d in diffs if d <= 1e-9)
        strict_dec = sum(1 for d in diffs if d < -1e-9)
        steep_collapse = start_v > 1e-6 and end_v <= 0.55 * start_v and strict_dec >= 2 and (non_inc / len(diffs)) >= 0.75
        steady_decay = start_v > 1e-6 and end_v <= 0.78 * start_v and strict_dec >= 3 and (non_inc / len(diffs)) >= 0.80
        if steep_collapse or steady_decay:
            monotonic_decay = True
            thresh_v = 0.65 * start_v if steep_collapse else 0.85 * start_v
            for idx, v in enumerate(finite_vals):
                if v <= thresh_v:
                    earliest_step = idx if earliest_step is None else min(earliest_step, idx)
                    break

        # Floor pinning: last >=2 steps stuck at minimum well below start
        if (
            start_v > 1e-6
            and len(finite_vals) >= 4
            and min_v <= 0.45 * start_v
            and abs(finite_vals[-1] - min_v) <= 1e-6
            and abs(finite_vals[-2] - min_v) <= 1e-6
        ):
            floor_pinned = True
            for idx, v in enumerate(finite_vals):
                if abs(v - min_v) <= 1e-6:
                    earliest_step = idx if earliest_step is None else min(earliest_step, idx)
                    break

    return monotonic_decay, floor_pinned, constant_action, divergence, earliest_step


def _extract_inline_series(text: str) -> dict[str, list[float]]:
    series: dict[str, list[float]] = {}
    for m in _INLINE_SERIES_RE.finditer(text or ""):
        k = m.group(1)
        try:
            vals = [float(x.strip()) for x in m.group(2).split(",")]
            if len(vals) >= 3:
                series[k] = vals
        except ValueError:
            continue
    tick_buckets: dict[str, list[tuple[int, float]]] = {}
    for m in _TICK_SERIES_RE.finditer(text or ""):
        try:
            t = int(m.group(1))
            k = m.group(2)
            v = float(m.group(3))
        except ValueError:
            continue
        tick_buckets.setdefault(k, []).append((t, v))
    for k, pairs in tick_buckets.items():
        if len(pairs) >= 3 and k not in series:
            pairs.sort(key=lambda item: item[0])
            series[k] = [v for _, v in pairs]
    return series


def _parse_witnesses_from_text(text: str) -> list[FailureWitness]:
    witnesses: list[FailureWitness] = []
    if not text:
        return witnesses
    segments = [seg.strip() for seg in re.split(r"[\n|]+", text) if seg.strip()]
    for seg in segments:
        if SIM_RESULT_SENTINEL in seg:
            continue
        seed_m = _SEED_RE.search(seg)
        scen_m = _SCENARIO_RE.search(seg)
        step_m = _STEP_MENTION_RE.search(seg)
        exp_m = _EXP_ACT_RE.search(seg)
        act_m = _ACT_EXP_RE.search(seg) if not exp_m else None
        low_seg = seg.lower()
        is_interesting = bool(
            seed_m
            or scen_m
            or step_m
            or exp_m
            or act_m
            or "fail" in low_seg
            or "invariant" in low_seg
            or "deadlock" in low_seg
            or "collapse" in low_seg
            or "error" in low_seg
            or "fp " in low_seg
        )
        if not is_interesting:
            continue
        seed_val: int | None = int(seed_m.group(1)) if seed_m else None
        scen_val = (scen_m.group(1) or scen_m.group(2)) if scen_m else ""
        step_val: int | None = None
        if step_m:
            raw_step = step_m.group(1) or step_m.group(2)
            if raw_step is not None:
                step_val = int(raw_step)
        expected = ""
        actual = ""
        if exp_m:
            expected = exp_m.group(1).strip()
            actual = exp_m.group(2).strip()
        elif act_m:
            actual = act_m.group(1).strip()
            expected = act_m.group(2).strip()
        witnesses.append(
            FailureWitness(
                seed=seed_val,
                scenario=scen_val,
                step=step_val,
                expected=expected,
                actual=actual,
                detail=seg[:220],
            )
        )
        if len(witnesses) >= 8:
            break
    return witnesses


def extract_counterexample_trace(
    results: SimEvalResult | Sequence[SimEvalResult],
    *,
    archetype: PromptArchetype | str = PromptArchetype.GENERAL,
    prev_trace: SimCounterexampleTrace | None = None,
) -> SimCounterexampleTrace:
    """Extract exact numeric failure signatures, witnesses, and deltas from simulator results."""
    res_list = [results] if isinstance(results, SimEvalResult) else list(results)
    arch_str = (
        archetype.value
        if isinstance(archetype, PromptArchetype)
        else str(archetype or PromptArchetype.GENERAL.value)
    )
    if not res_list:
        return SimCounterexampleTrace(
            score=0.0,
            hard_ok=False,
            archetype=arch_str,
            failure_modes=["no_simulator_results"],
        )

    scores = [r.score if r.ok else 0.0 for r in res_list]
    mean_score = sum(scores) / len(scores)
    hard_all = all(r.ok and r.hard_ok for r in res_list)

    merged_metrics: dict[str, float] = {}
    merged_series: dict[str, list[float]] = {}
    witnesses: list[FailureWitness] = []
    raw_traces: list[str] = []
    errors: list[str] = []
    text_blobs: list[str] = []

    for r in res_list:
        if r.trace:
            raw_traces.append(r.trace[:500])
            text_blobs.append(r.trace)
        if r.error:
            errors.append(r.error[:320])
            text_blobs.append(r.error)
        if r.stdout:
            non_sentinel = "\n".join(
                ln for ln in r.stdout.splitlines() if SIM_RESULT_SENTINEL not in ln
            )
            if non_sentinel.strip():
                text_blobs.append(non_sentinel)
        if r.stderr:
            text_blobs.append(r.stderr)

        for k, v in (r.metrics or {}).items():
            merged_metrics[k] = float(v)
        for k, seq in (r.series or {}).items():
            merged_series[k] = list(seq)
        for w in (r.witnesses or []):
            witnesses.append(
                FailureWitness(
                    seed=w.get("seed"),
                    scenario=str(w.get("scenario") or ""),
                    step=int(w["step"]) if isinstance(w.get("step"), (int, float)) else None,
                    expected=str(w.get("expected") or ""),
                    actual=str(w.get("actual") or ""),
                    detail=str(w.get("detail") or w.get("message") or "")[:220],
                )
            )

    combined_text = "\n".join(text_blobs)

    # Extract key=value numeric metrics from text if not already structured
    for m in _KV_NUM_RE.finditer(combined_text):
        k = m.group(1)
        if k.lower() in _IGNORE_METRIC_KEYS:
            continue
        try:
            v = float(m.group(2))
        except ValueError:
            continue
        if math.isfinite(v) and k not in merged_metrics:
            merged_metrics[k] = v

    # Extract inline numeric trajectories from text
    for k, seq in _extract_inline_series(combined_text).items():
        merged_series.setdefault(k, seq)

    # Parse textual witnesses if structured witnesses were absent
    if not witnesses:
        witnesses = _parse_witnesses_from_text(combined_text)

    # Analyze trajectories
    mono_decay, floor_pin, const_act, div_series, series_step = _analyze_numeric_series(merged_series)

    # Detect failure modes
    modes: list[str] = []
    if errors or _EXC_TEXT_RE.search(combined_text):
        modes.append("runtime_exception")

    collapse_by_text = bool(_COLLAPSE_TEXT_RE.search(combined_text))
    if mono_decay or floor_pin or collapse_by_text:
        modes.append("monotonic_collapse_or_floor_pinning")
        if collapse_by_text and ("floor" in combined_text.lower() or "cap_min" in combined_text.lower()):
            floor_pin = True

    zero_metric_deadlock = any(
        (
            k.lower()
            in (
                "probe_gain",
                "probes",
                "probe_count",
                "actions",
                "action_count",
                "decided_count",
                "leaders_elected",
            )
            and abs(v) <= 1e-9
        )
        for k, v in merged_metrics.items()
    )
    deadlock_by_text = bool(_DEADLOCK_TEXT_RE.search(combined_text))
    all_zero_series = any(
        len(seq) >= 4 and all(math.isfinite(v) and abs(v) <= 1e-9 for v in seq)
        for seq in merged_series.values()
    )
    const_is_deadlock = bool(const_act and (all_zero_series or not hard_all or mean_score < 0.85))
    zero_action_deadlock = bool(zero_metric_deadlock or deadlock_by_text or const_is_deadlock)
    if zero_action_deadlock:
        modes.append("zero_action_or_deadlock")

    div_detected = bool(div_series or _DIVERGENCE_TEXT_RE.search(combined_text))
    if div_detected:
        modes.append("divergence_or_oscillation")

    fp_metric = any(
        (("fp" in k.lower() or "false_pos" in k.lower() or "false_alarm" in k.lower()) and v > 0.0)
        for k, v in merged_metrics.items()
    )
    if fp_metric or _FP_TEXT_RE.search(combined_text):
        modes.append("false_positive_storm")

    if (not hard_all or mean_score < 0.95) and (
        arch_str == PromptArchetype.DISTRIBUTED_PROTOCOL.value
        or _CONSENSUS_TEXT_RE.search(combined_text)
    ):
        modes.append("quorum_or_consensus_violation")

    if (not hard_all) and ("invariant_violation" not in modes):
        modes.append("invariant_violation")

    # Determine earliest collapse/failure step
    collapse_step: int | None = series_step
    for w in witnesses:
        if w.step is not None:
            collapse_step = w.step if collapse_step is None else min(collapse_step, w.step)
    if collapse_step is None:
        sm = _STEP_MENTION_RE.search(combined_text)
        if sm:
            raw_s = sm.group(1) or sm.group(2)
            if raw_s is not None:
                collapse_step = int(raw_s)

    # Compute deltas vs previous round
    prev_score: float | None = None
    delta_vs_prev: float | None = None
    metric_deltas: dict[str, float] = {}
    if prev_trace is not None:
        prev_score = prev_trace.score
        delta_vs_prev = round(mean_score - prev_trace.score, 6)
        for k, v in merged_metrics.items():
            if k in prev_trace.metrics:
                metric_deltas[k] = round(v - prev_trace.metrics[k], 6)

    return SimCounterexampleTrace(
        score=round(mean_score, 6),
        hard_ok=hard_all,
        archetype=arch_str,
        failure_modes=modes,
        collapse_step=collapse_step,
        monotonic_decay_detected=mono_decay,
        floor_pinned=floor_pin,
        zero_action_deadlock=zero_action_deadlock,
        constant_action_detected=const_act,
        divergence_detected=div_detected,
        metrics=merged_metrics,
        witnesses=witnesses[:8],
        raw_traces=raw_traces[:4],
        errors=errors[:3],
        prev_score=prev_score,
        delta_vs_prev=delta_vs_prev,
        metric_deltas=metric_deltas,
    )


def _mechanism_pivot_prescriptions(trace: SimCounterexampleTrace) -> list[str]:
    """Generate concrete structural replacement guidance tailored to observed dynamical failure modes."""
    tips: list[str] = []
    modes = set(trace.failure_modes)
    if "monotonic_collapse_or_floor_pinning" in modes:
        tips.append(
            "DECOUPLE STATE ESTIMATION FROM CONTROL ACTION: Never feed your own clipped/throttled output back "
            "into the capacity/health EMA (that causes self-induced exponential collapse to the floor). "
            "Estimate latent health/stress independently, add hysteresis between stress-entry and recovery-exit, "
            "and ensure active ramp-up whenever health is nominal."
        )
    if "zero_action_or_deadlock" in modes:
        tips.append(
            "BREAK ZERO-ACTION / SYMMETRIC-PRIOR DEADLOCK: Do NOT skip probing or decisions when estimated "
            "informativeness is near zero or symmetric (e.g. cold-start priors). Add an explicit active "
            "exploration/calibration floor (or UCB/VOI information bonus) while uncertainty is high, and "
            "guarantee a valid terminal action or state progression on every step."
        )
    if "quorum_or_consensus_violation" in modes:
        tips.append(
            "ENFORCE QUORUM, TERM/VIEW MONOTONICITY & LIVENESS SEPARATION: Validate every incoming message "
            "and quorum certificate (non-None fields, >= quorum unique senders, monotonic term/view) BEFORE "
            "mutating state. Ensure election/view-change timeouts strictly exceed full protocol RTT, stagger "
            "timeouts to prevent split-vote livelock, and emit leader proposals immediately on view/leader entry."
        )
    if "false_positive_storm" in modes:
        tips.append(
            "SEPARATE TRANSIENT SHIFTS FROM SUSTAINED DRIFT: Replace single-sample threshold alarms with "
            "robust residual scoring (median/MAD or dual-window baseline with step-change adaptation) plus "
            "a consecutive persistence/CUSUM confirmation count so healthy noise/deploys produce 0 false alarms."
        )
    if "divergence_or_oscillation" in modes:
        tips.append(
            "DAMP OSCILLATION & BOUND INTEGRAL WINDUP: Introduce deadband hysteresis, bounded step-size "
            "clamping, and cooldown periods so rapid gain sign-flips or runaway feedback cannot occur."
        )
    if "runtime_exception" in modes:
        tips.append(
            "FIX API / RUNTIME ROBUSTNESS: Verify exact required class/method signatures, guard against "
            "None/empty inputs, and use strictly Python stdlib modules."
        )
    if not tips:
        tips.append(
            "REPLACE THE CORE DYNAMICAL MECHANISM: Identify which state variable or decision rule creates "
            "the observed sub-optimal trajectory and redesign that transition law from first principles "
            "instead of adjusting scalar constants."
        )
    return tips


def format_structured_repair_feedback(
    trace: SimCounterexampleTrace,
    *,
    candidate_code: str = "",
    round_idx: int = 1,
    pivot_mechanism: bool = False,
    previous_attempts: Sequence[dict[str, Any]] | None = None,
    problem_prompt: str = "",
) -> str:
    """Format a high-signal diagnostic repair prompt from a structured SimCounterexampleTrace."""
    lines: list[str] = []
    if pivot_mechanism:
        lines.append(
            f"=== SIMVERIFY ROUND {round_idx} — STRUCTURAL MECHANISM PIVOT REQUIRED ==="
        )
        lines.append(
            "Previous incremental edits did NOT resolve the core dynamical failure. "
            "DO NOT merely tweak magic constants, gains, or scalar thresholds — REPLACE the broken "
            "dynamical mechanism structurally."
        )
    else:
        lines.append(
            f"=== SIMVERIFY ROUND {round_idx} — TARGETED COUNTEREXAMPLE REPAIR ==="
        )
        lines.append(
            "A deterministic multi-step behavioral micro-simulator exposed dynamic failures in your implementation."
        )

    delta_part = ""
    if trace.prev_score is not None and trace.delta_vs_prev is not None:
        delta_part = f" (prev={trace.prev_score:.3f}, delta={trace.delta_vs_prev:+.3f})"
    lines.append(
        f"Behavioral Score: {trace.score:.3f} / 1.000 | hard_invariants_ok={trace.hard_ok} "
        f"| archetype={trace.archetype}{delta_part}"
    )

    if trace.failure_modes:
        lines.append("Detected Failure Modes: " + ", ".join(trace.failure_modes))

    flags: list[str] = []
    if trace.collapse_step is not None:
        flags.append(f"first_failure_step={trace.collapse_step}")
    if trace.monotonic_decay_detected:
        flags.append("monotonic_decay=True")
    if trace.floor_pinned:
        flags.append("floor_pinned=True")
    if trace.zero_action_deadlock:
        flags.append("zero_action_deadlock=True")
    if trace.constant_action_detected:
        flags.append("constant_action=True")
    if trace.divergence_detected:
        flags.append("divergence=True")
    if flags:
        lines.append("Diagnostic Signatures: " + ", ".join(flags))

    if trace.metrics:
        metric_strs: list[str] = []
        for k, v in list(trace.metrics.items())[:12]:
            d = trace.metric_deltas.get(k)
            if d is not None:
                metric_strs.append(f"{k}={v:.4g} ({d:+.4g})")
            else:
                metric_strs.append(f"{k}={v:.4g}")
        lines.append("Observed Metrics: " + ", ".join(metric_strs))

    if trace.witnesses:
        lines.append("Invariant Violation Witnesses:")
        for idx_w, w in enumerate(trace.witnesses[:5], 1):
            lines.append(f"  {idx_w}. {w.format_compact()}")

    if trace.errors:
        lines.append("Runtime / Sandbox Errors:")
        for e in trace.errors[:2]:
            lines.append(f"  - {e}")

    if trace.raw_traces:
        lines.append("Raw Simulator Trace:")
        for rt in trace.raw_traces[:2]:
            lines.append(f"  {rt[:420]}")

    if previous_attempts:
        lines.append("Previous Repair Rounds (do NOT repeat failed strategies):")
        for att in previous_attempts[-3:]:
            lines.append(
                f"  - Round {att.get('round_idx')}: score={att.get('candidate_score', 0.0):.3f}, "
                f"accepted={att.get('accepted')}, reason={att.get('reject_reason') or 'ok'}, "
                f"modes={att.get('failure_modes') or []}"
            )

    if pivot_mechanism:
        lines.append("Mandatory Structural Redesign Directives:")
        for tip in _mechanism_pivot_prescriptions(trace):
            lines.append(f"  * {tip}")
    else:
        lines.append(
            "Fix the exact root cause shown in the counterexample witnesses above while preserving "
            "the exact public API and every specification requirement."
        )

    if problem_prompt:
        lines.append(f"\n<problem_summary>\n{problem_prompt[:2000]}\n</problem_summary>")

    lines.append("Output ONLY the complete fixed Python code.")
    if candidate_code:
        lines.append(f"\nCurrent best implementation:\n```python\n{candidate_code[:14000]}\n```")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# 4. Zero-Token CPU AST Micro-Polish (<1s, numeric threshold/gain tuning)
# ---------------------------------------------------------------------------

_TUNABLE_NAME_RE = re.compile(
    r"(?:thresh|alpha|beta|gamma|ema|gain|margin|window|cooldown|decay|ratio|limit|tol|eps|weight|k_|kp|ki|kd|scale|factor|cap)",
    re.I,
)


def _find_tunable_float_constants(tree: ast.AST, max_sites: int = 6) -> list[tuple[int, int, float]]:
    """Find numeric float constants in tunable parameter assignments (excluding 0.0/1.0/2.0 sentinels)."""
    sites: list[tuple[int, int, float]] = []
    seen: set[tuple[int, int]] = set()
    for node in ast.walk(tree):
        name_hint = ""
        val_node: ast.AST | None = None
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            tgt = node.targets[0]
            if isinstance(tgt, ast.Name):
                name_hint = tgt.id
            elif isinstance(tgt, ast.Attribute):
                name_hint = tgt.attr
            val_node = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            if isinstance(node.target, ast.Name):
                name_hint = node.target.id
            elif isinstance(node.target, ast.Attribute):
                name_hint = node.target.attr
            val_node = node.value
        if val_node is None or not _TUNABLE_NAME_RE.search(name_hint):
            continue
        if isinstance(val_node, ast.Constant) and isinstance(val_node.value, float):
            v = float(val_node.value)
            if math.isfinite(v) and abs(v) > 1e-6 and v not in (0.0, 1.0, -1.0, 2.0):
                pos = (getattr(val_node, "lineno", -1), getattr(val_node, "col_offset", -1))
                if pos[0] > 0 and pos not in seen:
                    seen.add(pos)
                    sites.append((pos[0], pos[1], v))
                    if len(sites) >= max_sites:
                        break
    return sites


def _replace_constant_at(code: str, lineno: int, col_offset: int, new_val: float) -> str | None:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    replaced = False
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, float)
            and getattr(node, "lineno", -1) == lineno
            and getattr(node, "col_offset", -1) == col_offset
        ):
            node.value = round(float(new_val), 6)
            replaced = True
            break
    if not replaced:
        return None
    try:
        return ast.unparse(tree)
    except Exception:
        return None


def micro_polish_candidate(
    code: str,
    sim_codes: list[str],
    executor: Callable[..., Any],
    *,
    max_wall_s: float = 1.2,
    timeout_per_run: int = 2,
) -> tuple[str, float, float, int]:
    """Zero-token CPU coordinate micro-polish over tunable float constants.

    Accepts a perturbation ONLY if it strictly improves mean score across ALL
    verified simulators without regressing ANY individual simulator.
    Returns (best_code, initial_mean_score, final_mean_score, eval_count).
    """
    if not code or not sim_codes:
        return code, 0.0, 0.0, 0
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, 0.0, 0.0, 0

    sites = _find_tunable_float_constants(tree, max_sites=5)
    if not sites:
        return code, 0.0, 0.0, 0

    def _eval_all(src: str) -> list[float] | None:
        scores: list[float] = []
        for sc in sim_codes:
            r = run_simulator_sync(src, sc, executor, timeout=timeout_per_run)
            if not r.ok or not r.hard_ok:
                return None
            scores.append(r.score)
        return scores

    t0 = time.perf_counter()
    base_scores = _eval_all(code)
    evals = 1
    if not base_scores:
        return code, 0.0, 0.0, evals
    init_mean = sum(base_scores) / len(base_scores)
    best_code = code
    best_scores = list(base_scores)
    best_mean = init_mean

    for lineno, col_offset, orig_v in sites:
        if (time.perf_counter() - t0) >= max_wall_s or best_mean >= 0.995:
            break
        for mult in (0.75, 1.35):
            if (time.perf_counter() - t0) >= max_wall_s:
                break
            cand_v = orig_v * mult
            # Preserve probability/fraction bounds if original was in (0, 1)
            if 0.0 < orig_v < 1.0:
                cand_v = max(0.01, min(0.99, cand_v))
            mutated = _replace_constant_at(best_code, lineno, col_offset, cand_v)
            if not mutated or mutated == best_code:
                continue
            sc_list = _eval_all(mutated)
            evals += 1
            if not sc_list:
                continue
            m_sc = sum(sc_list) / len(sc_list)
            # Strict Pareto non-regression across every verified simulator
            if m_sc > best_mean + 0.015 and all(s_new >= s_old - 1e-6 for s_new, s_old in zip(sc_list, best_scores)):
                best_code = mutated
                best_scores = sc_list
                best_mean = m_sc
                break

    return best_code, init_mean, best_mean, evals


# ---------------------------------------------------------------------------
# 4b. Multi-Round SimVerifyLoop (Strict Monotonic Ratchet + Escalation)
# ---------------------------------------------------------------------------


@dataclass
class SimRepairRoundRecord:
    round_idx: int
    pivot_mechanism: bool
    candidate_score: float
    candidate_hard_ok: bool
    best_score_before: float
    best_score_after: float
    delta: float
    accepted: bool
    reject_reason: str
    failure_modes: list[str] = field(default_factory=list)
    elapsed_s: float = 0.0
    diagnostic_prompt: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "round_idx": self.round_idx,
            "pivot_mechanism": self.pivot_mechanism,
            "candidate_score": round(self.candidate_score, 4),
            "candidate_hard_ok": self.candidate_hard_ok,
            "best_score_before": round(self.best_score_before, 4),
            "best_score_after": round(self.best_score_after, 4),
            "delta": round(self.delta, 4),
            "accepted": self.accepted,
            "reject_reason": self.reject_reason,
            "failure_modes": list(self.failure_modes),
            "elapsed_s": round(self.elapsed_s, 3),
        }


@dataclass
class SimVerifyLoopResult:
    best_candidate: str
    initial_score: float
    best_score: float
    best_hard_ok: bool
    improved: bool
    rounds_run: int
    stop_reason: str
    best_trace: SimCounterexampleTrace
    history: list[SimRepairRoundRecord] = field(default_factory=list)
    elapsed_s: float = 0.0


def _evaluate_candidate_on_sims(
    candidate_code: str,
    sim_scripts: Sequence[str],
    executor: Callable[..., Any],
    *,
    archetype: PromptArchetype | str = PromptArchetype.GENERAL,
    prev_trace: SimCounterexampleTrace | None = None,
    timeout: int = 4,
) -> tuple[list[SimEvalResult], SimCounterexampleTrace]:
    results = [
        run_simulator_sync(candidate_code, sc, executor, timeout=timeout)
        for sc in sim_scripts
    ]
    trace = extract_counterexample_trace(results, archetype=archetype, prev_trace=prev_trace)
    return results, trace


async def run_sim_verify_repair_loop(
    initial_candidate: str | Sequence[str],
    sim_script: str | Sequence[str],
    repair_fn: Callable[[str, str, int], Awaitable[str]],
    executor: Callable[..., Any],
    *,
    max_rounds: int = 3,
    wall_budget_s: float = 90.0,
    target_score: float = 0.98,
    min_delta: float = 0.02,
    stagnation_patience: int = 2,
    pivot_score_threshold: float = 0.85,
    archetype: PromptArchetype | str = PromptArchetype.GENERAL,
    problem_prompt: str = "",
    sim_timeout: int = 4,
    verify_static_fn: Callable[[str], Awaitable[bool]] | None = None,
    on_progress: Callable[[str], Awaitable[None]] | None = None,
    clock: Callable[[], float] | None = None,
) -> SimVerifyLoopResult:
    """Multi-round behavioral verification & repair controller with strict monotonic ratchet.

    Guarantees:
      - Strict Monotonic Ratchet: never regresses to a lower simulator score (or drops hard_ok).
      - Stagnation / Diminishing-Returns Early Exit: stops when score >= target_score (with hard_ok),
        when `stagnation_patience` (default 2) consecutive rounds improve by < min_delta,
        or when `wall_budget_s` is approached/reached.
      - Targeted Root-Cause Escalation: Round 1 provides exact counterexample witnesses & metrics;
        Round 2+ escalates to a structural mechanism-pivot prompt whenever score < pivot_score_threshold,
        hard_ok is False, or progress stagnated.
    """
    now_fn = clock or time.monotonic
    t_start = now_fn()

    sim_scripts = [sim_script] if isinstance(sim_script, str) else [s for s in sim_script if s]
    pool = [initial_candidate] if isinstance(initial_candidate, str) else [c for c in initial_candidate if c]
    if not pool:
        empty_trace = SimCounterexampleTrace(score=0.0, hard_ok=False, archetype=str(archetype))
        return SimVerifyLoopResult("", 0.0, 0.0, False, False, 0, "empty_candidate", empty_trace, [], 0.0)
    if not sim_scripts:
        empty_trace = SimCounterexampleTrace(score=0.0, hard_ok=False, archetype=str(archetype))
        return SimVerifyLoopResult(pool[0], 0.0, 0.0, False, False, 0, "no_simulators", empty_trace, [], 0.0)

    # Evaluate initial candidate(s) and pick best starting point
    best_code = pool[0]
    _, best_trace = _evaluate_candidate_on_sims(
        best_code, sim_scripts, executor, archetype=archetype, timeout=sim_timeout
    )
    best_score = best_trace.score
    best_hard = best_trace.hard_ok
    initial_score = best_score

    for cand in pool[1:]:
        if cand == best_code:
            continue
        _, c_trace = _evaluate_candidate_on_sims(
            cand, sim_scripts, executor, archetype=archetype, timeout=sim_timeout
        )
        better_cand = (
            (c_trace.score > best_score + 1e-9 and (c_trace.hard_ok or not best_hard))
            or (c_trace.score >= best_score - 1e-9 and c_trace.hard_ok and not best_hard)
        )
        if better_cand:
            if verify_static_fn is None or await verify_static_fn(cand):
                best_code = cand
                best_trace = c_trace
                best_score = c_trace.score
                best_hard = c_trace.hard_ok

    history: list[SimRepairRoundRecord] = []
    if best_score >= target_score and best_hard:
        return SimVerifyLoopResult(
            best_candidate=best_code,
            initial_score=round(initial_score, 4),
            best_score=round(best_score, 4),
            best_hard_ok=best_hard,
            improved=best_code != pool[0] and best_score > initial_score + 1e-9,
            rounds_run=0,
            stop_reason="target_reached",
            best_trace=best_trace,
            history=history,
            elapsed_s=round(max(0.0, now_fn() - t_start), 4),
        )

    stagnant_streak = 0
    stop_reason = "max_rounds_reached"
    budget_margin = min(1.0, max(0.0, wall_budget_s * 0.1))

    for round_idx in range(1, max(0, int(max_rounds)) + 1):
        elapsed = now_fn() - t_start
        remaining = wall_budget_s - elapsed
        if remaining <= budget_margin:
            stop_reason = "wall_budget_exceeded"
            break

        pivot_mechanism = bool(
            round_idx >= 2
            and (
                best_score < pivot_score_threshold
                or not best_hard
                or stagnant_streak >= 1
            )
        )
        diag_prompt = format_structured_repair_feedback(
            best_trace,
            candidate_code=best_code,
            round_idx=round_idx,
            pivot_mechanism=pivot_mechanism,
            previous_attempts=[h.to_dict() for h in history],
            problem_prompt=problem_prompt,
        )

        if on_progress is not None:
            mode_tag = "mechanism-pivot" if pivot_mechanism else "counterexample-repair"
            await on_progress(
                f"[ApexSwarm · SimVerify Round {round_idx}/{max_rounds}] "
                f"score={best_score:.2f} hard_ok={best_hard} -> {mode_tag}...\n"
            )

        r_t0 = now_fn()
        reject_reason = ""
        rep_code = ""
        try:
            call_timeout = max(0.05, wall_budget_s - (now_fn() - t_start))
            raw_rep = await asyncio.wait_for(
                repair_fn(best_code, diag_prompt, round_idx),
                timeout=call_timeout,
            )
            rep_code = _extract_python_code(raw_rep or "")
        except asyncio.TimeoutError:
            rec = SimRepairRoundRecord(
                round_idx=round_idx,
                pivot_mechanism=pivot_mechanism,
                candidate_score=best_score,
                candidate_hard_ok=best_hard,
                best_score_before=best_score,
                best_score_after=best_score,
                delta=0.0,
                accepted=False,
                reject_reason="wall_budget_exceeded",
                failure_modes=list(best_trace.failure_modes),
                elapsed_s=round(max(0.0, now_fn() - r_t0), 4),
                diagnostic_prompt=diag_prompt,
            )
            history.append(rec)
            stop_reason = "wall_budget_exceeded"
            break
        except Exception as exc:
            rec = SimRepairRoundRecord(
                round_idx=round_idx,
                pivot_mechanism=pivot_mechanism,
                candidate_score=0.0,
                candidate_hard_ok=False,
                best_score_before=best_score,
                best_score_after=best_score,
                delta=0.0,
                accepted=False,
                reject_reason=f"repair_fn_error:{type(exc).__name__}",
                failure_modes=["repair_fn_error"],
                elapsed_s=round(max(0.0, now_fn() - r_t0), 4),
                diagnostic_prompt=diag_prompt,
            )
            history.append(rec)
            stagnant_streak += 1
            if stagnant_streak >= stagnation_patience:
                stop_reason = "stagnation_early_exit"
                break
            continue

        if not rep_code or rep_code == best_code:
            rec = SimRepairRoundRecord(
                round_idx=round_idx,
                pivot_mechanism=pivot_mechanism,
                candidate_score=best_score,
                candidate_hard_ok=best_hard,
                best_score_before=best_score,
                best_score_after=best_score,
                delta=0.0,
                accepted=False,
                reject_reason="empty_or_identical",
                failure_modes=list(best_trace.failure_modes),
                elapsed_s=round(max(0.0, now_fn() - r_t0), 4),
                diagnostic_prompt=diag_prompt,
            )
            history.append(rec)
            stagnant_streak += 1
            if stagnant_streak >= stagnation_patience:
                stop_reason = "stagnation_early_exit"
                break
            continue

        _, cand_trace = _evaluate_candidate_on_sims(
            rep_code,
            sim_scripts,
            executor,
            archetype=archetype,
            prev_trace=best_trace,
            timeout=sim_timeout,
        )
        cand_score = cand_trace.score
        cand_hard = cand_trace.hard_ok
        raw_delta = cand_score - best_score

        # Strict Monotonic Ratchet: NEVER regress score and NEVER break previously satisfied hard_ok
        hard_gained = cand_hard and not best_hard
        hard_regressed = best_hard and not cand_hard
        strictly_better = (
            (not hard_regressed)
            and (
                (cand_score > best_score + 1e-9)
                or (hard_gained and cand_score >= best_score - 1e-9)
            )
        )

        accepted = False
        best_before = best_score
        if strictly_better:
            if verify_static_fn is not None and not await verify_static_fn(rep_code):
                reject_reason = "static_verification_failed"
            else:
                accepted = True
                best_code = rep_code
                best_score = cand_score
                best_hard = cand_hard
                best_trace = cand_trace
        else:
            reject_reason = (
                "hard_invariant_regressed"
                if hard_regressed
                else "score_regressed_or_tied"
            )

        rec = SimRepairRoundRecord(
            round_idx=round_idx,
            pivot_mechanism=pivot_mechanism,
            candidate_score=cand_score,
            candidate_hard_ok=cand_hard,
            best_score_before=best_before,
            best_score_after=best_score,
            delta=raw_delta,
            accepted=accepted,
            reject_reason=reject_reason,
            failure_modes=list(cand_trace.failure_modes),
            elapsed_s=round(max(0.0, now_fn() - r_t0), 4),
            diagnostic_prompt=diag_prompt,
        )
        history.append(rec)

        if best_score >= target_score and best_hard:
            stop_reason = "target_reached"
            break

        meaningful_progress = accepted and (raw_delta >= min_delta or hard_gained)
        if meaningful_progress:
            stagnant_streak = 0
        else:
            stagnant_streak += 1
            if stagnant_streak >= stagnation_patience:
                stop_reason = "stagnation_early_exit"
                break

    return SimVerifyLoopResult(
        best_candidate=best_code,
        initial_score=round(initial_score, 4),
        best_score=round(best_score, 4),
        best_hard_ok=best_hard,
        improved=best_code != pool[0]
        and (
            best_score > initial_score + 1e-9
            or (best_hard and best_score >= initial_score - 1e-9)
        ),
        rounds_run=len(history),
        stop_reason=stop_reason,
        best_trace=best_trace,
        history=history,
        elapsed_s=round(max(0.0, now_fn() - t_start), 4),
    )


class SimVerifyLoop:
    """Reusable object-oriented wrapper around `run_sim_verify_repair_loop`."""

    def __init__(
        self,
        *,
        max_rounds: int = 3,
        wall_budget_s: float = 90.0,
        target_score: float = 0.98,
        min_delta: float = 0.02,
        stagnation_patience: int = 2,
        pivot_score_threshold: float = 0.85,
        sim_timeout: int = 4,
    ) -> None:
        self.max_rounds = max_rounds
        self.wall_budget_s = wall_budget_s
        self.target_score = target_score
        self.min_delta = min_delta
        self.stagnation_patience = stagnation_patience
        self.pivot_score_threshold = pivot_score_threshold
        self.sim_timeout = sim_timeout

    async def run(
        self,
        initial_candidate: str | Sequence[str],
        sim_script: str | Sequence[str],
        repair_fn: Callable[[str, str, int], Awaitable[str]],
        executor: Callable[..., Any],
        *,
        archetype: PromptArchetype | str = PromptArchetype.GENERAL,
        problem_prompt: str = "",
        verify_static_fn: Callable[[str], Awaitable[bool]] | None = None,
        on_progress: Callable[[str], Awaitable[None]] | None = None,
        clock: Callable[[], float] | None = None,
    ) -> SimVerifyLoopResult:
        return await run_sim_verify_repair_loop(
            initial_candidate=initial_candidate,
            sim_script=sim_script,
            repair_fn=repair_fn,
            executor=executor,
            max_rounds=self.max_rounds,
            wall_budget_s=self.wall_budget_s,
            target_score=self.target_score,
            min_delta=self.min_delta,
            stagnation_patience=self.stagnation_patience,
            pivot_score_threshold=self.pivot_score_threshold,
            archetype=archetype,
            problem_prompt=problem_prompt,
            sim_timeout=self.sim_timeout,
            verify_static_fn=verify_static_fn,
            on_progress=on_progress,
            clock=clock,
        )


# ---------------------------------------------------------------------------
# 5. Async SimVerify Production Gate (Wired into Swarm.code())
# ---------------------------------------------------------------------------


@dataclass
class SimVerifyOutcome:
    activated: bool
    archetype: str
    verified_sims: int
    initial_score: float
    final_score: float
    action: str  # "skipped" | "confirmed" | "promoted_sibling" | "trace_repaired" | "micro_polished"
    selected_code: str | None = None
    failure_trace: str = ""
    rounds_run: int = 0
    stop_reason: str = ""
    round_history: list[dict[str, Any]] = field(default_factory=list)


async def run_sim_verify_gate(
    *,
    prompt: str,
    candidates: list[str],
    cur_best_idx: int,
    cur_code: str,
    ask_sim_fn: Callable[[str, int], Awaitable[str]],
    ask_repair_fn: Callable[[str], Awaitable[str]],
    verify_static_fn: Callable[[str], Awaitable[bool]],
    executor: Callable[..., Any],
    on_progress: Callable[[str], Awaitable[None]] | None = None,
    max_repair_rounds: int = 3,
    wall_budget_s: float = 90.0,
    target_score: float = 0.98,
    min_delta: float = 0.02,
    repair_trigger_score: float = 0.85,
) -> SimVerifyOutcome:
    """Run domain-agnostic behavioral verification + trace-injected repair + zero-token polish.

    Strictly monotonic: ONLY returns a replacement `selected_code` if it passes
    `verify_static_fn` (preserving 100% of verified CodeT/stdio suites) AND
    strictly improves behavioral simulator score.
    """
    archetype, _ = classify_prompt_archetype(prompt)
    if archetype not in (
        PromptArchetype.DISTRIBUTED_PROTOCOL,
        PromptArchetype.CLOSED_LOOP_CONTROLLER,
        PromptArchetype.STATEFUL_SIMULATION,
    ):
        return SimVerifyOutcome(False, archetype.value, 0, 0.0, 0.0, "skipped")

    # 1. Synthesize 2 independent behavioral micro-simulators
    raw_sims: list[str] = []
    for idx in range(2):
        sim_prompt = build_simulator_prompt(prompt, archetype, idx)
        try:
            raw = await ask_sim_fn(sim_prompt, idx)
            sc = _extract_python_code(raw)
            if sc:
                raw_sims.append(sc)
        except Exception:
            continue

    verified_sims: list[str] = []
    for sc in raw_sims:
        ok_gate, _ = sanity_gate_simulator(sc, cur_code, executor, timeout=4)
        if ok_gate:
            verified_sims.append(sc)

    if not verified_sims:
        return SimVerifyOutcome(True, archetype.value, 0, 0.0, 0.0, "skipped")

    def _score_candidate(src: str) -> tuple[float, float, bool, str]:
        scores: list[float] = []
        hard_all = True
        traces: list[str] = []
        for sc in verified_sims:
            r = run_simulator_sync(src, sc, executor, timeout=5)
            scores.append(r.score if r.ok else 0.0)
            hard_all = hard_all and r.ok and r.hard_ok
            if r.trace:
                traces.append(r.trace)
            elif not r.ok and r.error:
                traces.append(r.error[:180])
        mean_sc = sum(scores) / len(scores)
        min_sc = min(scores) if scores else 0.0
        return mean_sc, min_sc, hard_all, " | ".join(traces)[:450]

    best_sc, best_min, best_hard, best_trace = _score_candidate(cur_code)
    init_sc = best_sc
    chosen_code = cur_code
    action = "confirmed"

    # 2. Check ALL orthogonal sibling candidates — promote behaviorally superior sibling (tight +0.03 margin or better worst-world!)
    for i, sib in enumerate(candidates):
        if i == cur_best_idx or not sib or sib == cur_code:
            continue
        s_sc, s_min, s_hard, s_trace = _score_candidate(sib)
        _better_hard = s_hard and not best_hard
        _better_mean = (s_hard == best_hard) and (s_sc > best_sc + 0.03)
        _better_tail = (s_hard == best_hard) and (abs(s_sc - best_sc) <= 0.03) and (s_min > best_min + 0.05)
        if _better_hard or _better_mean or _better_tail:
            if await verify_static_fn(sib):
                best_sc, best_min, best_hard, best_trace = s_sc, s_min, s_hard, s_trace
                chosen_code = sib
                action = "promoted_sibling"

    # 3. Multi-Round Trace-Injected Escalation (with Anti-Synthetic-Overfit Guard on blind unknown-physics oracles!)
    _blind_unknown = is_blind_unknown_dynamics(prompt, archetype)
    _eff_trigger = min(repair_trigger_score, 0.30) if _blind_unknown else repair_trigger_score
    _eff_max_rounds = min(max_repair_rounds, 1) if _blind_unknown else max_repair_rounds
    rounds_run = 0
    stop_reason = ""
    round_history: list[dict[str, Any]] = []
    if (not best_hard or best_sc < _eff_trigger) and _eff_max_rounds > 0:
        if on_progress is not None:
            await on_progress(
                f"[ApexSwarm · SimVerify] Behavioral simulator ({archetype.value}, score={best_sc:.2f}) "
                f"caught dynamic issue -> running multi-round repair loop (up to {max_repair_rounds} rounds)...\n"
            )

        async def _adapt_repair(_cand_code: str, diag_prompt: str, _round_idx: int) -> str:
            return await ask_repair_fn(diag_prompt)

        loop_res = await run_sim_verify_repair_loop(
            initial_candidate=chosen_code,
            sim_script=verified_sims,
            repair_fn=_adapt_repair,
            executor=executor,
            max_rounds=_eff_max_rounds,
            wall_budget_s=wall_budget_s,
            target_score=target_score,
            min_delta=min_delta,
            archetype=archetype,
            problem_prompt=prompt,
            verify_static_fn=verify_static_fn,
            on_progress=on_progress,
        )
        rounds_run = loop_res.rounds_run
        stop_reason = loop_res.stop_reason
        round_history = [r.to_dict() for r in loop_res.history]
        if loop_res.improved and loop_res.best_candidate != chosen_code:
            best_sc = loop_res.best_score
            best_hard = loop_res.best_hard_ok
            best_trace = (
                " | ".join(loop_res.best_trace.raw_traces)[:450]
                or loop_res.best_trace.summary()
            )
            chosen_code = loop_res.best_candidate
            action = "trace_repaired"

    # 4. Zero-Token CPU AST Micro-Polish for closed-loop & stateful stochastic controllers (<2.2s, $0.00 LLM cost)
    if (not _blind_unknown) and archetype in (PromptArchetype.CLOSED_LOOP_CONTROLLER, PromptArchetype.STATEFUL_SIMULATION) and 0.05 < best_sc < 0.98 and best_hard:
        pol_code, _, pol_sc, _ = micro_polish_candidate(chosen_code, verified_sims, executor, max_wall_s=2.2)
        if pol_code != chosen_code and pol_sc > best_sc + 0.01:
            if await verify_static_fn(pol_code):
                best_sc = pol_sc
                chosen_code = pol_code
                action = "micro_polished"

    return SimVerifyOutcome(
        activated=True,
        archetype=archetype.value,
        verified_sims=len(verified_sims),
        initial_score=round(init_sc, 4),
        final_score=round(best_sc, 4),
        action=action,
        selected_code=chosen_code if chosen_code != cur_code else None,
        failure_trace=best_trace,
        rounds_run=rounds_run,
        stop_reason=stop_reason,
        round_history=round_history,
    )
