"""Domain-agnostic Behavioral Micro-Simulator, Archetype Guard & Formal Invariants.

Production module for ApexSwarm & ApexSwarm_Acc (zero task hardcoding):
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
import copy
from dataclasses import dataclass
from enum import Enum
from fractions import Fraction
import json
import math
import os
import re
import time
from typing import Any, Awaitable, Callable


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
    r"\badaptive\s+(?:controller|policy|scheduler|throttl)",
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


def build_simulator_prompt(prompt: str, archetype: PromptArchetype, angle_idx: int) -> str:
    """Build a domain-agnostic prompt to synthesize a <120-LOC behavioral micro-simulator."""
    focus = (
        "multi-step normal operation + adversarial stress (partition/drop/reorder/crash/livelock/overload)"
        if angle_idx == 0
        else "edge-case recovery, false-positive stability on healthy inputs, and long-horizon invariants"
    )
    extra = (
        "For distributed protocols, record the first 5 ticks of message/state transitions "
        "(tick, node, view/term, msg_type, decided) in `trace` if consensus stalls or violates safety."
        if archetype == PromptArchetype.DISTRIBUTED_PROTOCOL
        else "For closed-loop controllers/simulations, verify BOTH healthy-regime stability (no false alarms / no self-throttling collapse) "
        "AND active recovery/detection under stress; include a compact 5-step state trace in `trace` if it fails."
    )
    return (
        "Write a concise, self-contained Python 3 behavioral micro-simulator (<115 lines, stdlib only) "
        "that will be appended AFTER a candidate implementation of the problem below.\n"
        f"Focus on: {focus}.\n"
        f"{extra}\n"
        "Requirements:\n"
        "1. Do NOT redefine the candidate's classes or functions — call the candidate's API directly.\n"
        "2. Run 2-3 deterministic multi-step scenarios (fixed random.Random seed) testing dynamic behavior over time.\n"
        "3. Compute a normalized float `score` in [0.0, 1.0], boolean `hard_ok` (True iff safety/no-crash/no-deadlock invariants hold), "
        "and a compact string `trace` (<= 350 chars) describing the first failing ticks or invariant breach.\n"
        "4. A trivial stub / constant no-op candidate MUST score < 0.35.\n"
        f"5. Print EXACTLY one final line: `{SIM_RESULT_SENTINEL}` + json.dumps({{\"score\": ..., \"hard_ok\": ..., \"trace\": ...}}).\n"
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


def parse_sim_output(stdout: str, stderr: str, returncode: int, elapsed_ms: float) -> SimEvalResult:
    if returncode != 0:
        err = (stderr or stdout or f"exit_code={returncode}").strip()[-320:]
        return SimEvalResult(False, 0.0, False, "", err, elapsed_ms)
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
                trace = str(d.get("trace") or "")[:400]
                return SimEvalResult(True, score, hard_ok, trace, "", elapsed_ms)
            except Exception as exc:
                return SimEvalResult(False, 0.0, False, "", f"json_parse_error: {exc}", elapsed_ms)
    return SimEvalResult(False, 0.0, False, "", "missing_sim_sentinel", elapsed_ms)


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

    def _score_candidate(src: str) -> tuple[float, bool, str]:
        scores: list[float] = []
        hard_all = True
        traces: list[str] = []
        for sc in verified_sims:
            r = run_simulator_sync(src, sc, executor, timeout=4)
            scores.append(r.score if r.ok else 0.0)
            hard_all = hard_all and r.ok and r.hard_ok
            if r.trace:
                traces.append(r.trace)
            elif not r.ok and r.error:
                traces.append(r.error[:180])
        mean_sc = sum(scores) / len(scores)
        return mean_sc, hard_all, " | ".join(traces)[:450]

    best_sc, best_hard, best_trace = _score_candidate(cur_code)
    init_sc = best_sc
    chosen_code = cur_code
    action = "confirmed"

    # 2. Check sibling candidates — promote a behaviorally superior sibling if static-safe
    for i, sib in enumerate(candidates):
        if i == cur_best_idx or not sib or sib == cur_code:
            continue
        s_sc, s_hard, s_trace = _score_candidate(sib)
        if (s_hard and not best_hard) or (s_sc > best_sc + 0.08):
            if await verify_static_fn(sib):
                best_sc, best_hard, best_trace = s_sc, s_hard, s_trace
                chosen_code = sib
                action = "promoted_sibling"

    # 3. Trace-Injected Escalation: if behavioral simulator reveals a failure/deadlock, run 1 targeted repair
    if (not best_hard or best_sc < 0.65) and best_trace:
        if on_progress is not None:
            await on_progress(
                f"[ApexSwarm · SimVerify] Behavioral simulator ({archetype.value}, score={best_sc:.2f}) "
                f"caught dynamic issue -> running trace-injected surgical repair...\n"
            )
        rep_prompt = (
            "A deterministic multi-step behavioral simulator exposed a dynamic bug in your implementation.\n"
            f"Observed failure trace / invariant breach:\n{best_trace}\n\n"
            "Fix the root cause cleanly while preserving the exact public API and all specification requirements.\n"
            "Output ONLY the complete fixed Python code.\n\n"
            f"Current implementation:\n```python\n{chosen_code[:14000]}\n```"
        )
        try:
            rep_raw = await ask_repair_fn(rep_prompt)
            rep_code = _extract_python_code(rep_raw)
        except Exception:
            rep_code = ""
        if rep_code and rep_code != chosen_code:
            r_sc, r_hard, r_trace = _score_candidate(rep_code)
            if ((r_hard and not best_hard) or (r_sc > best_sc + 0.05)) and await verify_static_fn(rep_code):
                best_sc, best_hard, best_trace = r_sc, r_hard, r_trace
                chosen_code = rep_code
                action = "trace_repaired"

    # 4. Zero-Token CPU AST Micro-Polish for closed-loop controllers (<1.2s, 0 LLM tokens)
    if archetype == PromptArchetype.CLOSED_LOOP_CONTROLLER and 0.05 < best_sc < 0.98 and best_hard:
        pol_code, _, pol_sc, _ = micro_polish_candidate(chosen_code, verified_sims, executor, max_wall_s=1.2)
        if pol_code != chosen_code and pol_sc > best_sc + 0.015:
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
    )
