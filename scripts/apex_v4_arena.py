"""ApexSwarm v4 Regime Classifier, AST Sandbox Sanitizer, and Quantitative Payoff Arena.

100% generic, model-agnostic orchestration utilities:
  1. Task-Regime Classifier: distinguishes DISCRETE_EXACT vs QUANTITATIVE_SIM vs STRUCTURED_AUDIT
     so binary 1-wave fast-hit stays blazing fast on exact functional tasks while continuous
     control/mechanism/simulation tasks undergo multi-world quantitative maximin evaluation.
  2. Static AST Sandbox Sanitizer (<5 ms): prunes unused non-deterministic imports (F401),
     strips unnecessary `from __future__ import annotations`, and desugars `@dataclass` classes
     that would fail inside isolated `exec(code, {"__name__": ...})` sandboxes on Python 3.12+.
  3. Quantitative Multi-Regime Payoff Arena: executes candidate modules against synthesized
     multi-regime numerical harnesses and ranks by Maximin/CVaR (0.60 * mean + 0.40 * worst2).
"""

from __future__ import annotations

import ast
import math
import re
import statistics
from typing import Any

# Signals indicating continuous payoff, stochastic control, mechanism design, or adversarial simulation
# where binary `assert` checks only verify non-crashing types rather than policy optimality.
_QUANT_SIM_PATTERNS = (
    r"\btipping[- ]point\b",
    r"\bmetastable\b",
    r"\bstructural[- ]break\b",
    r"\bhmm\b",
    r"\bparticle[- ]filter\b",
    r"\bpomdp\b",
    r"\bdouble[- ]auction\b",
    r"\bmechanism[- ]design\b",
    r"\bdsic\b",
    r"\bbyzantine\b",
    r"\bcollusion\b",
    r"\bview[-_ ]change\b",
    r"\bquorum[- ]certificate\b",
    r"\bdro\b",
    r"\bwasserstein\b",
    r"\bambiguity[- ]set\b",
    r"\badversarial[- ]pricing\b",
    r"\bnonstationary\b",
    r"\bcvar\b",
    r"\btwo[- ]stage[- ]recourse\b",
    r"\bminimax\b",
    r"\bearly[- ]warning\b",
    r"\bfalse[- ]positive",
    r"\bfalse[- ]alarm",
    r"\bbrier[- ]score\b",
    r"\bwinkler\b",
    r"\bregret\b",
    r"\bdrawdown\b",
    r"\bfleet[- ]rollout\b",
    r"\bdynamic[- ]replanning\b",
    r"\bvalue[- ]of[- ]information\b",
    r"\braft\b",
    r"\bhidden[- ]confounder\b",
    r"\bfront[- ]?door\b",
    r"\binstrumental[- ]variable\b",
    r"\bworst[- ]?2\b",
    r"\bper[- ]world\b",
)
_QUANT_SIM_RE = re.compile("|".join(_QUANT_SIM_PATTERNS), re.IGNORECASE)

_STRUCT_AUDIT_PATTERNS = (
    r"\bcontradiction",
    r"\bpostmortem\b",
    r"\broot[- ]cause",
    r"\bblast[- ]radius\b",
    r"\bfuzzer\b",
    r"\binvariant[- ]breaker\b",
    r"\bvulnerability\b",
    r"\bbackwards[- ]compatible\b",
    r"\bschema[- ]refactor\b",
    r"\badversarial[- ]test[- ]suite\b",
)
_STRUCT_AUDIT_RE = re.compile("|".join(_STRUCT_AUDIT_PATTERNS), re.IGNORECASE)

# Modules commonly blocked in deterministic algorithmic sandboxes when unused or avoidable
_RESTRICTED_SYS_MODULES = frozenset({
    "time", "os", "sys", "subprocess", "socket", "threading", "multiprocessing",
    "pathlib", "shutil", "signal", "resource", "ctypes", "inspect", "platform",
    "tempfile", "glob", "urllib", "http", "asyncio", "concurrent",
})


def classify_task_regime(prompt: str, kind: str) -> str:
    """Classify task into DISCRETE_EXACT, QUANTITATIVE_SIM, or STRUCTURED_AUDIT."""
    txt = prompt or ""
    if kind in ("py", "python", "js"):
        hits = len(set(m.group(0).lower() for m in _QUANT_SIM_RE.finditer(txt)))
        if hits >= 2 or (hits >= 1 and ("score" in txt.lower() or "penaliz" in txt.lower() or "regime" in txt.lower() or "world" in txt.lower())):
            return "QUANTITATIVE_SIM"
        return "DISCRETE_EXACT"
    if kind == "json":
        if _STRUCT_AUDIT_RE.search(txt):
            return "STRUCTURED_AUDIT"
    return "DISCRETE_EXACT"


def _collect_referenced_names(tree: ast.Module) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name):
            names.add(node.id)
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and len(node.value) <= 120:
            # Also scan potential stringified type annotations so typing imports used in strings are kept
            for tok in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", node.value):
                names.add(tok)
    return names


def _prune_unused_restricted_imports(code: str) -> tuple[str, list[str]]:
    """Remove unused top-level imports of non-deterministic/system modules (F401 hygiene)."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code, []

    # Collect names referenced anywhere outside top-level Import/ImportFrom statements
    body_mod = ast.Module(body=[n for n in tree.body if not isinstance(n, (ast.Import, ast.ImportFrom))], type_ignores=[])
    used_names = _collect_referenced_names(body_mod)

    lines = code.splitlines(keepends=True)
    drop_ranges: list[tuple[int, int]] = []
    removed: list[str] = []

    for node in tree.body:
        if isinstance(node, ast.Import):
            all_unused_restricted = True
            imp_mods = []
            for alias in node.names:
                root_mod = alias.name.split(".")[0]
                bound = alias.asname or root_mod
                imp_mods.append(root_mod)
                if root_mod not in _RESTRICTED_SYS_MODULES or bound in used_names:
                    all_unused_restricted = False
            if all_unused_restricted and imp_mods and node.lineno and node.end_lineno:
                drop_ranges.append((node.lineno, node.end_lineno))
                removed.extend(imp_mods)
        elif isinstance(node, ast.ImportFrom):
            root_mod = (node.module or "").split(".")[0]
            if root_mod == "__future__":
                continue
            if root_mod in _RESTRICTED_SYS_MODULES:
                all_unused = all((a.asname or a.name) not in used_names for a in node.names)
                if all_unused and node.lineno and node.end_lineno:
                    drop_ranges.append((node.lineno, node.end_lineno))
                    removed.append(root_mod)

    if not drop_ranges:
        return code, []

    drop_set = set()
    for a, b in drop_ranges:
        for ln in range(a, b + 1):
            drop_set.add(ln)
    new_code = "".join(ln for idx, ln in enumerate(lines, 1) if idx not in drop_set)
    return new_code, removed


def _desugar_simple_dataclasses(code: str) -> str:
    """Desugar @dataclass classes into explicit __init__/__repr__/__eq__/__hash__ classes.

    In Python 3.12+, `@dataclass` calls `sys.modules.get(cls.__module__).__dict__` when resolving
    annotations, which crashes with `AttributeError: 'NoneType' object has no attribute '__dict__'`
    inside isolated `exec(code, {"__name__": "__sandbox__"})` harnesses where `__name__` is not
    registered in `sys.modules`. Desugaring simple dataclasses makes classes 100% portable.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code

    changed = False

    class _DCTransformer(ast.NodeTransformer):
        def visit_ClassDef(self, node: ast.ClassDef) -> ast.AST:
            nonlocal changed
            self.generic_visit(node)
            dc_dec = None
            frozen = False
            rem_decs = []
            for dec in node.decorator_list:
                is_dc = False
                if isinstance(dec, ast.Name) and dec.id == "dataclass":
                    is_dc = True
                elif isinstance(dec, ast.Attribute) and dec.attr == "dataclass":
                    is_dc = True
                elif isinstance(dec, ast.Call):
                    f = dec.func
                    if (isinstance(f, ast.Name) and f.id == "dataclass") or (isinstance(f, ast.Attribute) and f.attr == "dataclass"):
                        is_dc = True
                        for kw in dec.keywords:
                            if kw.arg == "frozen" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                frozen = True
                if is_dc and dc_dec is None:
                    dc_dec = dec
                else:
                    rem_decs.append(dec)

            if dc_dec is None:
                return node
            # Skip if class already defines custom __init__ or inherits complex non-Enum bases
            existing_methods = {n.name for n in node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
            if "__init__" in existing_methods or node.bases:
                return node

            fields: list[tuple[str, ast.expr | None, str | None]] = []
            new_body: list[ast.stmt] = []
            bail = False
            for stmt in node.body:
                if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
                    fname = stmt.target.id
                    # Skip ClassVar
                    ann_s = ast.unparse(stmt.annotation) if stmt.annotation else ""
                    if "ClassVar" in ann_s:
                        new_body.append(stmt)
                        continue
                    val = stmt.value
                    factory_expr: ast.expr | None = None
                    default_expr: ast.expr | None = None
                    has_default = False
                    if val is not None:
                        if isinstance(val, ast.Call) and (
                            (isinstance(val.func, ast.Name) and val.func.id == "field")
                            or (isinstance(val.func, ast.Attribute) and val.func.attr == "field")
                        ):
                            for kw in val.keywords:
                                if kw.arg == "default_factory":
                                    factory_expr = kw.value
                                    has_default = True
                                elif kw.arg == "default":
                                    default_expr = kw.value
                                    has_default = True
                            if not has_default:
                                bail = True
                        else:
                            default_expr = val
                            has_default = True
                    fields.append((fname, factory_expr if factory_expr is not None else default_expr, "factory" if factory_expr is not None else ("default" if has_default else None)))
                else:
                    new_body.append(stmt)

            if bail:
                return node

            # Check parameter ordering (no non-default after default)
            seen_def = False
            for _, _, kind_f in fields:
                if kind_f is not None:
                    seen_def = True
                elif seen_def:
                    return node

            # Build __init__
            args_list = [ast.arg(arg="self")]
            defaults_list: list[ast.expr] = []
            init_body: list[ast.stmt] = []
            for fname, dexpr, kind_f in fields:
                args_list.append(ast.arg(arg=fname))
                if kind_f == "default" and dexpr is not None:
                    defaults_list.append(dexpr)
                elif kind_f == "factory" and dexpr is not None:
                    defaults_list.append(ast.Constant(value=None))
                if kind_f == "factory" and dexpr is not None:
                    assign_val: ast.expr = ast.IfExp(
                        test=ast.Compare(left=ast.Name(id=fname, ctx=ast.Load()), ops=[ast.Is()], comparators=[ast.Constant(value=None)]),
                        body=ast.Call(func=dexpr, args=[], keywords=[]),
                        orelse=ast.Name(id=fname, ctx=ast.Load()),
                    )
                else:
                    assign_val = ast.Name(id=fname, ctx=ast.Load())
                init_body.append(
                    ast.Assign(
                        targets=[ast.Attribute(value=ast.Name(id="self", ctx=ast.Load()), attr=fname, ctx=ast.Store())],
                        value=assign_val,
                    )
                )
            if not init_body:
                init_body.append(ast.Pass())

            init_fn = ast.FunctionDef(
                name="__init__",
                args=ast.arguments(posonlyargs=[], args=args_list, kwonlyargs=[], kw_defaults=[], defaults=defaults_list),
                body=init_body,
                decorator_list=[],
            )
            synth: list[ast.stmt] = [init_fn]

            if "__eq__" not in existing_methods:
                eq_src = (
                    f"def __eq__(self, other):\n"
                    f"    if type(self) is not type(other):\n"
                    f"        return False\n"
                    f"    return ({', '.join('self.' + f for f, _, _ in fields)},) == ({', '.join('other.' + f for f, _, _ in fields)},)\n"
                    if fields else
                    "def __eq__(self, other):\n    return type(self) is type(other)\n"
                )
                synth.append(ast.parse(eq_src).body[0])

            if frozen and "__hash__" not in existing_methods:
                hash_src = (
                    f"def __hash__(self):\n"
                    f"    return hash(({', '.join('self.' + f for f, _, _ in fields)},))\n"
                    if fields else
                    "def __hash__(self):\n    return hash(type(self))\n"
                )
                synth.append(ast.parse(hash_src).body[0])

            if "__repr__" not in existing_methods:
                r_parts = ", ".join(f"{f}={{self.{f}!r}}" for f, _, _ in fields)
                repr_src = f"def __repr__(self):\n    return f\"{node.name}({r_parts})\"\n"
                synth.append(ast.parse(repr_src).body[0])

            node.decorator_list = rem_decs
            node.body = synth + new_body
            changed = True
            return node

    new_tree = _DCTransformer().visit(tree)
    if not changed:
        return code
    ast.fix_missing_locations(new_tree)
    out = ast.unparse(new_tree)
    # Prune now-unused `from dataclasses import ...` if no longer referenced
    try:
        t2 = ast.parse(out)
        body2 = ast.Module(body=[n for n in t2.body if not isinstance(n, (ast.Import, ast.ImportFrom))], type_ignores=[])
        used2 = _collect_referenced_names(body2)
        kept = []
        for n in t2.body:
            if isinstance(n, ast.ImportFrom) and n.module == "dataclasses":
                rem_names = [a for a in n.names if (a.asname or a.name) in used2]
                if not rem_names:
                    continue
                n.names = rem_names
            kept.append(n)
        t2.body = kept
        ast.fix_missing_locations(t2)
        out = ast.unparse(t2)
    except Exception:
        pass
    return out


def _test_isolated_exec(code: str) -> tuple[bool, str]:
    """Verify module top-level definitions load cleanly inside an isolated namespace not in sys.modules."""
    try:
        compiled = compile(code, "<isolated_sandbox>", "exec")
        ns: dict[str, Any] = {"__name__": "__isolated_sandbox__", "__builtins__": __builtins__}
        # Only verify pure definition modules (skip scripts with top-level stdin/input calls)
        if re.search(r"(?m)^(?!\s*def\b|\s*class\b|\s*if\s+__name__).*?\b(input\s*\(|sys\.stdin)", code):
            return True, ""
        exec(compiled, ns)
        return True, ""
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def sanitize_python_candidate(code: str, prompt: str = "") -> tuple[str, list[str]]:
    """Static + isolated-namespace sanitizer (<5 ms) fixing deterministic sandbox incompatibilities."""
    if not code or not code.strip():
        return code, []
    notes: list[str] = []
    cur = code

    # 1. Prune unused restricted system imports (e.g. reflexive unused `import time` / `import os`)
    cur, dropped_imps = _prune_unused_restricted_imports(cur)
    if dropped_imps:
        notes.append(f"pruned_unused:{','.join(dropped_imps)}")

    # 2. Strip `from __future__ import annotations` when safe (or stringify annotations if needed)
    if re.search(r"^\s*from\s+__future__\s+import\s+annotations\b", cur, flags=re.M):
        without_fut = re.sub(r"^\s*from\s+__future__\s+import\s+annotations[^\n]*\n?", "", cur, flags=re.M)
        ok_nf, err_nf = _test_isolated_exec(without_fut)
        if ok_nf:
            cur = without_fut
            notes.append("stripped_future_annotations")
        elif "NoneType" in err_nf and "__dict__" in err_nf:
            desug = _desugar_simple_dataclasses(without_fut)
            ok_ds, _ = _test_isolated_exec(desug)
            if ok_ds:
                cur = desug
                notes.append("stripped_future_and_desugared_dataclass")
        else:
            # Try stripping function/method annotations if a forward reference caused NameError
            try:
                t_nf = ast.parse(without_fut)
                for n in ast.walk(t_nf):
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        n.returns = None
                        for a in n.args.posonlyargs + n.args.args + n.args.kwonlyargs:
                            a.annotation = None
                        if n.args.vararg:
                            n.args.vararg.annotation = None
                        if n.args.kwarg:
                            n.args.kwarg.annotation = None
                ast.fix_missing_locations(t_nf)
                cand_no_ann = _desugar_simple_dataclasses(ast.unparse(t_nf))
                ok_na, _ = _test_isolated_exec(cand_no_ann)
                if ok_na:
                    cur = cand_no_ann
                    notes.append("stripped_future_and_forward_anns")
            except Exception:
                pass

    # 3.Even if `__future__` wasn't present, check isolated `exec()` for Python 3.12 @dataclass bug
    ok_iso, err_iso = _test_isolated_exec(cur)
    if not ok_iso and "NoneType" in err_iso and "__dict__" in err_iso:
        desug2 = _desugar_simple_dataclasses(cur)
        ok_ds2, _ = _test_isolated_exec(desug2)
        if ok_ds2:
            cur = desug2
            notes.append("desugared_dataclass_isolated_exec")

    # 4. Flag any remaining restricted imports still actively used in pure algorithmic modules
    try:
        t_fin = ast.parse(cur)
        for n in t_fin.body:
            if isinstance(n, ast.Import):
                for a in n.names:
                    rm = a.name.split(".")[0]
                    if rm in _RESTRICTED_SYS_MODULES:
                        notes.append(f"active_restricted_import:{rm}")
            elif isinstance(n, ast.ImportFrom):
                rm = (n.module or "").split(".")[0]
                if rm in _RESTRICTED_SYS_MODULES or rm == "__future__":
                    notes.append(f"active_restricted_import:{rm}")
    except SyntaxError:
        pass

    return cur, notes


def has_unsafe_sandbox_imports(notes: list[str]) -> bool:
    return any(n.startswith("active_restricted_import:") for n in notes)


def compute_maximin_cvar_score(regime_scores: list[float]) -> float:
    """Compute 0.60 * mean + 0.40 * worst_k (CVaR) across synthetic regime scores."""
    if not regime_scores:
        return -1e9
    clean = [float(x) for x in regime_scores if isinstance(x, (int, float)) and math.isfinite(float(x))]
    if not clean:
        return -1e9
    mean_v = sum(clean) / len(clean)
    s_sorted = sorted(clean)
    k = max(1, min(2, len(s_sorted) // 2 or 1))
    worst_k = sum(s_sorted[:k]) / k
    return 0.60 * mean_v + 0.40 * worst_k


QUANT_HARNESS_PROMPT = (
    "Write a self-contained, deterministic Python ADVERSARIAL quantitative benchmark snippet (45-85 lines max) APPENDED "
    "after the candidate implementation to measure its CONTINUOUS OBJECTIVE QUALITY across 5 DIVERSE, NON-CANONICAL worlds "
    "faithful to <problem> specifically designed to FALSIFY hardcoded constants and naive linear fits: "
    "(1: shifted hidden scale 0.25x-4x off textbook defaults with NONLINEAR/piecewise/delayed physics, "
    "2: unannounced mid-episode structural break where hidden regime parameters jump 2x-3x or invert at t*, "
    "3: reactive/adaptive adversary or cascading fault/Byzantine equivocation exploiting predictable fixed rules, "
    "4: high-noise confounder / heavy-tailed shock world testing calibrated probabilities and zero false alarms, "
    "5: tight out-of-distribution tipping/boundary regime punishing BOTH irreversible collapse/lock-in AND timid over-throttling/under-utilization). "
    "Use ONLY pure Python stdlib (`math`, `random`, `collections`, `statistics` with fixed `random.seed(42)` — "
    "NEVER import `time`, `os`, `sys`, `numpy`, or `__future__`). "
    "Evaluate the exact CONTINUOUS objective / reward / profit / log-wealth / Brier-calibration / safety-and-liveness criteria defined in <problem> "
    "(comparing against a trivial no-action baseline so passive/timid policies score near 0.0). "
    "CRITICAL: NEVER emit flat binary `[1.0, 1.0, 1.0, 1.0, 1.0]` saturation — clamp every world score smoothly into `[0.0, 1.0]` "
    "(higher = better) so genuinely scale-invariant adaptive policies strictly outscore brittle hardcoded or linear-fit heuristics, and print ONLY one final line: "
    "`APEX_QUANT_SCORES: [s1, s2, s3, s4, s5]`. Output Python code only."
)
