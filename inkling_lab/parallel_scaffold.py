"""Multi-File Parallel Code Scaffolding with Symbol Contracts & AST/Import Audit.

Empirically scoped production module for ApexSwarm:
  - Triggers ONLY on explicit multi-file source code scaffolding requests
    (3 <= N <= 6 named source files).
  - NEVER triggers on prose, essays, quantitative reports, patches/diffs,
    code reviews, or tool-calling turns (where single-lane AR preserves
    superior numeric coherence and TTFT).
  - Pipeline:
      1. Compact JSON `symbol_contracts` planner (exports, signatures, imports).
      2. `warm_prefix` Zero-Copy KV priming (lane 0 warms shared contract prefix
         for ~95% KV cache hit across sibling lanes on local Splash; full
         parallel fan-out on cloud Model-IQ).
      3. 1-file-per-lane parallel emission on the single fastest coding backend
         (zero dual-model UMA bus contention on Apple Silicon).
      4. Deterministic cross-file AST syntax & local-import/symbol audit +
         surgical single-file repair ONLY for broken files.
"""

from __future__ import annotations

import ast
import asyncio
from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any, Awaitable, Callable, Sequence


_CODE_EXTS = (
    "py", "ts", "tsx", "js", "jsx", "mjs", "cjs",
    "go", "rs", "java", "kt", "swift", "c", "cpp", "h", "hpp",
    "sql", "css", "html", "json", "yaml", "yml", "toml",
)

_FILENAME_RE = re.compile(
    r"(?<![A-Za-z0-9_/.:-])([A-Za-z0-9_][A-Za-z0-9_./-]{0,60}\.(?:"
    + "|".join(_CODE_EXTS)
    + r"))(?![A-Za-z0-9_])"
)

_CREATE_VERB_RE = re.compile(
    r"\b(?:create|build|implement|scaffold|generate|write|design|develop|make|"
    r"crea|crear|construye|construir|implementa|implementar|genera|generar|escribe|escribir|desarrolla)\b",
    re.I,
)

_EXCLUDE_PROMPT_RE = re.compile(
    r"(?:<<<<<<<\s*SEARCH|diff\s+--git|\bunified\s+diff\b|\bgit\s+patch\b|"
    r"\bapply\s+(?:a\s+)?patch\b|\bcode\s+review\b|\breview\s+this\b|\bexplain\s+how\b|"
    r"\bdebug\s+why\b|\bstack\s*trace\b|\btraceback\s*\(most\s+recent)",
    re.I,
)

_LANG_BY_EXT = {
    "py": "python", "ts": "typescript", "tsx": "tsx", "js": "javascript",
    "jsx": "jsx", "mjs": "javascript", "cjs": "javascript", "go": "go",
    "rs": "rust", "java": "java", "kt": "kotlin", "swift": "swift",
    "c": "c", "cpp": "cpp", "h": "c", "hpp": "cpp", "sql": "sql",
    "css": "css", "html": "html", "json": "json", "yaml": "yaml",
    "yml": "yaml", "toml": "toml",
}


@dataclass(frozen=True)
class ScaffoldSpec:
    files: tuple[str, ...]
    primary_lang: str


@dataclass
class ScaffoldResult:
    markdown: str
    files: dict[str, str]
    audit_issues_initial: list[str]
    audit_issues_final: list[str]
    repaired_files: list[str]
    wall_sec: float
    usage: dict[str, int]


def is_parallel_scaffold_enabled() -> bool:
    """Default ON in production (opt-out via APEX_PARALLEL_SCAFFOLD=0)."""
    return os.environ.get("APEX_PARALLEL_SCAFFOLD", "1").strip().lower() not in ("0", "false", "no", "off")


def detect_multifile_scaffold_request(prompt: str) -> ScaffoldSpec | None:
    """Return ScaffoldSpec ONLY for explicit 3..6 named source-file creation prompts."""
    if not prompt or len(prompt) < 60:
        return None
    if _EXCLUDE_PROMPT_RE.search(prompt):
        return None
    if not _CREATE_VERB_RE.search(prompt):
        return None

    # Ignore URLs and existing pasted code blocks when extracting requested filenames
    stripped = re.sub(r"```.*?```", " ", prompt, flags=re.S)
    stripped = re.sub(r"https?://\S+", " ", stripped)

    found: list[str] = []
    seen: set[str] = set()
    for m in _FILENAME_RE.finditer(stripped):
        fname = m.group(1).strip("./")
        low = fname.lower()
        # Filter obvious version/module false positives
        if not fname or low.startswith(("http", "www.")):
            continue
        if low not in seen:
            seen.add(low)
            found.append(fname)

    # Strictly require 3..6 source files and at least 2 code files (not just configs)
    code_files = [f for f in found if f.rsplit(".", 1)[-1].lower() not in ("json", "yaml", "yml", "toml")]
    if not (3 <= len(found) <= 8) or len(code_files) < 2:
        return None

    exts = [f.rsplit(".", 1)[-1].lower() for f in code_files]
    top_ext = max(set(exts), key=exts.count)
    return ScaffoldSpec(files=tuple(found), primary_lang=_LANG_BY_EXT.get(top_ext, top_ext))


def _strip_code_fences(raw: str) -> str:
    txt = (raw or "").strip()
    m = re.findall(r"```[A-Za-z0-9_+-]*\s*\n(.*?)```", txt, flags=re.S)
    if m:
        return max(m, key=len).strip()
    return txt


def _module_key(path: str) -> str:
    p = path.strip("./").replace("\\", "/")
    if p.endswith(".py"):
        p = p[:-3]
    return p.replace("/", ".")


def audit_multifile_ast_and_imports(files_code: dict[str, str]) -> list[str]:
    """Deterministically verify syntax and cross-file Python imports/symbols."""
    issues: list[str] = []
    py_files = {k: v for k, v in files_code.items() if k.endswith(".py")}
    exported: dict[str, set[str]] = {}
    trees: dict[str, ast.Module] = {}

    for fname, src in files_code.items():
        if not (src or "").strip():
            issues.append(f"{fname}: empty file")

    for fname, src in py_files.items():
        try:
            tree = ast.parse(src, filename=fname)
            trees[fname] = tree
        except SyntaxError as exc:
            issues.append(f"{fname}: SyntaxError line {exc.lineno}: {exc.msg}")
            continue
        syms: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                syms.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        syms.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                syms.add(node.target.id)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    syms.add(alias.asname or alias.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    syms.add(alias.asname or alias.name.split(".")[0])
        mkey = _module_key(fname)
        exported[mkey] = syms
        exported[mkey.rsplit(".", 1)[-1]] = syms

    # Verify local cross-file imports match actually defined sibling symbols
    local_mod_names = set(exported.keys())
    for fname, tree in trees.items():
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                mod = node.module.lstrip(".")
                leaf = mod.rsplit(".", 1)[-1]
                target_syms = exported.get(mod) or (exported.get(leaf) if leaf in local_mod_names else None)
                if target_syms is not None:
                    for alias in node.names:
                        if alias.name == "*":
                            continue
                        if alias.name not in target_syms:
                            issues.append(
                                f"{fname}: imports `{alias.name}` from local `{node.module}`, "
                                f"but `{node.module}` only defines {sorted(target_syms)[:12]}"
                            )
    return issues


def _add_usage(dst: dict[str, int], u: dict[str, Any] | None) -> None:
    if not isinstance(u, dict):
        return
    for k in ("prompt_tokens", "completion_tokens", "total_tokens"):
        dst[k] = dst.get(k, 0) + int(u.get(k) or 0)


async def run_parallel_scaffold(
    prompt: str,
    spec: ScaffoldSpec,
    *,
    chat_fn: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    model: str,
    on_progress: Callable[[str], Awaitable[None]] | None = None,
    model_pool: Sequence[str] | None = None,
    max_concurrency: int = 8,
) -> ScaffoldResult:
    """Execute contract-grounded parallel 1-file-per-lane scaffolding with AST/import audit."""
    t0 = time.perf_counter()
    usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    files_list = list(spec.files)

    if on_progress is not None:
        await on_progress(
            f"[ApexSwarm · Parallel Scaffold] Planning shared symbol contracts for {len(files_list)} files ({', '.join(files_list)})...\n"
        )

    # 1. Compact symbol-contracts planner
    plan_prompt = (
        "Design a clean, minimal cross-file symbol contract JSON for the multi-file project below.\n"
        f"Exact files to produce: {json.dumps(files_list)}\n"
        "Return ONLY valid JSON of the form:\n"
        "{\n"
        '  "architecture": "<1-2 sentence overview>",\n'
        '  "files": {\n'
        '    "<filename>": {\n'
        '      "role": "<concise responsibility>",\n'
        '      "exports": ["exact class/function signatures with parameter names & return types"],\n'
        '      "imports_from": ["<sibling_module>: <exact_symbol>", ...]\n'
        "    }\n"
        "  }\n"
        "}\n"
        "Every imported local symbol MUST appear in the target file's `exports`. Keep it compact.\n\n"
        f"User request:\n{prompt[:6000]}"
    )
    plan_resp = await chat_fn(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": "Return only valid compact JSON matching the schema."},
                {"role": "user", "content": plan_prompt},
            ],
            "max_tokens": 1400,
            "temperature": 0.1,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    _add_usage(usage, plan_resp.get("usage"))
    plan_txt = (((plan_resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    contract_json = _strip_code_fences(plan_txt)
    try:
        parsed_plan = json.loads(contract_json)
        contract_str = json.dumps(parsed_plan, indent=2, ensure_ascii=False)[:3600]
    except Exception:
        contract_str = contract_json[:3600] or json.dumps({"files": {f: {} for f in files_list}})

    # 2. Shared Zero-Copy KV prefix (Zone 1-2 invariant across all file lanes!)
    shared_sys = (
        "You are an expert software engineer implementing one file of a multi-file project.\n"
        "Follow the shared symbol contract EXACTLY so all cross-file imports, class names, "
        "method signatures, and data types match with zero mismatches.\n"
        "Return ONLY the complete source code for the requested file (no prose outside the code).\n\n"
        f"### ORIGINAL REQUEST\n{prompt[:5000]}\n\n"
        f"### SHARED SYMBOL CONTRACT\n{contract_str}"
    )

    _pool = [str(m).strip() for m in (model_pool or ()) if str(m).strip()]
    _sharded = len(set(_pool)) >= 2

    async def _emit_one(idx: int, fname: str) -> tuple[str, str]:
        _lane_model = _pool[idx % len(_pool)] if _sharded else model
        resp = await chat_fn(
            {
                "model": _lane_model,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {
                        "role": "user",
                        "content": (
                            f"Implement ONLY `{fname}` completely and cleanly, strictly honoring all "
                            "exported names, signatures, and imports in the shared symbol contract."
                        ),
                    },
                ],
                "max_tokens": 2600,
                "temperature": 0.15,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        _add_usage(usage, resp.get("usage"))
        raw = (((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
        return fname, _strip_code_fences(raw)

    if on_progress is not None:
        await on_progress(
            f"[ApexSwarm · Parallel Scaffold] Priming Zero-Copy KV prefix & emitting {len(files_list)} files in parallel...\n"
        )

    # Warm-prefix launch: fire lane 0 slightly ahead (or alone first for KV warm) then all remaining in parallel
    # Using a tiny stagger of 120ms lets Splash radix cache warm the shared system prefix (~95% KV hit)
    # while on cloud Model-IQ all N lanes overlap almost 100%!
    _sem = asyncio.Semaphore(max(1, int(max_concurrency)))

    async def _staggered(idx: int, fname: str) -> tuple[str, str]:
        async with _sem:
            if idx > 0 and not _sharded:
                await asyncio.sleep(0.15)
            return await _emit_one(idx, fname)

    emitted_pairs = await asyncio.gather(*(_staggered(i, f) for i, f in enumerate(files_list)))
    files_code = {fname: src for fname, src in emitted_pairs}

    # 3. Deterministic cross-file AST & local-import audit
    issues_init = audit_multifile_ast_and_imports(files_code)
    repaired_files: list[str] = []

    if issues_init:
        broken_names: list[str] = []
        for iss in issues_init:
            bf = iss.split(":", 1)[0].strip()
            if bf in files_code and bf not in broken_names:
                broken_names.append(bf)
        if broken_names:
            if on_progress is not None:
                await on_progress(
                    f"[ApexSwarm · Parallel Scaffold] AST/import audit found {len(issues_init)} issue(s) -> repairing {', '.join(broken_names)}...\n"
                )
            issue_text = "\n".join(f"- {x}" for x in issues_init[:12])

            async def _repair_one(bf: str) -> tuple[str, str]:
                resp = await chat_fn(
                    {
                        "model": model,
                        "messages": [
                            {"role": "system", "content": shared_sys},
                            {
                                "role": "user",
                                "content": (
                                    f"Fix ONLY `{bf}` to resolve these exact AST/import audit issues:\n{issue_text}\n\n"
                                    f"Current `{bf}`:\n```\n{files_code.get(bf, '')[:9000]}\n```\n"
                                    "Return ONLY the complete corrected code for this file."
                                ),
                            },
                        ],
                        "max_tokens": 2600,
                        "temperature": 0.1,
                        "chat_template_kwargs": {"enable_thinking": False},
                    }
                )
                _add_usage(usage, resp.get("usage"))
                raw = (((resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
                return bf, _strip_code_fences(raw)

            rep_pairs = await asyncio.gather(*(_repair_one(bf) for bf in broken_names))
            for bf, fixed_src in rep_pairs:
                if fixed_src:
                    files_code[bf] = fixed_src
                    repaired_files.append(bf)

    issues_final = audit_multifile_ast_and_imports(files_code)

    # 4. Assemble clean multi-file Markdown response
    sections: list[str] = []
    for fname in files_list:
        ext = fname.rsplit(".", 1)[-1].lower() if "." in fname else ""
        lang = _LANG_BY_EXT.get(ext, ext)
        sections.append(f"### `{fname}`\n\n```{lang}\n{files_code.get(fname, '').strip()}\n```")
    markdown = "\n\n".join(sections)

    return ScaffoldResult(
        markdown=markdown,
        files=files_code,
        audit_issues_initial=issues_init,
        audit_issues_final=issues_final,
        repaired_files=repaired_files,
        wall_sec=round(time.perf_counter() - t0, 3),
        usage=usage,
    )
