"""Contract-Grounded Parallel Section Synthesizer for ApexSwarm v6.0 Lab.

Breaks the single-stream memory-bandwidth speed ceiling on real open-ended technical
architecture, systems design, and structured multi-deliverable engineering documents:

  1. Phase 1 (Planner, ~1.5s): Emits a compact JSON Blueprint + Shared Quantitative
     Contract (exact RAM/disk budgets, per-stage latencies, component names, and 4-5
     disjoint section assignments) with deterministic CPU consistency validation.
  2. Phase 2 (Zero-Copy Parallel Fan-Out, ~3-5s @ 650-900 agg tok/s on 8L MoE):
     All sections share a byte-identical system prompt + quantitative contract (for
     ~95% Splash radix KV prefix cache hit) and generate simultaneously in parallel.
  3. Phase 3 (Deterministic Structural Audit + Surgical Repair):
     Verifies completeness, Markdown tables (if requested), absence of truncation,
     and repairs ONLY any failing section without re-running healthy lanes.

Strictly scoped: NEVER triggers on short Q&A, code-only tasks, patches/diffs, JSON-only
queries, HTML/SVG apps, tool-calling turns, vision turns, or creative/imaginative prose
(which remain routed to ApexForge v5.7).
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
import json
import os
import re
import time
from typing import Any, Awaitable, Callable


def is_parallel_writer_enabled() -> bool:
    """Default ON in ApexSwarm v6.0 Lab (opt-out via APEX_PARALLEL_WRITER=0)."""
    return os.environ.get("APEX_PARALLEL_WRITER", "1").strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


_TECH_DESIGN_RE = re.compile(
    r"\b(?:architect\w*|arquitectura|system\s+design|dise[ñn]a|design\s+(?:a|an|the)\s+"
    r"(?:local|distributed|scalable|high|low|real|hybrid|production|technical|end-to-end)|"
    r"technical\s+(?:spec\w*|report|design|blueprint|proposal)|informe\s+t[eé]cnico|"
    r"especificaci[oó]n\s+t[eé]cnica|pipeline|indexing|indexaci[oó]n|trade-?offs?|"
    r"presupuesto\s+(?:num[eé]rico|de\s+ram|de\s+memoria)|latency\s+budget|latencias?)\b",
    re.I,
)

_EXCLUDE_WRITER_RE = re.compile(
    r"(?:<<<<<<<\s*SEARCH|diff\s+--git|\bunified\s+diff\b|\bgit\s+patch\b|"
    r"\breturn\s+only\s+(?:valid\s+)?(?:python|javascript|json|code|html|svg)\b|"
    r"\bdevuelve\s+(?:solo|s[oó]lo)\s+(?:un\s+|una\s+)?(?:json|c[oó]digo|python)\b|"
    r"\bwrite\s+(?:a\s+)?(?:short\s+story|poem|novel|essay|fiction|cuento|poema|relato|novela)\b|"
    r"\bimplement\s+`?[a-zA-Z_]\w*\s*\(|```(?:python|javascript|typescript|rust|go|cpp|html)\b)",
    re.I,
)

_NUMBERED_ITEM_RE = re.compile(r"(?:^|[\s:;,(])([1-8])\s*[).]\s+\S")
_TABLE_REQUEST_RE = re.compile(r"\b(?:markdown\s+table|tabla\s+markdown|tabla\s+comparativa|comparison\s+table)\b", re.I)
_SPANISH_CUE_RE = re.compile(
    r"\b(?:dise[ñn]a|arquitectura|incluye|presupuesto|memoria|latencia|tabla|comparativa|"
    r"mediante|consulta|archivos|sistema|rendimiento|c[oó]digo|local)\b",
    re.I,
)


@dataclass(frozen=True)
class ParallelDocSpec:
    language: str
    item_count: int
    requires_table: bool
    target_sections: int


@dataclass
class ParallelDocResult:
    markdown: str
    sections: list[tuple[str, str]]
    shared_facts: dict[str, Any]
    wall_sec: float
    plan_sec: float
    emit_sec: float
    repaired_sections: list[str]
    usage: dict[str, int]


def detect_parallel_document_request(prompt: str) -> ParallelDocSpec | None:
    """Detect structured multi-deliverable technical architecture/design prompts."""
    txt = (prompt or "").strip()
    if len(txt) < 120 or len(txt) > 12000:
        return None
    if _EXCLUDE_WRITER_RE.search(txt):
        return None
    if not _TECH_DESIGN_RE.search(txt):
        return None

    # Respect imaginative/creative ideation prompts so ApexForge v5.7 handles them untouched
    try:
        from inkling_lab import creative_evolve as _ce
        if _ce.is_prose_creative_prompt(txt) or _ce.has_imaginative_ideation_mandate(txt):
            return None
    except Exception:
        pass

    nums = sorted({int(m.group(1)) for m in _NUMBERED_ITEM_RE.finditer(txt)})
    has_numbered_deliverables = len(nums) >= 3 and nums[0] == 1
    requires_table = bool(_TABLE_REQUEST_RE.search(txt))

    # Also match rich multi-aspect architecture prompts with >=3 distinct engineering facets
    facet_cues = [
        r"\b(?:ram|memory|memoria|disk|disco|storage|almacenamiento|mb|gb)\b",
        r"\b(?:latency|latencia|throughput|ms|p95|p99|qps|tok/s)\b",
        r"\b(?:merkle|watcher|cache|index|índice|indice|shard|replicat|invalidaci[oó]n|invalidation)\b",
        r"\b(?:trade-?offs?|comparativ[ao]|table|tabla|benchmark|bottleneck|cuello\s+de\s+botella)\b",
        r"\b(?:pipeline|protocol|schema|concurrency|concurrencia|threading|async|lock)\b",
    ]
    facet_hits = sum(1 for pat in facet_cues if re.search(pat, txt, re.I))

    if not has_numbered_deliverables and facet_hits < 4:
        return None

    _m_olang = re.search(r"\[Output language requirement:[^\]]*\bin\s+([A-Za-zÀ-ÿ_-]+)", txt, re.I)
    if _m_olang:
        _raw_ol = _m_olang.group(1).strip().lower()
        lang = "es" if _raw_ol in ("spanish", "español", "espanol", "es") else ("en" if _raw_ol in ("english", "en") else _raw_ol)
    else:
        lang = "es" if len(_SPANISH_CUE_RE.findall(txt)) >= 2 else "en"
    # Scale to 6-8 balanced parallel lanes to saturate Splash 1.7.8 8-lane 902 tok/s sweet spot!
    _n_req = len(nums) if has_numbered_deliverables else 4
    target_sections = 8 if (_n_req >= 6 or len(txt) >= 750) else 6
    return ParallelDocSpec(
        language=lang,
        item_count=len(nums),
        requires_table=requires_table,
        target_sections=target_sections,
    )


def _add_usage(acc: dict[str, int], u: dict[str, Any] | None) -> None:
    if not isinstance(u, dict):
        return
    p = int(u.get("prompt_tokens") or 0)
    c = int(u.get("completion_tokens") or 0)
    t = int(u.get("total_tokens") or (p + c))
    acc["prompt_tokens"] = acc.get("prompt_tokens", 0) + p
    acc["completion_tokens"] = acc.get("completion_tokens", 0) + c
    acc["total_tokens"] = acc.get("total_tokens", 0) + t


def _extract_json_dict(raw: str) -> dict[str, Any] | None:
    txt = (raw or "").strip()
    if not txt:
        return None
    fences = re.findall(r"```(?:json)?\s*\n(.*?)\n```", txt, flags=re.S | re.I)
    candidates = [*reversed(fences), txt]
    dec = json.JSONDecoder()
    for cand in candidates:
        s = cand.strip()
        try:
            obj = json.loads(s)
            if isinstance(obj, dict):
                return obj
        except Exception:
            pass
        idx = s.find("{")
        if idx >= 0:
            try:
                obj, _ = dec.raw_decode(s[idx:])
                if isinstance(obj, dict):
                    return obj
            except Exception:
                continue
    return None


def _reconcile_numeric_contract(shared_facts: dict[str, Any]) -> dict[str, Any]:
    """Deterministic CPU arithmetic check: reconcile stage sums if numeric breakdown dicts exist."""
    if not isinstance(shared_facts, dict):
        return {}
    out = dict(shared_facts)
    for k, v in list(out.items()):
        if isinstance(v, dict) and len(v) >= 2:
            total_keys = [sk for sk in v if any(t in sk.lower() for t in ("total", "sum", "end_to_end", "e2e"))]
            part_vals = [
                float(sv)
                for sk, sv in v.items()
                if sk not in total_keys and isinstance(sv, (int, float)) and not isinstance(sv, bool)
            ]
            if total_keys and len(part_vals) >= 2:
                exact_sum = round(sum(part_vals), 2)
                updated = dict(v)
                updated[total_keys[0]] = int(exact_sum) if exact_sum.is_integer() else exact_sum
                out[k] = updated
    return out


async def run_parallel_writer(
    prompt: str,
    spec: ParallelDocSpec,
    *,
    planner_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    planner_model: str,
    worker_chat: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
    worker_model: str,
    on_progress: Callable[[str], Awaitable[None]] | None = None,
) -> ParallelDocResult | None:
    """Execute 2-phase Contract-Grounded Parallel Section Synthesis."""
    t0 = time.perf_counter()
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    lang_name = "Spanish" if spec.language == "es" else ("English" if spec.language == "en" else spec.language.capitalize())

    if on_progress is not None:
        await on_progress(
            f"[ApexSwarm · Parallel Writer] Planning quantitative contract + {spec.target_sections} disjoint sections...\n"
        )

    plan_sys = (
        "You are a principal systems architect planning a parallel multi-section technical document. "
        "Return ONLY a compact valid JSON object (no markdown fences, no commentary) with keys:\n"
        '  "title": concise document title in the user\'s language,\n'
        '  "shared_facts": COMPACT dict (at most 10 concise keys: total RAM MB/GB, total disk MB/GB, '
        'a flat latency_ms dict whose values sum to total_ms, and 3-4 key component names),\n'
        f'  "sections": array of {spec.target_sections} strictly non-overlapping section objects, each with:\n'
        '    {"id": "s1", "heading": "## 1. ...", "must_cover": "1-sentence scope", '
        '"requires_table": true/false, "target_words": 300}.\n'
        f"Language for title & headings MUST be {lang_name}. "
        + (
            "Exactly ONE dedicated section MUST have requires_table=true for the requested Markdown comparison table. "
            if spec.requires_table
            else ""
        )
        + "Keep the ENTIRE JSON object compact (under 450 tokens)."
    )

    plan_resp = await planner_chat(
        {
            "model": planner_model,
            "messages": [
                {"role": "system", "content": plan_sys},
                {"role": "user", "content": prompt[:6000]},
            ],
            "max_tokens": 1200,
            "temperature": 0.05,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
    )
    _add_usage(usage, plan_resp.get("usage"))
    plan_raw = (((plan_resp.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    plan = _extract_json_dict(plan_raw)
    if not isinstance(plan, dict) or not isinstance(plan.get("sections"), list) or len(plan["sections"]) < 3:
        return None

    sections_spec: list[dict[str, Any]] = []
    for idx, s in enumerate(plan["sections"][:8]):
        if not isinstance(s, dict):
            continue
        heading = str(s.get("heading") or f"## {idx + 1}. Section {idx + 1}").strip()
        if not heading.startswith("#"):
            heading = f"## {heading}"
        must_cover = str(s.get("must_cover") or "").strip()
        if not must_cover:
            continue
        sections_spec.append(
            {
                "id": str(s.get("id") or f"s{idx + 1}"),
                "heading": heading,
                "must_cover": must_cover,
                "requires_table": bool(s.get("requires_table", False)),
                "target_words": max(180, min(480, int(s.get("target_words") or 280))),
            }
        )
    if len(sections_spec) < 3:
        return None
    if spec.requires_table and not any(s["requires_table"] for s in sections_spec):
        sections_spec[-1]["requires_table"] = True

    doc_title = str(plan.get("title") or "").strip()
    shared_facts = _reconcile_numeric_contract(
        plan.get("shared_facts") if isinstance(plan.get("shared_facts"), dict) else {}
    )
    plan_sec = time.perf_counter() - t0

    # Phase 2: Zero-Copy KV Shared Prefix Parallel Fan-Out across all sections!
    contract_json = json.dumps(shared_facts, ensure_ascii=False, indent=2)
    outline_str = "\n".join(f"- {s['heading']}: {s['must_cover']}" for s in sections_spec)
    if spec.language == "es":
        shared_sys = (
            "Eres un arquitecto principal de sistemas redactando UNA sección asignada de un documento técnico unificado íntegramente en ESPAÑOL.\n"
            "REGLAS ESTRICTAS:\n"
            "1) Escribe TODO el texto en español técnico preciso (incluyendo tildes: arquitectura, memoria, latencia, índice, consulta, archivos). Nunca escribas párrafos en inglés.\n"
            "2) Redacta ÚNICAMENTE tu sección asignada, empezando directamente por su encabezado Markdown exacto.\n"
            "3) Respeta al milímetro CADA cifra, unidad (MB/GB/ms), estructura de datos e invariante del Contrato Cuantitativo Compartido para garantizar coherencia numérica total.\n"
            "4) No repitas contenido asignado a otras secciones. Cero relleno, cero metanotas, máxima densidad técnica (fórmulas, estructuras en bytes, cuellos de botella y mecánica de hardware/SO).\n\n"
            f"<solicitud_usuario>\n{prompt[:5000]}\n</solicitud_usuario>\n\n"
            f"<contrato_cuantitativo_compartido>\n{contract_json[:2800]}\n</contrato_cuantitativo_compartido>\n\n"
            f"<indice_documento>\n{outline_str}\n</indice_documento>"
        )
    else:
        shared_sys = (
            f"You are a principal systems architect writing ONE assigned section of a unified technical design document in {lang_name}.\n"
            "STRICT RULES:\n"
            "1) Write ONLY your assigned section, starting directly with its exact Markdown heading.\n"
            "2) Honor EVERY canonical number, unit (MB/GB/ms), data structure, and invariant in the Shared Quantitative Contract below so the full document is 100% numerically consistent.\n"
            "3) Do NOT repeat content owned by other sections. Zero fluff, zero meta-commentary, zero filler intros/outros.\n"
            "4) Use crisp engineering precision: concrete equations, byte layouts, failure modes, and exact hardware/OS mechanics.\n\n"
            f"<user_request>\n{prompt[:5000]}\n</user_request>\n\n"
            f"<shared_quantitative_contract>\n{contract_json[:2800]}\n</shared_quantitative_contract>\n\n"
            f"<document_outline>\n{outline_str}\n</document_outline>"
        )

    if on_progress is not None:
        await on_progress(
            f"[ApexSwarm · Parallel Writer] Blueprint ready ({plan_sec:.1f}s) -> streaming {len(sections_spec)} sections in parallel on {worker_model}...\n"
        )

    t_emit0 = time.perf_counter()

    async def _write_section(idx: int, sec: dict[str, Any]) -> tuple[int, str, str, str]:
        if idx > 0:
            # Tiny 100ms stagger primes Splash radix KV cache on shared_sys (~95% prefix hit!)
            await asyncio.sleep(0.10)
        table_rule = (
            " MUST include a comprehensive, well-formatted Markdown comparison table (`| Col | ... |` with `|---|---|` header separator) quantifying concrete trade-offs."
            if sec["requires_table"]
            else ""
        )
        if spec.language == "es":
            es_table = (
                " DEBE incluir una tabla Markdown comparativa completa (`| Col | ... |` con separador `|---|---|`) cuantificando trade-offs concretos."
                if sec["requires_table"]
                else ""
            )
            usr = (
                f"Redacta ÚNICAMENTE la sección `{sec['id']}` íntegramente en español técnico:\n"
                f"Encabezado: {sec['heading']}\n"
                f"Alcance: {sec['must_cover']}\n"
                f"Extensión objetivo: ~{sec['target_words']} palabras en español.{es_table}\n"
                "Empieza directamente con el encabezado."
            )
        else:
            usr = (
                f"Write ONLY section `{sec['id']}`:\n"
                f"Heading: {sec['heading']}\n"
                f"Scope: {sec['must_cover']}\n"
                f"Target length: ~{sec['target_words']} words in {lang_name}.{table_rule}\n"
                "Start immediately with the heading."
            )
        resp = await worker_chat(
            {
                "model": worker_model,
                "messages": [
                    {"role": "system", "content": shared_sys},
                    {"role": "user", "content": usr},
                ],
                "max_tokens": 950,
                "temperature": 0.25,
                "stream": False,
                "chat_template_kwargs": {"enable_thinking": False},
            }
        )
        _add_usage(usage, resp.get("usage"))
        ch0 = (resp.get("choices") or [{}])[0]
        content = ((ch0.get("message") or {}).get("content") or "").strip()
        finish = str(ch0.get("finish_reason") or "stop")
        return idx, sec["id"], content, finish

    emitted = await asyncio.gather(*(_write_section(i, s) for i, s in enumerate(sections_spec)))
    emitted.sort(key=lambda x: x[0])

    # Phase 3: Deterministic structural audit + surgical single-section repair ONLY if broken
    repaired_sections: list[str] = []
    final_sections: list[tuple[str, str]] = []
    to_repair: list[tuple[int, dict[str, Any], str]] = []

    for idx, sid, content, finish in emitted:
        sec = sections_spec[idx]
        issue = ""
        if len(content) < 180:
            issue = "section too short or empty"
        elif finish == "length":
            issue = "section truncated (finish_reason=length)"
        elif sec["requires_table"] and not ("|" in content and "---" in content):
            issue = "missing required Markdown table with | and --- separator"
        if issue:
            to_repair.append((idx, sec, issue))
        final_sections.append((sid, content))

    if to_repair:
        async def _repair_sec(idx: int, sec: dict[str, Any], issue: str) -> tuple[int, str, str, str]:
            resp = await worker_chat(
                {
                    "model": worker_model,
                    "messages": [
                        {"role": "system", "content": shared_sys},
                        {
                            "role": "user",
                            "content": (
                                f"Rewrite section `{sec['id']}` ({sec['heading']}) in {lang_name} fixing: {issue}.\n"
                                f"Scope: {sec['must_cover']}.\n"
                                + (
                                    "MUST contain a complete Markdown table with `|` columns and `|---|` separator.\n"
                                    if sec["requires_table"]
                                    else ""
                                )
                                + "Keep concise (~240 words), complete, and start directly with the heading."
                            ),
                        },
                    ],
                    "max_tokens": 1200,
                    "temperature": 0.15,
                    "stream": False,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
            )
            _add_usage(usage, resp.get("usage"))
            ch_r = (resp.get("choices") or [{}])[0]
            raw = ((ch_r.get("message") or {}).get("content") or "").strip()
            fin_r = str(ch_r.get("finish_reason") or "stop")
            return idx, sec["id"], raw, fin_r

        rep_res = await asyncio.gather(*(_repair_sec(i, s, iss) for i, s, iss in to_repair))
        for idx, sid, fixed, fin_r in rep_res:
            sec = sections_spec[idx]
            table_ok = (not sec["requires_table"]) or ("|" in fixed and "---" in fixed)
            if fixed and len(fixed) >= 180 and fin_r != "length" and table_ok:
                final_sections[idx] = (sid, fixed)
                repaired_sections.append(sid)
            else:
                return None

    emit_sec = time.perf_counter() - t_emit0
    parts: list[str] = []
    if doc_title:
        title_line = doc_title if doc_title.startswith("#") else f"# {doc_title}"
        parts.append(title_line)
    for _, body_txt in final_sections:
        if body_txt:
            parts.append(body_txt.strip())

    markdown = "\n\n".join(parts).strip()
    if len(markdown) < 800:
        return None
    if spec.requires_table and not ("|" in markdown and "---" in markdown):
        return None

    return ParallelDocResult(
        markdown=markdown,
        sections=final_sections,
        shared_facts=shared_facts,
        wall_sec=round(time.perf_counter() - t0, 3),
        plan_sec=round(plan_sec, 3),
        emit_sec=round(emit_sec, 3),
        repaired_sections=repaired_sections,
        usage=usage,
    )
