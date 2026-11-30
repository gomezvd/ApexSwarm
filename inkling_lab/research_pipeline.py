"""Deep Research pipeline for ApexSwarm (proxy/brain architecture — never replaces the harness).

Provides two complementary modes:
1. Direct / non-tool requests (`problem_kind == "research"`):
   - Phase 1: Fast orthogonal research decomposition (sub-questions, criteria, pitfalls).
   - Phase 2: Parallel multi-angle analysis over Zero-Copy shared KV prefix using research-specific
     axes (Evidence & Consensus, Counter-Evidence & Critique, Structured Comparison, Quantitative/Actionable).
   - Optional quantitative `run_python` REPL verification when numerical calculations are present.
   - Phase 3: High-effort editorial synthesis tailored to structured research reports.
   - Phase 4: Deterministic anti-hallucination citation/URL gate (never fabricates external URLs).
2. Harness / tool-using requests (`tools` present):
   - Exports `RESEARCH_TOOL_GUIDANCE` for shared-KV-prefix injection in `tool_swarm.py`, letting the
     external harness own web search / file reading while ApexSwarm amplifies planning and synthesis.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
import re
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from apex_utils import extract_json_object  # noqa: E402
from inkling_lab.routing import (
    _add_swarm_usage,
    _extract_reasoning_text,
    _looks_quantitative_reasoning,
    _replace_text_preserving_images,
    _text_of,
)


RESEARCH_GUIDANCE_HEADER = "[DEEP RESEARCH METHODOLOGY]"

RESEARCH_TOOL_GUIDANCE = (
    f"{RESEARCH_GUIDANCE_HEADER}\n"
    "You are operating in Deep Research mode inside a tool-using harness:\n"
    "- Decompose the question into 3-5 orthogonal sub-questions before diving in.\n"
    "- Batch complementary read/search tool calls in parallel when your harness supports multiple tool calls per turn.\n"
    "- Ground every factual claim, number, and citation strictly in retrieved tool outputs or user-provided context; "
    "NEVER fabricate URLs, DOIs, paper titles, or statistics.\n"
    "- Actively look for counter-evidence, limitations, and conflicting sources, and note explicit gaps.\n"
    "- Once sufficient primary evidence is gathered, synthesize a clear, structured report in the user's language."
)

RESEARCH_ANGLES: tuple[str, ...] = (
    "Axis 1 — Primary Evidence, Mechanisms & State of the Art: establish verified core facts, "
    "underlying mechanisms, exact definitions, chronology, and areas of strong consensus grounded in the prompt/context.",
    "Axis 2 — Counter-Evidence, Limitations & Methodological Critique: surface failure modes, "
    "exceptions, conflicting viewpoints, hidden assumptions, biases, and explicit gaps or uncertainties.",
    "Axis 3 — Structured Comparison & Decision Trade-offs: organize options/approaches along clear "
    "evaluation criteria, trade-offs, operational constraints, and concrete scenarios where each wins or fails.",
    "Axis 4 — Quantitative Audit & Actionable Synthesis: verify orders of magnitude, rates, and "
    "quantitative claims, flag facts sensitive to knowledge cutoff that require external primary-source checks, "
    "and derive concrete, prioritized recommendations.",
)

_URL_RE = re.compile(r"https?://[^\s<>()\[\]\"\'`]+", re.I)
_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)\)")
_SAFE_EXAMPLE_HOSTS = ("example.com", "example.org", "example.net", "localhost", "127.0.0.1")


def _normalize_url(url: str) -> str:
    return url.rstrip(".,;:!?)]}\"'").strip().lower()


def extract_context_urls(messages: list[dict[str, Any]]) -> set[str]:
    """Collect all URLs explicitly present in user, system, developer, or tool messages."""
    urls: set[str] = set()
    for msg in messages or []:
        role = str(msg.get("role") or "")
        if role not in ("user", "system", "developer", "tool"):
            continue
        txt = _text_of(msg.get("content"))
        for m in _URL_RE.findall(txt):
            urls.add(_normalize_url(m))
    return urls


def _is_allowed_url(url: str, allowed_urls: set[str]) -> bool:
    norm = _normalize_url(url)
    if norm in allowed_urls:
        return True
    for host in _SAFE_EXAMPLE_HOSTS:
        if f"://{host}" in norm or f".{host}" in norm:
            return True
    return False


def audit_fabricated_citations(report_text: str, allowed_urls: set[str]) -> tuple[str, list[str]]:
    """Deterministic anti-hallucination gate: strip external URLs not grounded in conversation context.

    Returns (cleaned_report, removed_urls).
    """
    if not report_text:
        return report_text, []
    removed: list[str] = []

    def _replace_md(match: re.Match[str]) -> str:
        label, url = match.group(1), match.group(2)
        if _is_allowed_url(url, allowed_urls):
            return match.group(0)
        removed.append(url)
        return label

    cleaned = _MD_LINK_RE.sub(_replace_md, report_text)

    def _replace_bare(match: re.Match[str]) -> str:
        url = match.group(0)
        if _is_allowed_url(url, allowed_urls):
            return url
        removed.append(url)
        return "[source link omitted: verify externally]"

    cleaned = _URL_RE.sub(_replace_bare, cleaned)
    return cleaned, removed


async def build_research_blueprint(
    proxy: Any,
    prompt: str,
    on_progress,
    *,
    cprof: dict[str, Any],
    agg_usage: dict[str, int],
) -> str:
    """Phase 1: Fast orthogonal research decomposition (sub-questions, criteria, pitfalls)."""
    n_subq = 5 if cprof.get("level") in ("deep", "ultra") else 3
    await on_progress(
        f"[ApexSwarm · Deep Research · Phase 1] Decomposing into {n_subq} orthogonal research axes...\n"
    )
    use_fast = bool(getattr(proxy, "is_hybrid", False))
    try:
        out = await proxy._backend_chat(
            {
                "model": proxy.backend_model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "You are a principal research strategist. Decompose the user's research request into a "
                            "compact, high-signal research plan. Return ONLY a JSON object with keys: "
                            "\"sub_questions\" (list of "
                            f"{n_subq} crisp orthogonal sub-questions), "
                            "\"evaluation_criteria\" (list of 3-5 objective criteria), "
                            "\"pitfalls_and_biases\" (list of 2-4 common misconceptions, edge cases, or "
                            "time-sensitive facts requiring caution)."
                        ),
                    },
                    {"role": "user", "content": prompt[:12000]},
                ],
                "max_tokens": 1024,
                "temperature": 0.2,
                "reasoning_effort": "none" if use_fast else "low",
            },
            use_fast=use_fast,
        )
    except Exception:
        return ""

    _add_swarm_usage(agg_usage, out.get("usage") or {})
    raw = (((out.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
    meta = extract_json_object(raw)
    if not isinstance(meta, dict):
        return raw[:2400]

    parts: list[str] = []
    sub_qs = meta.get("sub_questions")
    if isinstance(sub_qs, list) and sub_qs:
        parts.append("Sub-questions to cover:\n" + "\n".join(f"- {str(q).strip()}" for q in sub_qs[:6] if str(q).strip()))
    criteria = meta.get("evaluation_criteria")
    if isinstance(criteria, list) and criteria:
        parts.append("Evaluation criteria:\n" + "\n".join(f"- {str(c).strip()}" for c in criteria[:6] if str(c).strip()))
    pitfalls = meta.get("pitfalls_and_biases")
    if isinstance(pitfalls, list) and pitfalls:
        parts.append("Pitfalls, biases & verification caveats:\n" + "\n".join(f"- {str(p).strip()}" for p in pitfalls[:5] if str(p).strip()))
    return "\n\n".join(parts)[:3000]


async def run_research_pipeline(
    proxy: Any,
    body: dict[str, Any],
    messages: list[dict[str, Any]],
    prompt: str,
    contract: str,
    cprof: dict[str, Any],
    on_progress,
) -> tuple[dict[str, Any], str, dict[str, int]]:
    """Tier 2 Deep Research pipeline for non-tool requests (Zero-Copy KV parallel analysis + editorial synthesis)."""
    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    level = str(cprof.get("level") or "balanced")
    is_eco = bool(cprof.get("eco"))
    k_lanes = 2 if is_eco else (4 if level in ("deep", "ultra") else 3)
    lane_max_tok = min(max(int(body.get("max_tokens") or 0), int(cprof.get("general_fast_max_tok") or 8192)), 16384)
    synth_max_tok = max(int(body.get("max_tokens") or 0), int(cprof.get("max_tok_exec") or 16384))
    allowed_urls = extract_context_urls(messages)

    # Phase 1: Orthogonal research decomposition
    blueprint = await build_research_blueprint(proxy, prompt, on_progress, cprof=cprof, agg_usage=agg_usage)

    # Phase 2: Parallel Multi-Angle Analysis over Zero-Copy shared KV prefix
    is_quant = _looks_quantitative_reasoning(prompt)
    await on_progress(
        f"[ApexSwarm · Deep Research · Phase 2 · {level}] Running {k_lanes} orthogonal research lanes"
        + (" + Python quantitative verifier...\n" if is_quant else "...\n")
    )

    shared_bp_block = f"\n\n[Research Plan]\n{blueprint}" if blueprint else ""
    grounding_note = (
        "\n\n[Grounding rule: Cite only sources explicitly present in the conversation context. "
        "Do NOT invent URLs, DOIs, or fake citations; explicitly mark time-sensitive claims or uncertainties.]"
    )

    def _make_research_msgs(axis: str) -> list[dict[str, Any]]:
        sub_msgs = list(messages)
        if sub_msgs and sub_msgs[-1].get("role") == "user":
            last = dict(sub_msgs[-1])
            # Put shared blueprint + grounding rule FIRST so all lanes share an identical KV prefix!
            last_txt = (
                _text_of(last.get("content"))
                + shared_bp_block
                + grounding_note
                + f"\n\n[Assigned research axis: {axis}]"
            )
            last["content"] = _replace_text_preserving_images(last.get("content"), last_txt)
            sub_msgs[-1] = last
        return sub_msgs

    lane_efforts = ("medium", "medium", "high", "medium") if level in ("deep", "ultra") else ("medium", "medium", "low")
    lane_temps = (0.3, 0.45, 0.35, 0.5)

    async def _run_research_lane(idx: int) -> dict[str, Any]:
        return await proxy._backend_chat(
            {
                "model": proxy.backend_model,
                "messages": _make_research_msgs(RESEARCH_ANGLES[idx % len(RESEARCH_ANGLES)]),
                "max_tokens": lane_max_tok,
                "temperature": lane_temps[idx % len(lane_temps)],
                "reasoning_effort": lane_efforts[idx % len(lane_efforts)],
            }
        )

    py_task = (
        asyncio.create_task(proxy._run_python_verifier_lanes(prompt, on_progress, agg_usage, n_lanes=1, max_turns=2))
        if is_quant and hasattr(proxy, "_run_python_verifier_lanes")
        else None
    )

    raw_outs = await asyncio.gather(*(_run_research_lane(i) for i in range(k_lanes)), return_exceptions=True)

    analyses: list[tuple[str, str]] = []
    recover_jobs = []
    for idx, res in enumerate(raw_outs):
        if not isinstance(res, dict):
            continue
        _add_swarm_usage(agg_usage, res.get("usage") or {})
        ch0 = (res.get("choices") or [{}])[0]
        txt = ((ch0.get("message") or {}).get("content") or "").strip()
        fin = str(ch0.get("finish_reason") or "stop")
        if txt:
            analyses.append((RESEARCH_ANGLES[idx % len(RESEARCH_ANGLES)].split(":", 1)[0], txt))
        else:
            r_txt = _extract_reasoning_text(ch0)
            if r_txt and hasattr(proxy, "_recover_truncated_scratchpad"):
                recover_jobs.append(
                    (RESEARCH_ANGLES[idx % len(RESEARCH_ANGLES)].split(":", 1)[0], proxy._recover_truncated_scratchpad(prompt, r_txt, agg_usage))
                )

    if recover_jobs:
        rec_texts = await asyncio.gather(*(job for _, job in recover_jobs), return_exceptions=True)
        for (lbl, _), rtxt in zip(recover_jobs, rec_texts):
            if isinstance(rtxt, str) and rtxt.strip():
                analyses.append((lbl, rtxt.strip()))

    py_evidence: list[tuple[str, str]] = []
    if py_task is not None:
        try:
            py_evidence, _repl_ans = await asyncio.wait_for(py_task, timeout=60.0)
        except Exception:
            if not py_task.done():
                py_task.cancel()
                await asyncio.gather(py_task, return_exceptions=True)
            py_evidence = []

    if not analyses and not py_evidence:
        return {"role": "assistant", "content": ""}, "stop", agg_usage

    # Phase 3: Editorial Research Synthesis (never minimal effort!)
    await on_progress(
        f"[ApexSwarm · Deep Research · Phase 3] Synthesizing structured report from {len(analyses)} research axes...\n"
    )
    py_block = ""
    if py_evidence:
        py_block = "\n\n" + "\n\n".join(
            f"--- Verified Python Quantitative Check #{i + 1} ---\n```python\n{code}\n```\nExact stdout:\n{out_s}"
            for i, (code, out_s) in enumerate(py_evidence)
        )

    synth_system = (
        "You are a senior research editor synthesizing an authoritative, deeply reasoned research report "
        "from multiple orthogonal analytical tracks.\n"
        "Requirements:\n"
        "1. Structure clearly: Executive Summary, Detailed Findings by axis, Structured Comparison/Table when "
        "comparing multiple options, Limitations / Contradictions / Verification Caveats, and Actionable Conclusions.\n"
        "2. Preserve nuance: do not erase counter-evidence, edge cases, or disagreements between tracks — explain them.\n"
        "3. Strict anti-hallucination grounding: cite ONLY sources/URLs explicitly present in the user prompt or "
        "conversation context. NEVER fabricate URLs, DOIs, paper titles, or unverified exact dates/numbers. "
        "When relying on parametric knowledge without external sources, state clearly which fast-changing facts "
        "should be verified against primary sources.\n"
        "4. Match the user's requested language and format strictly."
    )
    if contract and contract.strip() and contract.strip() != "Provide a thorough, verified, exact engineering answer.":
        synth_system += f"\nAdditional system contract:\n{contract.strip()[:1200]}"
    if re.search(r"\b(?:html|p[aá]gina|webpage|web\s*page|informe\s+html|reporte\s+html|dashboard|presentaci[oó]n)\b", prompt, re.I):
        try:
            from inkling_lab import design_craft  # noqa: PLC0415
            craft_guide = design_craft.build_web_craft_guidance(prompt, domain="interactive_app")
            if craft_guide:
                synth_system += f"\n\n{craft_guide}"
        except Exception:
            pass

    synth_user = (
        f"Original research request:\n{prompt[:18000]}\n\n"
        + (f"Research plan:\n{blueprint}\n\n" if blueprint else "")
        + "\n\n".join(f"--- {lbl} ---\n{txt[:20000]}" for lbl, txt in analyses)
        + py_block
    )

    synth_effort = "high" if level in ("deep", "ultra") else "medium"
    synth_out = await proxy._backend_chat(
        {
            "model": proxy.backend_model,
            "messages": [
                {"role": "system", "content": synth_system},
                {"role": "user", "content": synth_user},
            ],
            "max_tokens": synth_max_tok,
            "temperature": 0.25,
            "reasoning_effort": synth_effort,
            "thinking_token_budget": min(int(cprof.get("synth_thinking_budget") or 2048), synth_max_tok // 3),
        }
    )
    _add_swarm_usage(agg_usage, synth_out.get("usage") or {})
    s_ch0 = (synth_out.get("choices") or [{}])[0]
    finish = str(s_ch0.get("finish_reason") or "stop")
    final_txt = ((s_ch0.get("message") or {}).get("content") or "").strip()
    if not final_txt:
        s_reason = _extract_reasoning_text(s_ch0)
        if s_reason and hasattr(proxy, "_recover_truncated_scratchpad"):
            final_txt = await proxy._recover_truncated_scratchpad(prompt, s_reason, agg_usage)
    if not final_txt and analyses:
        final_txt = analyses[0][1]

    # Phase 4: Deterministic anti-hallucination URL/citation gate
    final_txt, removed_urls = audit_fabricated_citations(final_txt, allowed_urls)
    if removed_urls:
        await on_progress(
            f"[ApexSwarm · Deep Research · Citation Gate] Stripped {len(removed_urls)} ungrounded URL(s) not present in context.\n"
        )

    return {"role": "assistant", "content": final_txt}, finish, agg_usage
