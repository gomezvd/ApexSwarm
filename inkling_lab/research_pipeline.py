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
from datetime import datetime, timezone
import html
import json
import os
from pathlib import Path
import re
import sys
from typing import Any
import urllib.parse
import xml.etree.ElementTree as ET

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
                            "time-sensitive facts requiring caution), "
                            "\"search_queries\" (list of 2-3 short, focused English web search queries of 3-7 words "
                            "for live news and technical fact-checking)."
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
    s_qs = meta.get("search_queries")
    if isinstance(s_qs, list) and s_qs:
        parts.append("Search queries:\n" + "\n".join(f"- {str(sq).strip()}" for sq in s_qs[:3] if str(sq).strip()))
    return "\n\n".join(parts)[:3200]


def _extract_search_queries(prompt: str, blueprint: str) -> list[str]:
    """Extract 1-3 crisp web search queries from Phase 1 blueprint or fallback to prompt keywords."""
    queries: list[str] = []
    m = re.search(r"Search queries:\s*\n((?:\s*-\s*.+\n?)+)", blueprint or "", re.I)
    if m:
        for line in m.group(1).splitlines():
            q = re.sub(r"^\s*-\s*", "", line).strip().strip("\"'")
            if q and len(q) >= 4:
                queries.append(q[:120])
    if not queries:
        cleaned = re.sub(r"https?://\S+", " ", prompt or "")
        cleaned = re.sub(r"[^\w\s-]", " ", cleaned)
        words = [w for w in cleaned.split() if len(w) > 2]
        if words:
            queries.append(" ".join(words[:10]))
    return queries[:3]


def _clean_xml_text(raw: str) -> str:
    txt = html.unescape(raw or "")
    txt = re.sub(r"<[^>]+>", " ", txt)
    return re.sub(r"\s+", " ", txt).strip()


def _unwrap_redirect_url(url: str) -> str:
    u = (url or "").strip()
    if "bing.com/news/apiclick.aspx" in u:
        parsed = urllib.parse.urlparse(u)
        qs = urllib.parse.parse_qs(parsed.query)
        target = (qs.get("url") or [""])[0]
        if target.startswith(("http://", "https://")):
            return target
    return u


async def _live_web_search_grounding(
    queries: list[str],
    on_progress,
) -> tuple[str, set[str]]:
    """Zero-key live web grounding (Bing News RSS + Google News RSS + arXiv Atom) for direct Deep Research."""
    if os.environ.get("APEX_RESEARCH_WEB_SEARCH", "1").strip().lower() in ("0", "false", "no", "off"):
        return "", set()
    if os.environ.get("PYTEST_CURRENT_TEST"):
        return "", set()
    if not queries:
        return "", set()

    try:
        import aiohttp  # noqa: PLC0415
    except Exception:
        return "", set()

    await on_progress(
        f"[ApexSwarm · Deep Research · Live Web] Searching live news & papers ({len(queries)} queries)...\n"
    )
    headers = {"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36"}
    timeout = aiohttp.ClientTimeout(total=8.0)
    results: list[dict[str, str]] = []

    async def _fetch_rss(sess: Any, url: str, source_tag: str, max_items: int = 5) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        try:
            async with sess.get(url) as resp:
                if resp.status != 200:
                    return out
                text = await resp.text(errors="ignore")
            root = ET.fromstring(text)
            for item in root.findall(".//item")[:max_items]:
                title = _clean_xml_text(item.findtext("title") or "")
                link = _unwrap_redirect_url(item.findtext("link") or "")
                pub = _clean_xml_text(item.findtext("pubDate") or "")
                desc = _clean_xml_text(item.findtext("description") or "")[:280]
                if title and link.startswith(("http://", "https://")):
                    out.append({"title": title, "url": link, "date": pub, "snippet": desc, "source": source_tag})
        except Exception:
            pass
        return out

    async def _fetch_arxiv(sess: Any, query: str, max_items: int = 3) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        enc = urllib.parse.quote_plus(query)
        url = f"https://export.arxiv.org/api/query?search_query=all:{enc}&sortBy=submittedDate&sortOrder=descending&max_results={max_items}"
        try:
            async with sess.get(url) as resp:
                if resp.status != 200:
                    return out
                text = await resp.text(errors="ignore")
            root = ET.fromstring(text)
            ns = {"a": "http://www.w3.org/2005/Atom"}
            for entry in root.findall("a:entry", ns)[:max_items]:
                title = _clean_xml_text(entry.findtext("a:title", "", ns) or "")
                link = (entry.findtext("a:id", "", ns) or "").strip()
                pub = _clean_xml_text(entry.findtext("a:published", "", ns) or "")
                desc = _clean_xml_text(entry.findtext("a:summary", "", ns) or "")[:280]
                if title and link.startswith(("http://", "https://")):
                    out.append({"title": title, "url": link, "date": pub, "snippet": desc, "source": "arXiv"})
        except Exception:
            pass
        return out

    try:
        async with aiohttp.ClientSession(headers=headers, timeout=timeout) as sess:
            tasks = []
            for idx, q in enumerate(queries[:3]):
                enc = urllib.parse.quote_plus(q)
                tasks.append(_fetch_rss(sess, f"https://www.bing.com/news/search?q={enc}&format=rss", "Bing News", 5))
                tasks.append(_fetch_rss(sess, f"https://news.google.com/rss/search?q={enc}", "Google News", 4))
                if idx == 0:
                    tasks.append(_fetch_arxiv(sess, q, 3))
            batches = await asyncio.gather(*tasks, return_exceptions=True)
            for b in batches:
                if isinstance(b, list):
                    results.extend(b)
    except Exception:
        return "", set()

    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    deduped: list[dict[str, str]] = []
    for item in results:
        u = item["url"]
        t_key = re.sub(r"\W+", "", item["title"].lower())[:60]
        if u in seen_urls or (t_key and t_key in seen_titles):
            continue
        seen_urls.add(u)
        if t_key:
            seen_titles.add(t_key)
        deduped.append(item)
        if len(deduped) >= 14:
            break

    if not deduped:
        return "", set()

    # Fetch real article body excerpts from the top 4 retrieved sources in parallel (5s timeout)
    async def _fetch_excerpt(sess: Any, item: dict[str, str]) -> str:
        u = item["url"]
        if "news.google.com/rss/articles/" in u or "arxiv.org/abs/" in u:
            return ""
        try:
            async with sess.get(u, timeout=aiohttp.ClientTimeout(total=5.0), allow_redirects=True) as resp:
                if resp.status != 200:
                    return ""
                ctype = (resp.headers.get("Content-Type") or "").lower()
                if "html" not in ctype and "text" not in ctype:
                    return ""
                raw_html = await resp.text(errors="ignore")
            raw_html = re.sub(r"<(script|style|noscript|nav|header|footer|aside)[^>]*>.*?</\1>", " ", raw_html, flags=re.S | re.I)
            paras = [_clean_xml_text(p) for p in re.findall(r"<p[^>]*>(.*?)</p>", raw_html, flags=re.S | re.I)]
            good = [p for p in paras if len(p) >= 60 and not re.search(r"cookie|subscribe|sign in|javascript", p, re.I)]
            return " ".join(good)[:2000]
        except Exception:
            return ""

    try:
        async with aiohttp.ClientSession(headers=headers, timeout=aiohttp.ClientTimeout(total=6.0)) as sess:
            excerpts = await asyncio.gather(*(_fetch_excerpt(sess, it) for it in deduped[:5]), return_exceptions=True)
            for it, ex in zip(deduped[:5], excerpts):
                if isinstance(ex, str) and len(ex) >= 120:
                    it["excerpt"] = ex
    except Exception:
        pass

    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [f"[Live Web Search Results — Retrieved {now_utc}]"]
    for i, it in enumerate(deduped, 1):
        date_part = f" ({it['date']})" if it["date"] else ""
        snip_part = f"\n   Snippet: {it['snippet']}" if it["snippet"] else ""
        ex_part = f"\n   Article Excerpt: {it['excerpt']}" if it.get("excerpt") else ""
        lines.append(f"{i}. [{it['source']}] {it['title']}{date_part}\n   URL: {it['url']}{snip_part}{ex_part}")
    n_ex = sum(1 for it in deduped if it.get("excerpt"))
    await on_progress(
        f"[ApexSwarm · Deep Research · Live Web] Retrieved {len(deduped)} live web sources ({n_ex} full articles read).\n"
    )
    chat_lines = [f"### 🔎 Fuentes encontradas en vivo ({len(deduped)} resultados · {n_ex} artículos leídos)\n"]
    for i, it in enumerate(deduped[:8], 1):
        d_str = f" · *{it['date']}*" if it["date"] else ""
        chat_lines.append(f"{i}. **[{it['title']}]({it['url']})** (*{it['source']}*{d_str})")
    chat_lines.append("\n*Analizando las fuentes en profundidad en 3 ejes paralelos...*\n\n---\n\n")
    await on_progress("@@CHAT@@" + "\n".join(chat_lines))
    return "\n".join(lines)[:16000], seen_urls


async def run_research_pipeline(
    proxy: Any,
    body: dict[str, Any],
    messages: list[dict[str, Any]],
    prompt: str,
    contract: str,
    cprof: dict[str, Any],
    on_progress,
) -> tuple[dict[str, Any], str, dict[str, int]]:
    """Tier 2 Deep Research pipeline for non-tool requests (Live Web Grounding + Zero-Copy KV parallel analysis + editorial synthesis)."""
    agg_usage: dict[str, int] = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
    level = str(cprof.get("level") or "balanced")
    is_eco = bool(cprof.get("eco"))
    wants_html = bool(
        re.search(r"\b(?:html|p[aá]gina|webpage|web\s*page|informe\s+html|reporte\s+html|dashboard|presentaci[oó]n)\b", prompt, re.I)
    )
    k_lanes = 2 if is_eco else (4 if level in ("deep", "ultra") else 3)
    lane_max_tok = 3072 if (is_eco or level == "balanced") else 4096
    synth_max_tok = min(max(int(body.get("max_tokens") or 0), int(cprof.get("max_tok_exec") or 10240)), 12288)
    allowed_urls = extract_context_urls(messages)

    # Phase 1: Orthogonal research decomposition (+ parallel Art Director when HTML is requested -> 0s overhead!)
    art_dir_task = None
    if wants_html:
        try:
            from inkling_lab import design_craft as _dc  # noqa: PLC0415
            art_dir_task = asyncio.create_task(_dc.choose_art_direction(prompt, proxy, domain="editorial_report"))
        except Exception:
            art_dir_task = None
    blueprint = await build_research_blueprint(proxy, prompt, on_progress, cprof=cprof, agg_usage=agg_usage)

    # Phase 1.5: Live Web Search Grounding (Bing News + Google News + arXiv + full article excerpts)
    search_queries = _extract_search_queries(prompt, blueprint)
    web_block, web_urls = await _live_web_search_grounding(search_queries, on_progress)
    allowed_urls |= web_urls

    # Phase 2: Parallel Multi-Angle Analysis over Zero-Copy shared KV prefix
    is_quant = _looks_quantitative_reasoning(prompt) and not wants_html
    await on_progress(
        f"[ApexSwarm · Deep Research · Phase 2 · {level}] Running {k_lanes} orthogonal deep research lanes"
        + (" + Python quantitative verifier...\n" if is_quant else "...\n")
    )

    shared_bp_block = (
        (f"\n\n[Research Plan]\n{blueprint}" if blueprint else "")
        + (f"\n\n{web_block}" if web_block else "")
    )
    grounding_note = (
        "\n\n[Grounding & Depth rule: Cite ONLY sources/URLs explicitly present in [Live Web Search Results] or conversation context. "
        "Do NOT invent URLs, DOIs, or fake citations; anchor all dates strictly to [Live Web Search Results] and explicitly distinguish "
        "verified live reports from uncorroborated rumors. Deliver deep, rigorous, concrete analytical notes in plain Markdown "
        "(specific technical mechanisms, figures, dates, counter-arguments, and strategic implications). "
        "IMPORTANT: Do NOT output HTML, CSS, or JS code in this research phase — produce pure analytical Markdown notes only.]"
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

    use_fast_balanced = bool(getattr(proxy, "is_hybrid", False)) and level == "balanced"
    lane_efforts = ("medium", "medium", "high", "medium") if level in ("deep", "ultra") else ("none" if use_fast_balanced else "low", "none" if use_fast_balanced else "low", "none" if use_fast_balanced else "low")
    lane_temps = (0.3, 0.45, 0.35, 0.4)

    async def _run_research_lane(idx: int) -> dict[str, Any]:
        return await proxy._backend_chat(
            {
                "model": proxy.backend_model,
                "messages": _make_research_msgs(RESEARCH_ANGLES[idx % len(RESEARCH_ANGLES)]),
                "max_tokens": lane_max_tok,
                "temperature": lane_temps[idx % len(lane_temps)],
                "reasoning_effort": lane_efforts[idx % len(lane_efforts)],
                "thinking_token_budget": 0 if level == "balanced" else 1024,
            },
            use_fast=use_fast_balanced,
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

    # Stream a clean, structured executive intermediate summary to the chat before Phase 3 builds the HTML deliverable
    if analyses and wants_html and not os.environ.get("PYTEST_CURRENT_TEST"):
        inter_text = ""
        try:
            inter_out = await proxy._backend_chat(
                {
                    "model": proxy.backend_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "You are a senior intelligence analyst writing a crisp, deeply informative intermediate "
                                "executive briefing in the SAME language as the user's request, grounded strictly in "
                                "[Live Web Search Results] and the 3 analytical tracks below.\n"
                                "Structure in clean Markdown with 4 substantive sections:\n"
                                "1. **Hechos verificados** (exact dates, actors, and figures strictly from [Live Web Search Results])\n"
                                "2. **Análisis técnico** (mechanisms, real feasibility, and state of the art)\n"
                                "3. **Impacto tecnológico y económico** (concrete sectors, risks, and opportunities)\n"
                                "4. **Qué sigue sin verificar y caveats**\n"
                                "Be dense, concrete, and insightful (400-600 words). Never invent dates. "
                                "CRITICAL: Output ONLY plain Markdown text with headings and bullet points — NEVER output HTML, CSS, <!DOCTYPE, or code fences."
                            ),
                        },
                        {
                            "role": "user",
                            "content": (
                                f"Research topic (summarize in plain Markdown only): {re.sub(r'(?i)(?:y\\s+que\\s+me\\s+)?gener[ae]\\w*\\s+un\\s+html[^.,;\\n]*', '', prompt[:1200]).strip()}\n\n"
                                + (f"{web_block[:6000]}\n\n" if web_block else "")
                                + "\n\n".join(f"--- {lbl} ---\n{txt[:3500]}" for lbl, txt in analyses)
                            ),
                        },
                    ],
                    "max_tokens": 1400,
                    "temperature": 0.2,
                    "reasoning_effort": "none",
                },
                use_fast=bool(getattr(proxy, "is_hybrid", False)),
            )
            _add_swarm_usage(agg_usage, inter_out.get("usage") or {})
            inter_text = (((inter_out.get("choices") or [{}])[0].get("message") or {}).get("content") or "").strip()
            if inter_text.lower().startswith(("```html", "<!doctype", "<html")):
                inter_text = ""
        except Exception:
            inter_text = ""
        if inter_text:
            await on_progress(
                f"@@CHAT@@### 🧠 Resumen ejecutivo y análisis intermedio\n\n{inter_text}\n\n"
                "*Maquetando ahora el informe editorial HTML5 completo...*\n\n---\n\n"
            )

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
    if wants_html:
        synth_system += (
            "\n\n[HTML EDITORIAL REPORT CONTRACT]\n"
            "The user explicitly requested an HTML research report. Deliver a SINGLE self-contained, "
            "publication-grade HTML5 editorial report (`<!DOCTYPE html>...`) inside a ```html fenced block.\n"
            "- Prioritize deep, substantive, well-structured analytical writing: Executive Summary, "
            "Live Evidence & Source Timeline (with clickable `<a href=\"...\" target=\"_blank\">` links ONLY to "
            "real URLs from [Live Web Search Results]), Technical Deep-Dive, Technological & Economic Impact "
            "Comparison Tables, Verification Caveats / What Remains Unverified, and Actionable Recommendations.\n"
            "- NEVER turn a research report into a game, arcade toy, or shallow visual gimmick.\n"
            "- Follow [DESIGN & VISUAL CRAFT] below as default (4-layer CSS-var palette, editorial typography, "
            "`tabular-nums`, opaque sticky header with `z-index >= 20`, zero AI-slop gradients or emoji icons), "
            "EXCEPT when the user specifies explicit design, style, layout, or color choices — user constraints ALWAYS take precedence."
        )
        try:
            from inkling_lab import design_craft  # noqa: PLC0415
            art_dir = None
            if art_dir_task is not None:
                try:
                    art_dir = await asyncio.wait_for(art_dir_task, timeout=3.0)
                except Exception:
                    art_dir = None
            if isinstance(art_dir, dict):
                pal_p = art_dir.get("palette") or {}
                pal_preview = " / ".join(str(pal_p.get(k, "")) for k in ("bg", "ink", "accent") if pal_p.get(k))
                await on_progress(
                    f"[ApexSwarm · Art Director] Direction: {art_dir.get('direction_key')} "
                    f"({art_dir.get('polarity', 'light')}) · Font: {art_dir.get('font_pairing')} · {pal_preview}\n"
                )
            craft_guide = design_craft.build_web_craft_guidance(
                prompt,
                domain="interactive_app",
                art_direction=art_dir,
            )
            if craft_guide:
                synth_system += f"\n\n{craft_guide}"
        except Exception:
            pass

    synth_user = (
        f"Original research request:\n{prompt[:12000]}\n\n"
        + (f"Research plan:\n{blueprint}\n\n" if blueprint else "")
        + (f"{web_block}\n\n" if web_block else "")
        + "\n\n".join(f"--- {lbl} ---\n{txt[:10000]}" for lbl, txt in analyses)
        + py_block
    )

    use_fast_phase3 = use_fast_balanced and wants_html
    synth_effort = "high" if level in ("deep", "ultra") else ("none" if use_fast_phase3 else "medium")
    synth_think_cap = 0 if use_fast_phase3 else (2048 if level in ("deep", "ultra") else 1024)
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
            "thinking_token_budget": synth_think_cap if synth_think_cap == 0 else min(int(cprof.get("synth_thinking_budget") or synth_think_cap), synth_think_cap),
        },
        use_fast=use_fast_phase3,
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
