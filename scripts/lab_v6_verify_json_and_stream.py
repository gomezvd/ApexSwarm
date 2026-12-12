"""Verify Lab v6.0 native Auto JSON-array computation AND open-ended parallel writer throughput."""

from __future__ import annotations

import argparse
import asyncio
from datetime import date, timedelta
import json
import re
import time
import aiohttp


def _calendar_expected():
    return [
        {"fecha": d.isoformat(), "semana": d.isocalendar().week, "dia": d.isoweekday()}
        for i in range(273)
        if (d := date(2027, 1, 1) + timedelta(days=i)).weekday() < 5
    ]


def _inventory_expected():
    rows, stock = [], 240
    for d in range(1, 211):
        arrival = 53 if d % 5 == 0 else 0
        stock += arrival
        shipped = min(stock, 6 + (7 * d) % 11)
        stock -= shipped
        rows.append({"day": d, "received": arrival, "shipped": shipped, "remaining": stock})
    return rows


def _invoices_expected():
    return [
        {"id": i, "net": n, "tax": (7 * n + 50) // 100, "gross": n + (7 * n + 50) // 100}
        for i in range(1, 181)
        for n in [250 + (137 * i) % 3100]
    ]


def _queue_expected():
    result, waiting = [], 0
    for i in range(1, 181):
        arrivals = (13 * i) % 17
        available = waiting + arrivals
        waiting = max(0, available - (9 if i % 8 else 2))
        result.append({"minuto": i, "entradas": arrivals, "atendidos": available - waiting, "pendientes": waiting})
    return result


JSON_ARRAY_CASES = [
    (
        "calendar",
        "Genera el calendario de trabajo de enero a septiembre de 2027, ambos incluidos. "
        "Solo lunes a viernes, sin excluir festivos. Devuelve un array JSON ordenado por fecha "
        'con objetos {"fecha":"YYYY-MM-DD","semana":número de semana ISO,"dia":día ISO 1 a 5}.',
        _calendar_expected(),
    ),
    (
        "inventory",
        "Start with 240 items. For days d=1..210 receive 53 units on multiples of 5 only, then "
        "ship min(stock, 6+(d*7 mod 11)). No backorders. Return a JSON array in day order, "
        "each object with exactly day, received, shipped, remaining (all integers).",
        _inventory_expected(),
    ),
    (
        "invoices",
        "Produce a JSON array of 180 invoices in id order from 1 through 180. For invoice i "
        "net cents = 250 + (i*137 mod 3100). Tax is 7 percent of net, rounded to the nearest "
        "cent with ties rounded UP. Give integer fields id, net, tax, gross (net plus tax).",
        _invoices_expected(),
    ),
    (
        "queue",
        "Cola inicialmente vacía. En los minutos t=1..180, primero entran (13*t mod 17) personas "
        "y después se atiende a 9 como máximo, salvo cada múltiplo de 8, en que se atiende a 2 "
        "como máximo. Devuelve un array JSON cronológico con campos enteros minuto, entradas, "
        "atendidos, pendientes (al terminar el minuto).",
        _queue_expected(),
    ),
]

OPEN_PARALLEL_CASES = [
    (
        "arch_hybrid_index_es",
        "Diseña la arquitectura técnica de un motor local de indexación híbrida (BM25 léxico + vectores cuantizados) "
        "para un IDE sobre Apple Silicon con 200.000 archivos de código sin bloquear la UI. Incluye: "
        "1) presupuesto numérico exacto de RAM y disco en MB/GB, 2) invalidación incremental mediante árbol de Merkle/watcher, "
        "3) pipeline de consulta híbrida con latencias objetivo en ms por etapa, y 4) tabla Markdown comparativa de trade-offs.",
        ["mb", "merkle", "bm25", "ms", "|"],
    ),
    (
        "arch_kv_cache_en",
        "Design a distributed 3-tier KV-cache serving architecture (GPU HBM -> Host RAM -> NVMe radix store) "
        "for a 100B MoE inference cluster handling 2,000 concurrent coding agents. Include: "
        "1) exact memory and bandwidth budget in GB and GB/s, 2) prefix eviction and pinning policy with hit-rate math, "
        "3) end-to-end TTFT latency breakdown in ms per stage, and 4) a Markdown comparison table of quantization trade-offs.",
        ["gb", "nvme", "ms", "|", "---"],
    ),
    (
        "scaffold_4files_py",
        "Create a clean 4-file Python async job queue package consisting of: "
        "`queue_core/models.py`, `queue_core/storage.py`, `queue_core/worker.py`, and `queue_core/api.py`. "
        "Include typed dataclasses, SQLite-backed persistence with atomic leases, retry backoff, and an async HTTP client facade.",
        ["queue_core/models.py", "queue_core/storage.py", "queue_core/worker.py", "queue_core/api.py"],
    ),
]


async def _tokenize(sess: aiohttp.ClientSession, tok_url: str, text: str) -> int:
    if not text:
        return 0
    try:
        async with sess.post(tok_url, json={"content": text}, timeout=aiohttp.ClientTimeout(total=10)) as r:
            if r.status == 200:
                data = await r.json()
                toks = data.get("tokens")
                if isinstance(toks, list):
                    return len(toks)
    except Exception:
        pass
    return max(1, len(text) // 4)


async def _call(sess: aiohttp.ClientSession, endpoint: str, model: str, messages: list[dict], max_tokens: int = 8192):
    t0 = time.perf_counter()
    async with sess.post(
        f"{endpoint}/chat/completions",
        json={"model": model, "messages": messages, "max_tokens": max_tokens, "temperature": 0.0, "stream": False},
        timeout=aiohttp.ClientTimeout(total=240),
    ) as r:
        r.raise_for_status()
        data = await r.json()
    dt = time.perf_counter() - t0
    ch = (data.get("choices") or [{}])[0]
    txt = ((ch.get("message") or {}).get("content") or "").strip()
    meta = data.get("x_apex") or {}
    return txt, dt, meta


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--endpoint", default="http://127.0.0.1:18949/v1")
    ap.add_argument("--tokenizer-backend", default="http://127.0.0.1:18970")
    ap.add_argument("--model", default="apex-swarm-auto")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    tok_url = f"{args.tokenizer_backend}/tokenize"
    results = {"json_arrays": [], "open_parallel": []}

    async with aiohttp.ClientSession() as sess:
        print("=== [1] NATIVE AUTO JSON-ARRAY COMPUTATION (ZERO SPECIAL FLAGS) ===", flush=True)
        j_toks = j_sec = j_pass = 0
        for name, prompt, expected in JSON_ARRAY_CASES:
            txt, dt, meta = await _call(
                sess,
                args.endpoint,
                args.model,
                [
                    {"role": "system", "content": "Answer with compact JSON only. No markdown or omissions."},
                    {"role": "user", "content": prompt},
                ],
            )
            n_tok = await _tokenize(sess, tok_url, txt)
            try:
                parsed = json.loads(txt)
                ok = json.dumps(parsed, sort_keys=True) == json.dumps(expected, sort_keys=True)
            except Exception:
                ok = False
            j_sec += dt
            if ok:
                j_pass += 1
                j_toks += n_tok
            tps = (n_tok / dt) if ok and dt > 0 else 0.0
            row = {"case": name, "pass": ok, "sec": round(dt, 3), "visible_tokens": n_tok, "useful_tok_s": round(tps, 1), "route": meta.get("reason")}
            results["json_arrays"].append(row)
            print(f"  {name:14s} pass={ok!s:5s} sec={dt:6.2f}s vis_tok={n_tok:5d} useful_tok/s={tps:7.1f} route={meta.get('reason')}", flush=True)
        print(f"  TOTAL JSON-ARRAYS: {j_pass}/{len(JSON_ARRAY_CASES)} | wall={j_sec:.2f}s | aggregate useful tok/s={j_toks/max(0.001, j_sec):.1f}\n", flush=True)

        print("=== [2] OPEN-ENDED PARALLEL GENERATION (ARCHITECTURE & MULTI-FILE SCAFFOLD) ===", flush=True)
        o_toks = o_sec = o_pass = 0
        for name, prompt, cues in OPEN_PARALLEL_CASES:
            txt, dt, meta = await _call(
                sess,
                args.endpoint,
                args.model,
                [{"role": "user", "content": prompt}],
                max_tokens=6144,
            )
            n_tok = await _tokenize(sess, tok_url, txt)
            low = txt.lower()
            hits = sum(1 for c in cues if c in low)
            ok = (hits == len(cues)) and len(txt) >= 1200
            o_sec += dt
            if ok:
                o_pass += 1
                o_toks += n_tok
            tps = (n_tok / dt) if dt > 0 else 0.0
            row = {"case": name, "pass": ok, "cues": f"{hits}/{len(cues)}", "sec": round(dt, 3), "visible_tokens": n_tok, "visible_tok_s": round(tps, 1), "route": meta.get("reason")}
            results["open_parallel"].append(row)
            print(f"  {name:22s} pass={ok!s:5s} cues={hits}/{len(cues)} sec={dt:6.2f}s vis_tok={n_tok:5d} visible_tok/s={tps:6.1f} route={meta.get('reason')}", flush=True)
        print(f"  TOTAL OPEN-PARALLEL: {o_pass}/{len(OPEN_PARALLEL_CASES)} | wall={o_sec:.2f}s | aggregate visible tok/s={o_toks/max(0.001, o_sec):.1f}", flush=True)

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
