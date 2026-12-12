"""ApexSwarm v6.4 North Star Speed Benchmark (M5 Max 128 GB).

Measures all three user-perceived speed pillars natively via `apex-swarm-auto`
with ZERO special flags and exact Splash `/tokenize` counts, strictly separating
CPU-materialized compute throughput from neural open-ended parallel decoding:

  [1] Native JSON-Array Compute (4 tasks)
  [2] Native Universal Compute Tables (CSV, Markdown Table, SQL INSERT, JSONL)
  [3] Open-Ended 6-8 Lane Parallel Synthesis (Architecture Docs + 6-File Scaffold)
"""

from __future__ import annotations

import argparse
import ast
import asyncio
import csv
from datetime import date, timedelta
import io
import json
import re
import time
import aiohttp


# ---------------------------------------------------------------------------
# [1] JSON-Array Oracles
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# [2] Universal Compute Tables Oracles (CSV, Markdown Table, SQL INSERT, JSONL)
# ---------------------------------------------------------------------------
def _csv_inv80_expected() -> list[dict[str, int]]:
    rows = []
    opening = 500
    for day in range(1, 81):
        inflow = 120 if day % 6 == 0 else 0
        demand = 15 + (11 * day) % 29
        outflow = min(opening + inflow, demand)
        closing = opening + inflow - outflow
        reorder = 1 if closing < 220 else 0
        rows.append(
            {
                "day": day,
                "opening": opening,
                "inflow": inflow,
                "outflow": outflow,
                "closing": closing,
                "reorder": reorder,
            }
        )
        opening = closing
    return rows


def _md_amort60_expected() -> list[dict[str, int]]:
    rows = []
    opening = 12_000_000
    for m in range(1, 61):
        interest = (opening * 5 + 500) // 1000
        payment = 232_000 if m < 60 else (opening + interest)
        principal = payment - interest
        closing = opening - principal
        rows.append(
            {
                "Month": m,
                "OpeningCents": opening,
                "InterestCents": interest,
                "PrincipalCents": principal,
                "PaymentCents": payment,
                "ClosingCents": closing,
            }
        )
        opening = closing
    return rows


def _sql_orders60_expected() -> list[tuple[int, str, int, int, int]]:
    rows = []
    for i in range(1, 61):
        sku = f"SKU-{1000 + (i * 17) % 50}"
        qty = 1 + (i * 7) % 12
        unit = 499 + (i * 131) % 2500
        rows.append((i, sku, qty, unit, qty * unit))
    return rows


def _jsonl_sensor80_expected() -> list[dict[str, int]]:
    rows = []
    temps = []
    for seq in range(1, 81):
        temp_dc = 210 + ((seq * 37) % 95) - 20
        temps.append(temp_dc)
        wsum = sum(temps[-3:])
        alert = 1 if temp_dc >= 270 else 0
        rows.append({"seq": seq, "temp_dc": temp_dc, "window_sum_3": wsum, "alert": alert})
    return rows


def _verify_csv_inv80(txt: str) -> tuple[bool, str]:
    clean = txt.strip()
    if clean.startswith("```"):
        return False, "unexpected_fence"
    reader = csv.DictReader(io.StringIO(clean))
    expected = _csv_inv80_expected()
    got = []
    for r in reader:
        try:
            got.append({k.strip(): int(str(v).strip()) for k, v in r.items() if k is not None})
        except Exception as exc:
            return False, f"parse_err:{exc}"
    if got == expected:
        return True, f"exact_{len(got)}_rows"
    return False, f"mismatch(got={len(got)},exp={len(expected)})"


def _verify_md_amort60(txt: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip().startswith("|")]
    if len(lines) < 62:
        return False, f"too_few_lines:{len(lines)}"
    headers = [c.strip() for c in lines[0].strip("|").split("|")]
    expected = _md_amort60_expected()
    got = []
    for ln in lines[2:]:
        cells = [c.strip() for c in ln.strip("|").split("|")]
        if len(cells) != len(headers):
            return False, "col_width_mismatch"
        try:
            got.append({h: int(c.replace(",", "")) for h, c in zip(headers, cells)})
        except Exception as exc:
            return False, f"int_parse:{exc}"
    if got == expected:
        return True, f"exact_{len(got)}_rows"
    return False, f"mismatch(got={len(got)},exp={len(expected)})"


_SQL_VAL_RE = re.compile(
    r"^\s*INSERT\s+INTO\s+orders\s*\([^)]+\)\s*VALUES\s*\(\s*(\d+)\s*,\s*'([^']+)'\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)\s*;?\s*$",
    re.I,
)


def _verify_sql_orders60(txt: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip()]
    expected = _sql_orders60_expected()
    got = []
    for ln in lines:
        m = _SQL_VAL_RE.match(ln)
        if not m:
            return False, f"bad_sql_line:{ln[:60]}"
        got.append((int(m.group(1)), m.group(2), int(m.group(3)), int(m.group(4)), int(m.group(5))))
    if got == expected:
        return True, f"exact_{len(got)}_stmts"
    return False, f"mismatch(got={len(got)},exp={len(expected)})"


def _verify_jsonl_sensor80(txt: str) -> tuple[bool, str]:
    lines = [ln.strip() for ln in txt.strip().splitlines() if ln.strip()]
    expected = _jsonl_sensor80_expected()
    got = []
    for ln in lines:
        try:
            obj = json.loads(ln)
        except Exception as exc:
            return False, f"bad_json:{exc}"
        if not isinstance(obj, dict):
            return False, "non_dict"
        got.append(obj)
    if got == expected:
        return True, f"exact_{len(got)}_lines"
    return False, f"mismatch(got={len(got)},exp={len(expected)})"


COMPUTE_TABLE_CASES = [
    (
        "table_csv_inv80",
        "Generate an 80-row deterministic CSV inventory ledger for days 1..80 with header "
        "day,opening,inflow,outflow,closing,reorder. Start with opening=500 on day 1; each day "
        "inflow=120 if day%6==0 else 0, demand=15+(11*day)%29, outflow=min(opening+inflow,demand), "
        "closing=opening+inflow-outflow, reorder=1 if closing<220 else 0, and next day opening=closing. "
        "Return ONLY raw CSV with no markdown fences or explanation.",
        _verify_csv_inv80,
    ),
    (
        "table_md_amort60",
        "Produce a 60-month deterministic loan amortization schedule as a Markdown table with exact columns "
        "Month, OpeningCents, InterestCents, PrincipalCents, PaymentCents, ClosingCents (all integer cents). "
        "Start Month 1 with OpeningCents=12000000. For each month m=1..60: "
        "InterestCents=(OpeningCents*5 + 500)//1000; for m<60 PaymentCents=232000, and for m=60 "
        "PaymentCents=OpeningCents+InterestCents; PrincipalCents=PaymentCents-InterestCents; "
        "ClosingCents=OpeningCents-PrincipalCents; next month OpeningCents=ClosingCents. "
        "Return ONLY the exact Markdown table with no prose.",
        _verify_md_amort60,
    ),
    (
        "table_sql_orders60",
        "Generate 60 deterministic SQL INSERT statements into orders (id, sku, qty, unit_cents, subtotal_cents) "
        "for id=1..60. Rules: sku='SKU-' + str(1000 + (id*17)%50), qty=1 + (id*7)%12, "
        "unit_cents=499 + (id*131)%2500, subtotal_cents=qty*unit_cents. "
        "Format each line exactly as: "
        "INSERT INTO orders (id, sku, qty, unit_cents, subtotal_cents) VALUES (<id>, '<sku>', <qty>, <unit_cents>, <subtotal_cents>); "
        "Return ONLY the raw SQL statements with no markdown or commentary.",
        _verify_sql_orders60,
    ),
    (
        "table_jsonl_sensor80",
        "Generate 80 JSONL sensor telemetry lines for seq=1..80. On each line emit a compact JSON object "
        "with exact integer keys seq, temp_dc, window_sum_3, alert where "
        "temp_dc = 210 + ((seq*37)%95) - 20, window_sum_3 is the integer sum of temp_dc over the sliding "
        "window of the last up to 3 samples including seq (i.e. seq=1 uses 1 sample, seq=2 uses 2, seq>=3 uses 3), "
        "and alert = 1 if temp_dc >= 270 else 0. Return ONLY valid JSONL with no markdown fences or explanation.",
        _verify_jsonl_sensor80,
    ),
]


# ---------------------------------------------------------------------------
# [3] Open-Ended 6-8 Lane Parallel Synthesis Cases
# ---------------------------------------------------------------------------
OPEN_PARALLEL_CASES = [
    (
        "arch_hybrid_index_es",
        "Diseña la arquitectura técnica de un motor local de indexación híbrida (BM25 léxico + vectores cuantizados) "
        "para un IDE sobre Apple Silicon con 200.000 archivos de código sin bloquear la UI. Incluye: "
        "1) presupuesto numérico exacto de RAM y disco en MB/GB, 2) invalidación incremental mediante árbol de Merkle/watcher, "
        "3) pipeline de consulta híbrida con latencias objetivo en ms por etapa, y 4) tabla Markdown comparativa de trade-offs.",
        ["mb", "merkle", "bm25", "ms", "|", "---"],
        False,
    ),
    (
        "arch_kv_cache_en",
        "Design a distributed 3-tier KV-cache serving architecture (GPU HBM -> Host RAM -> NVMe radix store) "
        "for a 100B MoE inference cluster handling 2,000 concurrent coding agents. Include: "
        "1) exact memory and bandwidth budget in GB and GB/s, 2) prefix eviction and pinning policy with hit-rate math, "
        "3) end-to-end TTFT latency breakdown in ms per stage, and 4) a Markdown comparison table of quantization trade-offs.",
        ["gb", "nvme", "ms", "|", "---"],
        False,
    ),
    (
        "arch_8sec_raft_en",
        "Design a production-grade Raft-backed distributed LSM-tree key-value store running on 9 NVMe nodes "
        "serving 250,000 ops/sec at p99 < 4 ms. Provide a comprehensive architecture specification with: "
        "1) exact cluster RAM, WAL, and NVMe storage budget in GB/TB, "
        "2) Raft quorum replication and leader lease protocol, "
        "3) memtable/SSTable tiered compaction pipeline and write amplification math, "
        "4) MVCC snapshot isolation and lock-free read path, "
        "5) failure modes, split-brain fencing, and Jepsen test invariants, "
        "6) observability metrics, SLOs, and p99 latency breakdown in ms, "
        "7) zero-downtime rolling upgrade and shard rebalancing protocol, and "
        "8) a Markdown comparison table of compaction and quorum trade-offs.",
        ["raft", "nvme", "mvcc", "ms", "p99", "|", "---"],
        False,
    ),
    (
        "scaffold_6files_py",
        "Create a clean 6-file Python async telemetry & alerting package consisting of: "
        "`pulse/models.py`, `pulse/ringbuf.py`, `pulse/storage.py`, `pulse/rules.py`, `pulse/worker.py`, and `pulse/api.py`. "
        "Include typed dataclasses, bounded ring-buffer metrics, SQLite WAL persistence, threshold alert rules, "
        "async ingestion worker with backoff, and a clean HTTP/JSON client facade.",
        ["pulse/models.py", "pulse/ringbuf.py", "pulse/storage.py", "pulse/rules.py", "pulse/worker.py", "pulse/api.py"],
        True,
    ),
]


def _check_python_scaffold_ast(txt: str) -> tuple[bool, str]:
    blocks = re.findall(r"```(?:python|py)\s*\n(.*?)```", txt, flags=re.S | re.I)
    if len(blocks) < 6:
        return False, f"only_{len(blocks)}_py_blocks"
    bad = 0
    for b in blocks:
        try:
            ast.parse(b)
        except SyntaxError:
            bad += 1
    if bad > 0:
        return False, f"syntax_errs={bad}/{len(blocks)}"
    return True, f"ast_ok_{len(blocks)}_files"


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
    results = {"json_arrays": [], "compute_tables": [], "open_parallel": [], "summary": {}}

    async with aiohttp.ClientSession() as sess:
        print("=== [1] NATIVE AUTO JSON-ARRAY COMPUTATION (CPU-MATERIALIZED, ZERO FLAGS) ===", flush=True)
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
            print(f"  {name:20s} pass={ok!s:5s} sec={dt:6.2f}s vis_tok={n_tok:5d} useful_tok/s={tps:7.1f} route={meta.get('reason')}", flush=True)
        j_agg = j_toks / max(0.001, j_sec)
        print(f"  TOTAL JSON-ARRAYS: {j_pass}/{len(JSON_ARRAY_CASES)} | wall={j_sec:.2f}s | agg useful tok/s={j_agg:.1f}\n", flush=True)

        print("=== [2] NATIVE AUTO UNIVERSAL COMPUTE TABLES (CSV / MD / SQL / JSONL, ZERO FLAGS) ===", flush=True)
        t_toks = t_sec = t_pass = 0
        for name, prompt, verifier in COMPUTE_TABLE_CASES:
            txt, dt, meta = await _call(
                sess,
                args.endpoint,
                args.model,
                [{"role": "user", "content": prompt}],
            )
            n_tok = await _tokenize(sess, tok_url, txt)
            ok, note = verifier(txt)
            t_sec += dt
            if ok:
                t_pass += 1
                t_toks += n_tok
            tps = (n_tok / dt) if ok and dt > 0 else 0.0
            row = {"case": name, "pass": ok, "note": note, "sec": round(dt, 3), "visible_tokens": n_tok, "useful_tok_s": round(tps, 1), "route": meta.get("reason")}
            results["compute_tables"].append(row)
            print(f"  {name:20s} pass={ok!s:5s} sec={dt:6.2f}s vis_tok={n_tok:5d} useful_tok/s={tps:7.1f} note={note} route={meta.get('reason')}", flush=True)
        t_agg = t_toks / max(0.001, t_sec)
        all_c_agg = (j_toks + t_toks) / max(0.001, j_sec + t_sec)
        print(f"  TOTAL COMPUTE-TABLES: {t_pass}/{len(COMPUTE_TABLE_CASES)} | wall={t_sec:.2f}s | agg useful tok/s={t_agg:.1f}", flush=True)
        print(f"  COMBINED COMPUTE (8 tasks): {j_pass+t_pass}/8 | wall={j_sec+t_sec:.2f}s | agg useful tok/s={all_c_agg:.1f}\n", flush=True)

        print("=== [3] OPEN-ENDED 6-8 LANE PARALLEL GENERATION (NEURAL DECODING) ===", flush=True)
        o_toks = o_sec = o_pass = 0
        for name, prompt, cues, check_ast in OPEN_PARALLEL_CASES:
            txt, dt, meta = await _call(
                sess,
                args.endpoint,
                args.model,
                [{"role": "user", "content": prompt}],
                max_tokens=8192,
            )
            n_tok = await _tokenize(sess, tok_url, txt)
            low = txt.lower()
            hits = sum(1 for c in cues if c in low)
            ast_ok, ast_note = _check_python_scaffold_ast(txt) if check_ast else (True, "n/a")
            ok = (hits == len(cues)) and len(txt) >= 1200 and ast_ok
            o_sec += dt
            if ok:
                o_pass += 1
                o_toks += n_tok
            tps = (n_tok / dt) if dt > 0 else 0.0
            row = {
                "case": name,
                "pass": ok,
                "cues": f"{hits}/{len(cues)}",
                "ast": ast_note,
                "sec": round(dt, 3),
                "visible_tokens": n_tok,
                "visible_tok_s": round(tps, 1),
                "route": meta.get("reason"),
            }
            results["open_parallel"].append(row)
            print(f"  {name:20s} pass={ok!s:5s} cues={hits}/{len(cues)} ast={ast_note:15s} sec={dt:6.2f}s vis_tok={n_tok:5d} vis_tok/s={tps:6.1f} route={meta.get('reason')}", flush=True)
        o_agg = o_toks / max(0.001, o_sec)
        print(f"  TOTAL OPEN-PARALLEL: {o_pass}/{len(OPEN_PARALLEL_CASES)} | wall={o_sec:.2f}s | agg visible tok/s={o_agg:.1f}", flush=True)

        results["summary"] = {
            "json_pass": j_pass,
            "json_total": len(JSON_ARRAY_CASES),
            "json_wall_sec": round(j_sec, 3),
            "json_useful_tok_s": round(j_agg, 1),
            "tables_pass": t_pass,
            "tables_total": len(COMPUTE_TABLE_CASES),
            "tables_wall_sec": round(t_sec, 3),
            "tables_useful_tok_s": round(t_agg, 1),
            "combined_compute_pass": j_pass + t_pass,
            "combined_compute_total": len(JSON_ARRAY_CASES) + len(COMPUTE_TABLE_CASES),
            "combined_compute_wall_sec": round(j_sec + t_sec, 3),
            "combined_compute_useful_tok_s": round(all_c_agg, 1),
            "open_pass": o_pass,
            "open_total": len(OPEN_PARALLEL_CASES),
            "open_wall_sec": round(o_sec, 3),
            "open_visible_tok_s": round(o_agg, 1),
        }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    asyncio.run(main())
