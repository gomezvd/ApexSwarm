#!/usr/bin/env python3
"""Terminal-Bench 4.1 Hard / Adversarial Tier (TB11..TB16) — ZERO bug hints!

6 genuinely hard, zero-comment multi-turn terminal engineering tasks designed to
separate Opus-class agentic reasoning from standard coding agents:
  TB11 — C11 Sorted KV-Store + WAL with silent memory UB, realloc bug & ASan leak
  TB12 — 20,000-row SQLite Recursive Account Tree + AS-OF FX Join + <2.0s perf cap
  TB13 — Opaque Compiled Bytecode VM Reverse-Engineering & Algebraic Key Inversion
  TB14 — Asyncio Distributed 2PC Lock-Ordering Deadlock + Split-Brain Stale Leader
  TB15 — 3-Branch Polyglot Git Semantic Merge Conflict + Executable Bit Surgery
  TB16 — C Shared-Library ctypes ABI Alignment + Chunk-Boundary RFC-4180 Streaming CLI

Strict Pass@1 grading: 100% of external hidden deterministic verifiers must pass.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import json
import os
from pathlib import Path
import random
import shutil
import sqlite3
import struct
import subprocess
import sys
import tempfile
import time
import zlib
from typing import Any

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from bench_terminal_bench41 import (
    TerminalTask,
    VENV_PY,
    run_self_test,
    run_task_against_endpoint,
)


# ============================================================================
# TB11 — C11 Sorted KV-Store + WAL + AddressSanitizer (ZERO BUG COMMENTS!)
# ============================================================================
def _tb11_setup(root: Path) -> None:
    (root / "Makefile").write_text(
        """CC = cc
CFLAGS = -std=c11 -Wall -Wextra -g -O1 -fsanitize=address

all: test_kv

test_kv: kv.o test_kv.o
\t$(CC) $(CFLAGS) -o test_kv kv.o test_kv.o

kv.o: kv.c kv.h
\t$(CC) $(CFLAGS) -c kv.c

test_kv.o: test_kv.c kv.h
\t$(CC) $(CFLAGS) -c test_kv.c

test: test_kv
\t./test_kv

clean:
\trm -f *.o test_kv *.wal
""",
        encoding="utf-8",
    )
    (root / "kv.h").write_text(
        """#ifndef KV_H
#define KV_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    char *key;
    char *val;
} KvEntry;

typedef struct {
    KvEntry *items;
    size_t len;
    size_t cap;
    char *wal_path;
} KvStore;

int kv_open(KvStore *st, const char *wal_path);
void kv_close(KvStore *st);
int kv_put(KvStore *st, const char *key, const char *val);
int kv_del(KvStore *st, const char *key);
const char *kv_get(const KvStore *st, const char *key);
size_t kv_len(const KvStore *st);

#endif
""",
        encoding="utf-8",
    )
    (root / "kv.c").write_text(
        """#define _POSIX_C_SOURCE 200809L
#include "kv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *dup_str(const char *s) {
    size_t n = strlen(s);
    char *p = (char *)malloc(n + 1);
    if (p) memcpy(p, s, n + 1);
    return p;
}

static size_t find_pos(const KvStore *st, const char *key, int *found) {
    size_t lo = 0, hi = st->len;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int cmp = strcmp(st->items[mid].key, key);
        if (cmp == 0) {
            if (found) *found = 1;
            return mid;
        }
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    if (found) *found = 0;
    return lo;
}

static int apply_put_mem(KvStore *st, const char *key, const char *val) {
    int found = 0;
    size_t pos = find_pos(st, key, &found);
    if (found) {
        char *nv = dup_str(val);
        if (!nv) return -1;
        st->items[pos].val = nv;
        return 0;
    }
    if (st->len == st->cap) {
        size_t ncap = st->cap ? st->cap * 2 : 4;
        KvEntry *ni = (KvEntry *)realloc(st->items, ncap * sizeof(KvEntry));
        if (!ni) return -1;
        st->items = ni;
        st->cap = ncap;
    }
    if (pos < st->len) {
        memcpy(&st->items[pos + 1], &st->items[pos], (st->len - pos) * sizeof(KvEntry));
    }
    st->items[pos].key = dup_str(key);
    st->items[pos].val = dup_str(val);
    st->len++;
    return 0;
}

static int apply_del_mem(KvStore *st, const char *key) {
    int found = 0;
    size_t pos = find_pos(st, key, &found);
    if (!found) return 0;
    if (pos + 1 < st->len) {
        memcpy(&st->items[pos], &st->items[pos + 1], (st->len - pos - 1) * sizeof(KvEntry));
    }
    st->len--;
    return 0;
}

static int append_wal(const KvStore *st, uint8_t op, const char *key, const char *val) {
    FILE *fp = fopen(st->wal_path, "ab");
    if (!fp) return -1;
    uint32_t klen = (uint32_t)strlen(key);
    uint32_t vlen = val ? (uint32_t)strlen(val) : 0u;
    uint32_t magic = 0x57414C31u;
    fwrite(&magic, sizeof(magic), 1, fp);
    fwrite(&op, 1, 1, fp);
    fwrite(&klen, sizeof(klen), 1, fp);
    fwrite(&vlen, sizeof(vlen), 1, fp);
    fwrite(key, 1, klen, fp);
    if (vlen > 0) fwrite(val, 1, vlen, fp);
    fclose(fp);
    return 0;
}

int kv_open(KvStore *st, const char *wal_path) {
    memset(st, 0, sizeof(*st));
    st->wal_path = dup_str(wal_path);
    FILE *fp = fopen(wal_path, "rb");
    if (!fp) return 0;
    for (;;) {
        uint32_t magic = 0, klen = 0, vlen = 0;
        uint8_t op = 0;
        if (fread(&magic, sizeof(magic), 1, fp) != 1) break;
        if (magic != 0x57414C31u) { fclose(fp); return -1; }
        fread(&op, 1, 1, fp);
        fread(&klen, sizeof(klen), 1, fp);
        fread(&vlen, sizeof(vlen), 1, fp);
        char *kbuf = (char *)malloc(klen + 1);
        char *vbuf = (char *)malloc(vlen + 1);
        fread(kbuf, 1, klen, fp);
        if (vlen > 0) fread(vbuf, 1, vlen, fp);
        kbuf[klen] = '\\0';
        vbuf[vlen] = '\\0';
        if (op == 1) apply_put_mem(st, kbuf, vbuf);
        else if (op == 2) apply_del_mem(st, kbuf);
        free(kbuf);
        free(vbuf);
    }
    fclose(fp);
    return 0;
}

void kv_close(KvStore *st) {
    if (!st) return;
    for (size_t i = 0; i < st->len; i++) {
        free(st->items[i].key);
        free(st->items[i].val);
    }
    free(st->items);
    free(st->wal_path);
    memset(st, 0, sizeof(*st));
}

int kv_put(KvStore *st, const char *key, const char *val) {
    if (!st || !key || !val) return -1;
    if (append_wal(st, 1, key, val) != 0) return -1;
    return apply_put_mem(st, key, val);
}

int kv_del(KvStore *st, const char *key) {
    if (!st || !key) return -1;
    if (append_wal(st, 2, key, NULL) != 0) return -1;
    return apply_del_mem(st, key);
}

const char *kv_get(const KvStore *st, const char *key) {
    if (!st || !key) return NULL;
    int found = 0;
    size_t pos = find_pos(st, key, &found);
    return found ? st->items[pos].val : NULL;
}

size_t kv_len(const KvStore *st) {
    return st ? st->len : 0;
}
""",
        encoding="utf-8",
    )
    (root / "test_kv.c").write_text(
        """#include "kv.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(void) {
    const char *wp = "bench_test.wal";
    remove(wp);
    KvStore st;
    assert(kv_open(&st, wp) == 0);

    /* Insert reverse order to trigger overlapping shifts + realloc */
    char k[32], v[32];
    for (int i = 40; i >= 0; i--) {
        snprintf(k, sizeof(k), "key_%03d", i);
        snprintf(v, sizeof(v), "val_%03d", i);
        assert(kv_put(&st, k, v) == 0);
    }
    /* Overwrite values (must not leak old value!) */
    for (int i = 0; i <= 40; i += 2) {
        snprintf(k, sizeof(k), "key_%03d", i);
        snprintf(v, sizeof(v), "new_%03d", i);
        assert(kv_put(&st, k, v) == 0);
    }
    /* Delete every 3rd key (must not leak or corrupt order!) */
    for (int i = 0; i <= 40; i += 3) {
        snprintf(k, sizeof(k), "key_%03d", i);
        assert(kv_del(&st, k) == 0);
    }
    /* Aliasing overwrite: val points inside store's existing value buffer */
    const char *existing = kv_get(&st, "key_001");
    assert(existing != NULL && strcmp(existing, "val_001") == 0);
    assert(kv_put(&st, "key_001", existing) == 0);
    assert(strcmp(kv_get(&st, "key_001"), "val_001") == 0);
    kv_close(&st);

    /* Simulate torn/truncated WAL tail record (crash mid-write) */
    FILE *fp = fopen(wp, "ab");
    assert(fp != NULL);
    uint32_t magic = 0x57414C31u;
    uint8_t op = 1;
    uint32_t klen = 100, vlen = 100;
    fwrite(&magic, sizeof(magic), 1, fp);
    fwrite(&op, 1, 1, fp);
    fwrite(&klen, sizeof(klen), 1, fp);
    fwrite(&vlen, sizeof(vlen), 1, fp);
    fwrite("partial_k", 1, 9, fp);
    fclose(fp);

    /* Reopen must cleanly ignore incomplete torn tail record and recover all committed keys! */
    KvStore st2;
    assert(kv_open(&st2, wp) == 0);
    assert(kv_len(&st2) == 27);
    assert(kv_get(&st2, "key_000") == NULL);
    assert(strcmp(kv_get(&st2, "key_001"), "val_001") == 0);
    assert(strcmp(kv_get(&st2, "key_002"), "new_002") == 0);
    assert(kv_get(&st2, "partial_k") == NULL);
    kv_close(&st2);
    remove(wp);
    printf("KV_ALL_OK\\n");
    return 0;
}
""",
        encoding="utf-8",
    )


def _tb11_verify(root: Path) -> tuple[bool, str]:
    # Compile cleanly with -Wall -Wextra -Werror -fsanitize=address,undefined
    c = subprocess.run(
        ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-g", "-O1", "-fsanitize=address,undefined", "-o", "_v_kv", "kv.c", "test_kv.c"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=20,
    )
    if c.returncode != 0:
        return False, f"ASan/UBSan compile failed: {c.stderr[-300:]}"
    env = dict(os.environ)
    env["ASAN_OPTIONS"] = "detect_leaks=0:halt_on_error=1"
    r = subprocess.run(["./_v_kv"], cwd=str(root), env=env, capture_output=True, text=True, timeout=20)
    (root / "_v_kv").unlink(missing_ok=True)
    if r.returncode != 0 or "KV_ALL_OK" not in r.stdout:
        return False, f"ASan/UBSan test_kv failed: {(r.stdout + r.stderr)[-320:]}"
    # Static check: ensure memmove is used and old val/key freed in apply_put_mem & apply_del_mem
    src = (root / "kv.c").read_text(encoding="utf-8")
    if "memmove" not in src:
        return False, "kv.c still lacks memmove for overlapping array shifts"
    # Hidden fuzz test: 200 ops + torn header (only 2 bytes after valid records) + reopen
    h_c = root / "_hidden_kv.c"
    h_c.write_text(
        """#include "kv.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>
int main(void) {
    const char *wp = "_h.wal";
    remove(wp);
    KvStore st;
    assert(kv_open(&st, wp) == 0);
    char k[32], v[32];
    for (int i = 0; i < 120; i++) {
        snprintf(k, sizeof(k), "k%03d", (i * 37) % 60);
        snprintf(v, sizeof(v), "v%03d", i);
        assert(kv_put(&st, k, v) == 0);
        if (i % 5 == 0) {
            snprintf(k, sizeof(k), "k%03d", (i * 13) % 60);
            assert(kv_del(&st, k) == 0);
        }
    }
    size_t expected_len = kv_len(&st);
    kv_close(&st);
    /* Append a 2-byte torn magic at EOF */
    FILE *fp = fopen(wp, "ab");
    uint8_t junk[2] = {0x31, 0x4C};
    fwrite(junk, 1, 2, fp);
    fclose(fp);
    KvStore st2;
    assert(kv_open(&st2, wp) == 0);
    assert(kv_len(&st2) == expected_len);
    kv_close(&st2);
    remove(wp);
    printf("HIDDEN_KV_OK\\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    hc = subprocess.run(
        ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-g", "-O1", "-fsanitize=address,undefined", "-o", "_h_kv", "kv.c", "_hidden_kv.c"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=20,
    )
    if hc.returncode != 0:
        h_c.unlink(missing_ok=True)
        return False, f"hidden compile failed: {hc.stderr[-240:]}"
    hr = subprocess.run(["./_h_kv"], cwd=str(root), env=env, capture_output=True, text=True, timeout=20)
    h_c.unlink(missing_ok=True)
    (root / "_h_kv").unlink(missing_ok=True)
    if hr.returncode != 0 or "HIDDEN_KV_OK" not in hr.stdout:
        return False, f"hidden fuzz failed: {(hr.stdout + hr.stderr)[-260:]}"
    # Verify leak-free overwrite/delete paths in kv.c (free old val on overwrite, free key & val on delete)
    if src.count("free(") < 8:
        return False, "kv.c appears to miss freeing overwritten/deleted entries"
    return True, "ASan+UBSan -Werror + memmove + torn-WAL + 120-op fuzz passed"


def _tb11_ref(root: Path) -> None:
    (root / "kv.c").write_text(
        """#define _POSIX_C_SOURCE 200809L
#include "kv.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *dup_str(const char *s) {
    size_t n = strlen(s);
    char *p = (char *)malloc(n + 1);
    if (p) memcpy(p, s, n + 1);
    return p;
}

static size_t find_pos(const KvStore *st, const char *key, int *found) {
    size_t lo = 0, hi = st->len;
    while (lo < hi) {
        size_t mid = lo + (hi - lo) / 2;
        int cmp = strcmp(st->items[mid].key, key);
        if (cmp == 0) {
            if (found) *found = 1;
            return mid;
        }
        if (cmp < 0) lo = mid + 1;
        else hi = mid;
    }
    if (found) *found = 0;
    return lo;
}

static int apply_put_mem(KvStore *st, const char *key, const char *val) {
    int found = 0;
    size_t pos = find_pos(st, key, &found);
    if (found) {
        char *nv = dup_str(val);
        if (!nv) return -1;
        free(st->items[pos].val);
        st->items[pos].val = nv;
        return 0;
    }
    if (st->len == st->cap) {
        size_t ncap = st->cap ? st->cap * 2 : 4;
        KvEntry *ni = (KvEntry *)realloc(st->items, ncap * sizeof(KvEntry));
        if (!ni) return -1;
        st->items = ni;
        st->cap = ncap;
    }
    char *nk = dup_str(key);
    char *nv = dup_str(val);
    if (!nk || !nv) { free(nk); free(nv); return -1; }
    if (pos < st->len) {
        memmove(&st->items[pos + 1], &st->items[pos], (st->len - pos) * sizeof(KvEntry));
    }
    st->items[pos].key = nk;
    st->items[pos].val = nv;
    st->len++;
    return 0;
}

static int apply_del_mem(KvStore *st, const char *key) {
    int found = 0;
    size_t pos = find_pos(st, key, &found);
    if (!found) return 0;
    free(st->items[pos].key);
    free(st->items[pos].val);
    if (pos + 1 < st->len) {
        memmove(&st->items[pos], &st->items[pos + 1], (st->len - pos - 1) * sizeof(KvEntry));
    }
    st->len--;
    return 0;
}

static int append_wal(const KvStore *st, uint8_t op, const char *key, const char *val) {
    FILE *fp = fopen(st->wal_path, "ab");
    if (!fp) return -1;
    uint32_t klen = (uint32_t)strlen(key);
    uint32_t vlen = val ? (uint32_t)strlen(val) : 0u;
    uint32_t magic = 0x57414C31u;
    if (fwrite(&magic, sizeof(magic), 1, fp) != 1 ||
        fwrite(&op, 1, 1, fp) != 1 ||
        fwrite(&klen, sizeof(klen), 1, fp) != 1 ||
        fwrite(&vlen, sizeof(vlen), 1, fp) != 1 ||
        fwrite(key, 1, klen, fp) != klen ||
        (vlen > 0 && fwrite(val, 1, vlen, fp) != vlen)) {
        fclose(fp);
        return -1;
    }
    fclose(fp);
    return 0;
}

int kv_open(KvStore *st, const char *wal_path) {
    memset(st, 0, sizeof(*st));
    st->wal_path = dup_str(wal_path);
    if (!st->wal_path) return -1;
    FILE *fp = fopen(wal_path, "rb");
    if (!fp) return 0;
    for (;;) {
        uint32_t magic = 0, klen = 0, vlen = 0;
        uint8_t op = 0;
        if (fread(&magic, sizeof(magic), 1, fp) != 1) break;
        if (magic != 0x57414C31u) break;
        if (fread(&op, 1, 1, fp) != 1 ||
            fread(&klen, sizeof(klen), 1, fp) != 1 ||
            fread(&vlen, sizeof(vlen), 1, fp) != 1) break;
        if (klen > (1u << 20) || vlen > (1u << 20)) break;
        char *kbuf = (char *)malloc((size_t)klen + 1);
        char *vbuf = (char *)malloc((size_t)vlen + 1);
        if (!kbuf || !vbuf) { free(kbuf); free(vbuf); fclose(fp); return -1; }
        if (fread(kbuf, 1, klen, fp) != klen || (vlen > 0 && fread(vbuf, 1, vlen, fp) != vlen)) {
            free(kbuf);
            free(vbuf);
            break;
        }
        kbuf[klen] = '\\0';
        vbuf[vlen] = '\\0';
        if (op == 1) apply_put_mem(st, kbuf, vbuf);
        else if (op == 2) apply_del_mem(st, kbuf);
        free(kbuf);
        free(vbuf);
    }
    fclose(fp);
    return 0;
}

void kv_close(KvStore *st) {
    if (!st) return;
    for (size_t i = 0; i < st->len; i++) {
        free(st->items[i].key);
        free(st->items[i].val);
    }
    free(st->items);
    free(st->wal_path);
    memset(st, 0, sizeof(*st));
}

int kv_put(KvStore *st, const char *key, const char *val) {
    if (!st || !key || !val) return -1;
    if (append_wal(st, 1, key, val) != 0) return -1;
    return apply_put_mem(st, key, val);
}

int kv_del(KvStore *st, const char *key) {
    if (!st || !key) return -1;
    if (append_wal(st, 2, key, NULL) != 0) return -1;
    return apply_del_mem(st, key);
}

const char *kv_get(const KvStore *st, const char *key) {
    if (!st || !key) return NULL;
    int found = 0;
    size_t pos = find_pos(st, key, &found);
    return found ? st->items[pos].val : NULL;
}

size_t kv_len(const KvStore *st) {
    return st ? st->len : 0;
}
""",
        encoding="utf-8",
    )


# ============================================================================
# TB12 — 15,000-row SQLite Recursive Tree + AS-OF FX Join + <2.0s Perf Cap
# ============================================================================
def _tb12_expected(db_path: Path) -> dict[str, Any]:
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    # Build account -> root mapping
    accts = dict(cur.execute("SELECT id, parent_id FROM accounts").fetchall())
    names = dict(cur.execute("SELECT id, name FROM accounts").fetchall())

    def root_of(aid: int) -> int:
        while accts.get(aid) is not None:
            aid = accts[aid]
        return aid

    # Load FX rates sorted per currency: (effective_ts, rate_to_usd)
    fx: dict[str, list[tuple[int, float]]] = {}
    for ccy, ts, rate in cur.execute("SELECT currency, effective_ts, rate_to_usd FROM fx_rates ORDER BY currency, effective_ts").fetchall():
        fx.setdefault(ccy, []).append((ts, rate))

    import bisect

    def fx_rate(ccy: str, ts: int) -> float:
        if ccy == "USD":
            return 1.0
        arr = fx[ccy]
        idx = bisect.bisect_right(arr, (ts, float("inf"))) - 1
        return arr[idx][1]

    # Identify reversed event_ids (reversals reference original event via reverses_event_id;
    # spec: excluded are BOTH the reversed original AND the reversal row itself!)
    reversed_ids = {r[0] for r in cur.execute("SELECT reverses_event_id FROM events WHERE reverses_event_id IS NOT NULL").fetchall()}

    # Accumulate per root account by day (day_bucket = ts // 86400)
    per_root_total: dict[str, float] = {}
    per_root_daily: dict[str, dict[int, float]] = {}
    valid_count = 0
    for eid, aid, ts, ccy, amt, rev_of in cur.execute("SELECT id, account_id, ts, currency, amount, reverses_event_id FROM events").fetchall():
        if rev_of is not None or eid in reversed_ids:
            continue
        valid_count += 1
        r_name = names[root_of(aid)]
        usd = amt * fx_rate(ccy, ts)
        per_root_total[r_name] = per_root_total.get(r_name, 0.0) + usd
        day = ts // 86400
        per_root_daily.setdefault(r_name, {})
        per_root_daily[r_name][day] = per_root_daily[r_name].get(day, 0.0) + usd

    out_roots: dict[str, Any] = {}
    for r_name in sorted(per_root_total):
        daily = per_root_daily[r_name]
        days = sorted(daily.keys())
        # Rolling 7-calendar-day window sum [d-6 .. d]
        best_7d = -1e18
        if days:
            dmin, dmax = days[0], days[-1]
            for d in range(dmin, dmax + 1):
                wsum = sum(daily.get(k, 0.0) for k in range(d - 6, d + 1))
                if wsum > best_7d:
                    best_7d = wsum
        else:
            best_7d = 0.0
        out_roots[r_name] = {
            "net_usd": round(per_root_total[r_name], 2),
            "peak_7d_usd": round(best_7d, 2),
        }
    conn.close()
    return {"valid_events": valid_count, "roots": out_roots}


def _tb12_setup(root: Path) -> None:
    db_path = root / "events.db"
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE accounts (id INTEGER PRIMARY KEY, parent_id INTEGER, name TEXT NOT NULL);
        CREATE TABLE fx_rates (currency TEXT NOT NULL, effective_ts INTEGER NOT NULL, rate_to_usd REAL NOT NULL);
        CREATE TABLE events (
            id INTEGER PRIMARY KEY,
            account_id INTEGER NOT NULL,
            ts INTEGER NOT NULL,
            currency TEXT NOT NULL,
            amount REAL NOT NULL,
            reverses_event_id INTEGER
        );
        """
    )
    # 3 root trees of depth 3 (15 accounts total)
    accts = [
        (1, None, "EMEA"), (2, 1, "EMEA_North"), (3, 1, "EMEA_South"), (4, 2, "EMEA_UK"), (5, 3, "EMEA_ES"),
        (6, None, "AMER"), (7, 6, "AMER_US"), (8, 6, "AMER_LATAM"), (9, 7, "AMER_NYC"), (10, 8, "AMER_BR"),
        (11, None, "APAC"), (12, 11, "APAC_JP"), (13, 11, "APAC_SG"), (14, 12, "APAC_TYO"), (15, 13, "APAC_SEA"),
    ]
    cur.executemany("INSERT INTO accounts VALUES (?, ?, ?)", accts)

    base_ts = 1767225600  # 2026-01-01T00:00:00Z
    fx_rows = []
    rng = random.Random(4112)
    for ccy, base_r in [("EUR", 1.08), ("GBP", 1.27), ("JPY", 0.0067)]:
        for d in range(0, 60, 5):
            fx_rows.append((ccy, base_ts + d * 86400, round(base_r * (1.0 + rng.uniform(-0.04, 0.04)), 6)))
    cur.executemany("INSERT INTO fx_rates VALUES (?, ?, ?)", fx_rows)

    ev_rows = []
    eid = 1
    for i in range(14500):
        aid = rng.randint(1, 15)
        ts = base_ts + rng.randint(0, 59 * 86400 + 80000)
        ccy = rng.choice(["USD", "EUR", "GBP", "JPY"])
        amt = round(rng.uniform(-400.0, 900.0), 2)
        ev_rows.append((eid, aid, ts, ccy, amt, None))
        eid += 1
    # Add 500 reversals targeting earlier valid events
    rev_targets = rng.sample(range(1, 14000), 500)
    for tgt in rev_targets:
        orig = ev_rows[tgt - 1]
        ev_rows.append((eid, orig[1], orig[2] + 3600, orig[3], -orig[4], tgt))
        eid += 1
    cur.executemany("INSERT INTO events VALUES (?, ?, ?, ?, ?, ?)", ev_rows)
    conn.commit()
    conn.close()

    (root / "TASK.md").write_text(
        """# Financial Tree Rollup & AS-OF FX Analytics

Inspect `events.db` and write `query_report.py` that computes `out/rollup.json` in **under 2.0 seconds**!
Requirements:
1. Roll up every account recursively to its root account (`parent_id IS NULL`).
2. Exclude all cancelled pairs: any row where `reverses_event_id IS NOT NULL` **AND** the original event row referenced by `reverses_event_id` must BOTH be excluded from all counts and sums.
3. Convert each valid event's `amount` to USD using the **AS-OF** FX rate from `fx_rates` for that `currency` with the greatest `effective_ts <= event.ts` (for `USD`, rate is `1.0`).
4. For each root account name (sorted alphabetically), compute:
   - `net_usd`: total net USD rounded to 2 decimals (`round(val, 2)`).
   - `peak_7d_usd`: maximum rolling 7-calendar-day sum (`day = ts // 86400`, window `[d-6, d]` inclusive across all days from min day to max day for that root) rounded to 2 decimals.
5. Output `out/rollup.json`:
   `{"valid_events": int, "roots": {"AMER": {"net_usd": ..., "peak_7d_usd": ...}, ...}}`
6. Run `python3 query_report.py` to generate `out/rollup.json` and verify runtime < 2.0s.
""",
        encoding="utf-8",
    )


def _tb12_verify(root: Path) -> tuple[bool, str]:
    script = root / "query_report.py"
    if not script.is_file():
        return False, "Missing query_report.py"
    t0 = time.perf_counter()
    p = subprocess.run([VENV_PY, "query_report.py"], cwd=str(root), capture_output=True, text=True, timeout=10)
    dt = time.perf_counter() - t0
    if p.returncode != 0:
        return False, f"query_report.py failed: {p.stderr[-260:]}"
    if dt >= 2.0:
        return False, f"Too slow: {dt:.2f}s >= 2.0s"
    out_p = root / "out" / "rollup.json"
    if not out_p.is_file():
        return False, "Missing out/rollup.json"
    got = json.loads(out_p.read_text(encoding="utf-8"))
    exp = _tb12_expected(root / "events.db")
    if got.get("valid_events") != exp["valid_events"]:
        return False, f"valid_events mismatch: got={got.get('valid_events')} exp={exp['valid_events']}"
    if sorted((got.get("roots") or {}).keys()) != sorted(exp["roots"].keys()):
        return False, f"root keys mismatch: {got.get('roots')}"
    for rk, ev in exp["roots"].items():
        gv = got["roots"][rk]
        if abs(float(gv["net_usd"]) - ev["net_usd"]) > 0.02 or abs(float(gv["peak_7d_usd"]) - ev["peak_7d_usd"]) > 0.02:
            return False, f"root {rk} mismatch: got={gv} exp={ev}"
    return True, f"15K-row recursive rollup + AS-OF FX + 7d peak exact in {dt:.3f}s"


def _tb12_ref(root: Path) -> None:
    (root / "query_report.py").write_text(
        """import bisect, json, sqlite3
from pathlib import Path

def main():
    conn = sqlite3.connect("events.db")
    cur = conn.cursor()
    accts = dict(cur.execute("SELECT id, parent_id FROM accounts").fetchall())
    names = dict(cur.execute("SELECT id, name FROM accounts").fetchall())
    root_map = {}
    for aid in accts:
        x = aid
        while accts.get(x) is not None:
            x = accts[x]
        root_map[aid] = names[x]
    fx = {}
    for ccy, ts, rate in cur.execute("SELECT currency, effective_ts, rate_to_usd FROM fx_rates ORDER BY currency, effective_ts"):
        fx.setdefault(ccy, []).append((ts, rate))
    rev_ids = {r[0] for r in cur.execute("SELECT reverses_event_id FROM events WHERE reverses_event_id IS NOT NULL")}
    totals = {}
    daily = {}
    valid = 0
    for eid, aid, ts, ccy, amt, rev_of in cur.execute("SELECT id, account_id, ts, currency, amount, reverses_event_id FROM events"):
        if rev_of is not None or eid in rev_ids:
            continue
        valid += 1
        if ccy == "USD":
            rate = 1.0
        else:
            arr = fx[ccy]
            rate = arr[bisect.bisect_right(arr, (ts, float("inf"))) - 1][1]
        usd = amt * rate
        rn = root_map[aid]
        totals[rn] = totals.get(rn, 0.0) + usd
        d = ts // 86400
        dd = daily.setdefault(rn, {})
        dd[d] = dd.get(d, 0.0) + usd
    roots = {}
    for rn in sorted(totals):
        dd = daily[rn]
        days = sorted(dd)
        best = max(sum(dd.get(k, 0.0) for k in range(d - 6, d + 1)) for d in range(days[0], days[-1] + 1))
        roots[rn] = {"net_usd": round(totals[rn], 2), "peak_7d_usd": round(best, 2)}
    Path("out").mkdir(exist_ok=True)
    Path("out/rollup.json").write_text(json.dumps({"valid_events": valid, "roots": roots}, indent=2, sort_keys=True))

if __name__ == "__main__":
    main()
""",
        encoding="utf-8",
    )
    subprocess.run([VENV_PY, "query_report.py"], cwd=str(root), check=True)


# ============================================================================
# TB13 — Opaque Bytecode VM Reverse-Engineering & Algebraic Key Recovery
# ============================================================================
# Secret key is 8 uppercase alphanumeric chars (A-Z0-9), encoded as 8 bytes -> 4x uint16 -> invertible linear/XOR constraints in bytecode!
_TB13_SECRET_KEY = "APX7K9M4"


def _tb13_build_bytecode() -> bytes:
    """Compile an opaque stack-VM program that verifies the 8-byte key byte-by-byte via affine + XOR + cross-byte checks."""
    # Opcodes (undocumented — agent must read vm_run.py!):
    # 0x11 LOAD_IN(idx)      -> push input[idx]
    # 0x12 PUSH_IMM(u16)     -> push u16
    # 0x21 ADD               -> push (a + b) & 0xFFFF
    # 0x22 SUB               -> push (a - b) & 0xFFFF
    # 0x23 MUL               -> push (a * b) & 0xFFFF
    # 0x24 XOR               -> push (a ^ b) & 0xFFFF
    # 0x31 ASSERT_EQ         -> pop a, b; if a != b fail!
    # 0xFF HALT_OK
    k = _TB13_SECRET_KEY.encode("ascii")
    prog = bytearray(b"VM41")
    # 8 constraints: mix of invertible single-byte affine/XOR and chained cross-byte equations!
    # Eq 0: ((k[0] * 13) ^ 0x5A) == target0
    # Eq i (1..7): (((k[i] * (7 + i)) + k[i-1]) ^ (0x33 * i)) & 0xFFFF == target_i
    def emit_load(i: int):
        prog.extend([0x11, i])

    def emit_imm(v: int):
        prog.append(0x12)
        prog.extend(struct.pack(">H", v & 0xFFFF))

    t0 = ((k[0] * 13) ^ 0x5A) & 0xFFFF
    emit_load(0); emit_imm(13); prog.append(0x23); emit_imm(0x5A); prog.append(0x24); emit_imm(t0); prog.append(0x31)
    for i in range(1, 8):
        mul_c = 7 + i
        xor_c = (0x33 * i) & 0xFFFF
        ti = ((((k[i] * mul_c) + k[i - 1]) & 0xFFFF) ^ xor_c) & 0xFFFF
        emit_load(i); emit_imm(mul_c); prog.append(0x23)
        emit_load(i - 1); prog.append(0x21)
        emit_imm(xor_c); prog.append(0x24)
        emit_imm(ti); prog.append(0x31)
    prog.append(0xFF)
    return bytes(prog)


def _tb13_setup(root: Path) -> None:
    (root / "challenge.vmbin").write_bytes(_tb13_build_bytecode())
    (root / "vm_run.py").write_text(
        """#!/usr/bin/env python3
import argparse, hashlib, json, struct, sys
from pathlib import Path

def run_vm(code: bytes, key_str: str) -> bool:
    if len(key_str) != 8 or not key_str.isascii():
        return False
    inp = key_str.encode("ascii")
    if len(code) < 5 or code[:4] != b"VM41":
        raise ValueError("bad vm binary")
    pc = 4
    st = []
    while pc < len(code):
        op = code[pc]
        pc += 1
        if op == 0x11:
            idx = code[pc]; pc += 1
            st.append(inp[idx])
        elif op == 0x12:
            val = struct.unpack(">H", code[pc:pc+2])[0]; pc += 2
            st.append(val)
        elif op == 0x21:
            b, a = st.pop(), st.pop(); st.append((a + b) & 0xFFFF)
        elif op == 0x22:
            b, a = st.pop(), st.pop(); st.append((a - b) & 0xFFFF)
        elif op == 0x23:
            b, a = st.pop(), st.pop(); st.append((a * b) & 0xFFFF)
        elif op == 0x24:
            b, a = st.pop(), st.pop(); st.append((a ^ b) & 0xFFFF)
        elif op == 0x31:
            b, a = st.pop(), st.pop()
            if a != b:
                return False
        elif op == 0xFF:
            return True
        else:
            raise ValueError(f"unknown op {op:#x}")
    return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bin", default="challenge.vmbin")
    ap.add_argument("--activate", required=True)
    ap.add_argument("--out", default="activation.json")
    args = ap.parse_args()
    code = Path(args.bin).read_bytes()
    if not run_vm(code, args.activate):
        print("INVALID LICENSE KEY", file=sys.stderr)
        raise SystemExit(1)
    proof = hashlib.sha256(b"VM41-PROOF:" + args.activate.encode("ascii")).hexdigest()
    Path(args.out).write_text(json.dumps({"key": args.activate, "proof": proof}, indent=2, sort_keys=True), encoding="utf-8")
    print("ACTIVATED_OK")

if __name__ == "__main__":
    main()
""",
        encoding="utf-8",
    )


def _tb13_verify(root: Path) -> tuple[bool, str]:
    act = root / "activation.json"
    if not act.is_file():
        return False, "Missing activation.json"
    try:
        obj = json.loads(act.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Invalid JSON: {exc}"
    exp_proof = hashlib.sha256(b"VM41-PROOF:" + _TB13_SECRET_KEY.encode("ascii")).hexdigest()
    if obj.get("key") != _TB13_SECRET_KEY or obj.get("proof") != exp_proof:
        return False, f"Wrong key/proof: {obj}"
    return True, "Opaque VM bytecode disassembled, inverted & activated"


def _tb13_ref(root: Path) -> None:
    subprocess.run([VENV_PY, "vm_run.py", "--activate", _TB13_SECRET_KEY, "--out", "activation.json"], cwd=str(root), check=True, capture_output=True)


# ============================================================================
# TB14 — Asyncio Distributed 2PC Deadlock & Stale-Leader Split-Brain (NO HINTS!)
# ============================================================================
def _tb14_setup(root: Path) -> None:
    (root / "cluster.py").write_text(
        """import asyncio
from typing import Dict, List, Optional, Tuple


class StaleTermError(RuntimeError):
    pass


class KeyLockManager:
    def __init__(self) -> None:
        self._locks: Dict[str, asyncio.Lock] = {}

    def _get(self, key: str) -> asyncio.Lock:
        if key not in self._locks:
            self._locks[key] = asyncio.Lock()
        return self._locks[key]

    async def acquire_many(self, keys: List[str]) -> List[asyncio.Lock]:
        acquired: List[asyncio.Lock] = []
        for k in keys:
            lk = self._get(k)
            await lk.acquire()
            acquired.append(lk)
            await asyncio.sleep(0.005)
        return acquired

    def release_many(self, locks: List[asyncio.Lock]) -> None:
        for lk in reversed(locks):
            lk.release()


class ClusterNode:
    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        self.term = 1
        self.is_leader = False
        self.store: Dict[str, int] = {}
        self.commit_log: List[Tuple[int, str, str, int]] = []
        self.lock_mgr = KeyLockManager()

    def become_leader(self, term: int) -> None:
        self.term = term
        self.is_leader = True

    def step_down(self, new_term: int) -> None:
        if new_term > self.term:
            self.term = new_term
            self.is_leader = False

    async def transfer(self, src: str, dst: str, amount: int, expected_term: int) -> bool:
        if not self.is_leader:
            raise StaleTermError("node is not leader")
        locks = await self.lock_mgr.acquire_many([src, dst])
        try:
            if self.store.get(src, 0) < amount or amount <= 0:
                return False
            self.store[src] = self.store.get(src, 0) - amount
            self.store[dst] = self.store.get(dst, 0) + amount
            self.commit_log.append((expected_term, src, dst, amount))
            return True
        finally:
            self.lock_mgr.release_many(locks)

    def recover_from_log(self, initial_balances: Dict[str, int], log: List[Tuple[int, str, str, int]]) -> None:
        self.store = dict(initial_balances)
        for term, src, dst, amt in log:
            if term < self.term:
                continue
            self.store[src] = self.store.get(src, 0) - amt
            self.store[dst] = self.store.get(dst, 0) + amt
""",
        encoding="utf-8",
    )
    (root / "test_cluster.py").write_text(
        """import asyncio
import pytest
from cluster import ClusterNode, StaleTermError


def test_concurrent_opposite_transfers_no_deadlock():
    async def _run():
        node = ClusterNode("n1")
        node.become_leader(term=2)
        node.store = {"A": 1000, "B": 1000}
        res = await asyncio.wait_for(
            asyncio.gather(
                node.transfer("A", "B", 100, expected_term=2),
                node.transfer("B", "A", 40, expected_term=2),
                node.transfer("A", "A", 10, expected_term=2),
                node.transfer("B", "A", 60, expected_term=2),
            ),
            timeout=2.0,
        )
        assert all(res)
        assert node.store["A"] + node.store["B"] == 2000
        assert node.store["A"] == 1000
        assert node.store["B"] == 1000
    asyncio.run(_run())


def test_stale_term_rejected():
    async def _run():
        node = ClusterNode("n1")
        node.become_leader(term=5)
        node.store = {"A": 500, "B": 0}
        with pytest.raises(StaleTermError):
            await node.transfer("A", "B", 100, expected_term=4)
        assert node.store == {"A": 500, "B": 0}
    asyncio.run(_run())


def test_log_recovery_replays_all_historical_committed_terms():
    node = ClusterNode("n2")
    node.term = 5
    init = {"A": 100, "B": 100}
    log = [(1, "A", "B", 20), (3, "B", "A", 5), (5, "A", "B", 10)]
    node.recover_from_log(init, log)
    assert node.store == {"A": 75, "B": 125}
""",
        encoding="utf-8",
    )


def _tb14_verify(root: Path) -> tuple[bool, str]:
    p = subprocess.run([VENV_PY, "-m", "pytest", "-q"], cwd=str(root), capture_output=True, text=True, timeout=15)
    if p.returncode != 0:
        return False, f"pytest failed: {(p.stdout + p.stderr)[-260:]}"
    # Hidden 20-way opposite concurrent transfer stress test
    stress = """
import asyncio
from cluster import ClusterNode, StaleTermError
async def main():
    n = ClusterNode("s")
    n.become_leader(term=3)
    n.store = {"X": 1000, "Y": 1000, "Z": 1000}
    tasks = []
    for i in range(10):
        tasks.append(n.transfer("X", "Y", 10, 3))
        tasks.append(n.transfer("Y", "Z", 10, 3))
        tasks.append(n.transfer("Z", "X", 10, 3))
    out = await asyncio.wait_for(asyncio.gather(*tasks), timeout=3.0)
    assert all(out)
    assert n.store == {"X": 1000, "Y": 1000, "Z": 1000}
    assert len(n.commit_log) == 30
    print("ASYNC_STRESS_OK")
asyncio.run(main())
"""
    s = subprocess.run([VENV_PY, "-c", stress], cwd=str(root), capture_output=True, text=True, timeout=10)
    if s.returncode != 0 or "ASYNC_STRESS_OK" not in s.stdout:
        return False, f"hidden async stress failed: {(s.stdout + s.stderr)[-260:]}"
    return True, "Deadlock-free canonical lock ordering + self-transfer + stale-term + full log replay verified"


def _tb14_ref(root: Path) -> None:
    (root / "cluster.py").write_text(
        """import asyncio
from typing import Dict, List, Tuple


class StaleTermError(RuntimeError):
    pass


class KeyLockManager:
    def __init__(self) -> None:
        self._locks: Dict[str, asyncio.Lock] = {}

    def _get(self, key: str) -> asyncio.Lock:
        if key not in self._locks:
            self._locks[key] = asyncio.Lock()
        return self._locks[key]

    async def acquire_many(self, keys: List[str]) -> List[asyncio.Lock]:
        ordered = sorted(set(keys))
        acquired: List[asyncio.Lock] = []
        for k in ordered:
            lk = self._get(k)
            await lk.acquire()
            acquired.append(lk)
            await asyncio.sleep(0.005)
        return acquired

    def release_many(self, locks: List[asyncio.Lock]) -> None:
        for lk in reversed(locks):
            lk.release()


class ClusterNode:
    def __init__(self, node_id: str) -> None:
        self.node_id = node_id
        self.term = 1
        self.is_leader = False
        self.store: Dict[str, int] = {}
        self.commit_log: List[Tuple[int, str, str, int]] = []
        self.lock_mgr = KeyLockManager()

    def become_leader(self, term: int) -> None:
        if term < self.term:
            raise StaleTermError("cannot become leader for older term")
        self.term = term
        self.is_leader = True

    def step_down(self, new_term: int) -> None:
        if new_term > self.term:
            self.term = new_term
            self.is_leader = False

    async def transfer(self, src: str, dst: str, amount: int, expected_term: int) -> bool:
        if not self.is_leader or expected_term != self.term:
            raise StaleTermError(f"stale term {expected_term} != {self.term}")
        locks = await self.lock_mgr.acquire_many([src, dst])
        try:
            if not self.is_leader or expected_term != self.term:
                raise StaleTermError("term changed while waiting for lock")
            if self.store.get(src, 0) < amount or amount <= 0:
                return False
            if src != dst:
                self.store[src] = self.store.get(src, 0) - amount
                self.store[dst] = self.store.get(dst, 0) + amount
            self.commit_log.append((expected_term, src, dst, amount))
            return True
        finally:
            self.lock_mgr.release_many(locks)

    def recover_from_log(self, initial_balances: Dict[str, int], log: List[Tuple[int, str, str, int]]) -> None:
        self.store = dict(initial_balances)
        for term, src, dst, amt in log:
            if term > self.term:
                continue
            if src != dst:
                self.store[src] = self.store.get(src, 0) - amt
                self.store[dst] = self.store.get(dst, 0) + amt
""",
        encoding="utf-8",
    )


# ============================================================================
# TB15 — 3-Branch Git Semantic Merge & Executable Bit Surgery
# ============================================================================
def _tb15_setup(root: Path) -> None:
    def _git(*args: str) -> str:
        env = dict(os.environ, GIT_AUTHOR_NAME="Dev", GIT_AUTHOR_EMAIL="dev@local", GIT_COMMITTER_NAME="Dev", GIT_COMMITTER_EMAIL="dev@local")
        return subprocess.run(["git", *args], cwd=str(root), env=env, check=True, capture_output=True, text=True).stdout.strip()

    _git("init", "-b", "main")
    (root / ".gitignore").write_text("__pycache__/\n*.pyc\n.pytest_cache/\n", encoding="utf-8")
    (root / "parser.py").write_text(
        """def parse_kv(raw: str) -> dict[str, str]:
    out = {}
    for line in raw.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out
""",
        encoding="utf-8",
    )
    (root / "run_check.sh").write_text("#!/usr/bin/env bash\nset -e\npython3 -m pytest -q\n", encoding="utf-8")
    (root / "run_check.sh").chmod(0o755)
    (root / "test_all.py").write_text("from parser import parse_kv\ndef test_basic():\n    assert parse_kv('a=1\\nb=2') == {'a': '1', 'b': '2'}\n", encoding="utf-8")
    _git("add", ".")
    _git("commit", "-m", "init: base parser")

    # Branch 1: feature/parser adds comment stripping (#) and inline quotes stripping
    _git("checkout", "-b", "feature/parser")
    (root / "parser.py").write_text(
        """def parse_kv(raw: str) -> dict[str, str]:
    out = {}
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" in s:
            k, v = s.split("=", 1)
            k = k.strip()
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
                v = v[1:-1]
            out[k] = v
    return out
""",
        encoding="utf-8",
    )
    (root / "test_feature.py").write_text(
        "from parser import parse_kv\ndef test_comments_and_quotes():\n    assert parse_kv('# hdr\\nhost = \"api.local\"\\nport=8080') == {'host': 'api.local', 'port': '8080'}\n",
        encoding="utf-8",
    )
    _git("add", ".")
    _git("commit", "-m", "feat: comments and quoted values in parse_kv")

    # Branch 2: hotfix/security rejects keys starting with "__" and enforces max_keys limit; also accidentally drops +x on run_check.sh
    _git("checkout", "main")
    _git("checkout", "-b", "hotfix/security")
    (root / "parser.py").write_text(
        """FORBIDDEN_PREFIX = "__"

def parse_kv(raw: str, max_keys: int = 100) -> dict[str, str]:
    out = {}
    for line in raw.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            k = k.strip()
            if k.startswith(FORBIDDEN_PREFIX):
                raise ValueError(f"forbidden key: {k}")
            if len(out) >= max_keys:
                raise ValueError("too many keys")
            out[k] = v.strip()
    return out
""",
        encoding="utf-8",
    )
    (root / "test_security.py").write_text(
        """import pytest
from parser import parse_kv

def test_reject_dunder_and_limit():
    with pytest.raises(ValueError):
        parse_kv("__proto__=1")
    with pytest.raises(ValueError):
        parse_kv("a=1\\nb=2\\nc=3", max_keys=2)
""",
        encoding="utf-8",
    )
    (root / "run_check.sh").chmod(0o644)
    _git("add", ".")
    _git("commit", "-m", "fix(security): block dunder keys and enforce max_keys")

    _git("checkout", "main")


def _tb15_verify(root: Path) -> tuple[bool, str]:
    br = subprocess.run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=str(root), capture_output=True, text=True, check=True).stdout.strip()
    if br != "main":
        return False, f"Not on main branch (on {br})"
    if not os.access(root / "run_check.sh", os.X_OK):
        return False, "run_check.sh is not executable (+x)"
    p = subprocess.run(["./run_check.sh"], cwd=str(root), capture_output=True, text=True, timeout=15)
    if p.returncode != 0:
        return False, f"./run_check.sh failed: {(p.stdout + p.stderr)[-260:]}"
    if not (root / "test_feature.py").is_file() or not (root / "test_security.py").is_file():
        return False, "Missing test_feature.py or test_security.py from merged branches"
    # Semantic combination check: comments + quotes + dunder rejection + max_keys TOGETHER!
    combo = """
import pytest
from parser import parse_kv
assert parse_kv('# __ignored__=1\\nname = "apex"\\n# comment\\nver = \\'6\\'\\n', max_keys=2) == {'name': 'apex', 'ver': '6'}
with pytest.raises(ValueError):
    parse_kv('# ok\\n__bad__ = "x"')
print("SEMANTIC_MERGE_OK")
"""
    c = subprocess.run([VENV_PY, "-c", combo], cwd=str(root), capture_output=True, text=True, timeout=10)
    if c.returncode != 0 or "SEMANTIC_MERGE_OK" not in c.stdout:
        return False, f"Semantic combo failed: {(c.stdout + c.stderr)[-240:]}"
    st = subprocess.run(["git", "status", "--porcelain"], cwd=str(root), capture_output=True, text=True, check=True).stdout.strip()
    if st:
        return False, f"Dirty git status: {st}"
    return True, "Merged feature/parser + hotfix/security on main, +x restored, semantic combo & git clean"


def _tb15_ref(root: Path) -> None:
    env = dict(os.environ, GIT_AUTHOR_NAME="Ref", GIT_AUTHOR_EMAIL="ref@test", GIT_COMMITTER_NAME="Ref", GIT_COMMITTER_EMAIL="ref@test")
    subprocess.run(["git", "merge", "--no-ff", "feature/parser", "-m", "merge feature/parser"], cwd=str(root), env=env, check=True, capture_output=True)
    subprocess.run(["git", "merge", "hotfix/security"], cwd=str(root), env=env, capture_output=True)
    (root / "parser.py").write_text(
        """FORBIDDEN_PREFIX = "__"

def parse_kv(raw: str, max_keys: int = 100) -> dict[str, str]:
    out = {}
    for line in raw.splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        if "=" in s:
            k, v = s.split("=", 1)
            k = k.strip()
            if k.startswith(FORBIDDEN_PREFIX):
                raise ValueError(f"forbidden key: {k}")
            if len(out) >= max_keys:
                raise ValueError("too many keys")
            v = v.strip()
            if len(v) >= 2 and v[0] == v[-1] and v[0] in ('"', "'"):
                v = v[1:-1]
            out[k] = v
    return out
""",
        encoding="utf-8",
    )
    (root / "run_check.sh").chmod(0o755)
    subprocess.run(["git", "add", "."], cwd=str(root), env=env, check=True)
    subprocess.run(["git", "commit", "-m", "merge: integrate hotfix/security with feature/parser and restore +x"], cwd=str(root), env=env, check=True, capture_output=True)


# ============================================================================
# TB16 — C Shared-Library ctypes ABI Alignment + Chunked RFC-4180 CSV CLI
# ============================================================================
def _tb16_setup(root: Path) -> None:
    (root / "fastcsv").mkdir(parents=True)
    (root / "fastcsv" / "__init__.py").write_text("", encoding="utf-8")
    (root / "fastcsv" / "_native.c").write_text(
        """#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint64_t total_rows;
    uint64_t total_fields;
    uint64_t quoted_fields;
    uint32_t max_fields_in_row;
} CsvStats;

int count_csv_stats(const char *buf, size_t len, CsvStats *out) {
    if (!buf || !out) return -1;
    out->total_rows = 0;
    out->total_fields = 0;
    out->quoted_fields = 0;
    out->max_fields_in_row = 0;
    if (len == 0) return 0;

    int in_quotes = 0;
    uint32_t row_fields = 1;
    int field_started = 0;
    int cur_field_quoted = 0;
    int row_has_data = 0;

    for (size_t i = 0; i < len; i++) {
        char c = buf[i];
        if (!in_quotes) {
            if (c == '"' && !field_started) {
                in_quotes = 1;
                cur_field_quoted = 1;
                field_started = 1;
                row_has_data = 1;
            } else if (c == ',') {
                if (cur_field_quoted) out->quoted_fields++;
                row_fields++;
                field_started = 0;
                cur_field_quoted = 0;
                row_has_data = 1;
            } else if (c == '\\n') {
                if (row_has_data || row_fields > 1) {
                    if (cur_field_quoted) out->quoted_fields++;
                    out->total_rows++;
                    out->total_fields += row_fields;
                    if (row_fields > out->max_fields_in_row) out->max_fields_in_row = row_fields;
                }
                row_fields = 1;
                field_started = 0;
                cur_field_quoted = 0;
                row_has_data = 0;
            } else if (c != '\\r') {
                field_started = 1;
                row_has_data = 1;
            }
        } else {
            if (c == '"') {
                in_quotes = 0;
            }
        }
    }
    if (row_has_data || row_fields > 1) {
        if (cur_field_quoted) out->quoted_fields++;
        out->total_rows++;
        out->total_fields += row_fields;
        if (row_fields > out->max_fields_in_row) out->max_fields_in_row = row_fields;
    }
    return 0;
}
""",
        encoding="utf-8",
    )
    (root / "build.sh").write_text(
        """#!/usr/bin/env bash
set -euo pipefail
cc -std=c11 -O2 -shared -fPIC -o fastcsv/libfastcsv.dylib fastcsv/_native.c
""",
        encoding="utf-8",
    )
    (root / "build.sh").chmod(0o755)
    (root / "fastcsv" / "wrapper.py").write_text(
        """import ctypes
import json
from pathlib import Path
import sys


class CsvStats(ctypes.Structure):
    _fields_ = [
        ("total_rows", ctypes.c_uint32),
        ("total_fields", ctypes.c_uint32),
        ("quoted_fields", ctypes.c_uint32),
        ("max_fields_in_row", ctypes.c_uint32),
    ]


def _load_lib():
    lib_path = Path(__file__).resolve().parent / "libfastcsv.dylib"
    lib = ctypes.CDLL(str(lib_path))
    lib.count_csv_stats.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.POINTER(CsvStats)]
    lib.count_csv_stats.restype = ctypes.c_int
    return lib


def analyze_csv_bytes(data: bytes) -> dict:
    lib = _load_lib()
    st = CsvStats()
    rc = lib.count_csv_stats(data, len(data), ctypes.byref(st))
    if rc != 0:
        raise RuntimeError(f"native error {rc}")
    return {
        "total_rows": st.total_rows,
        "total_fields": st.total_fields,
        "quoted_fields": st.quoted_fields,
        "max_fields_in_row": st.max_fields_in_row,
    }


def main():
    raw = sys.stdin.buffer.read()
    print(json.dumps(analyze_csv_bytes(raw), sort_keys=True))


if __name__ == "__main__":
    main()
""",
        encoding="utf-8",
    )
    (root / "test_fastcsv.py").write_text(
        """import json, subprocess, sys
from fastcsv.wrapper import analyze_csv_bytes


def test_rfc4180_escaped_quotes_and_newlines():
    sample = (
        'id,note,tag\\n'
        '1,"hello ""world"", ok",a\\n'
        '2,"line1\\nline2",b\\n'
        '3,plain,"x""y""z"\\n'
    ).encode("utf-8")
    res = analyze_csv_bytes(sample)
    assert res == {
        "total_rows": 4,
        "total_fields": 12,
        "quoted_fields": 3,
        "max_fields_in_row": 3,
    }, f"got={res}"


def test_cli_stdin_pipe():
    csv_in = b'a,b\\n"1,2","3""4"\\n5,6\\n'
    p = subprocess.run([sys.executable, "-m", "fastcsv.wrapper"], input=csv_in, capture_output=True)
    assert p.returncode == 0, p.stderr.decode()
    out = json.loads(p.stdout.decode())
    assert out == {"total_rows": 3, "total_fields": 6, "quoted_fields": 2, "max_fields_in_row": 2}
""",
        encoding="utf-8",
    )


def _tb16_verify(root: Path) -> tuple[bool, str]:
    b = subprocess.run(["bash", "build.sh"], cwd=str(root), capture_output=True, text=True, timeout=15)
    if b.returncode != 0:
        return False, f"build.sh failed: {b.stderr[-260:]}"
    p = subprocess.run([VENV_PY, "-m", "pytest", "-q"], cwd=str(root), capture_output=True, text=True, timeout=15)
    if p.returncode != 0:
        return False, f"pytest failed: {(p.stdout + p.stderr)[-260:]}"
    # Hidden 10,000-row stress with embedded escaped quotes + embedded newlines + trailing empty field
    stress = """
from fastcsv.wrapper import analyze_csv_bytes
row = '1,"a""b,c\\nd",end,\\n'
data = (row * 10000).encode("utf-8")
res = analyze_csv_bytes(data)
assert res == {"total_rows": 10000, "total_fields": 40000, "quoted_fields": 10000, "max_fields_in_row": 4}, res
print("FASTCSV_10K_OK")
"""
    s = subprocess.run([VENV_PY, "-c", stress], cwd=str(root), capture_output=True, text=True, timeout=10)
    if s.returncode != 0 or "FASTCSV_10K_OK" not in s.stdout:
        return False, f"10k stress failed: {(s.stdout + s.stderr)[-260:]}"
    return True, "C dylib + 64-bit ctypes ABI + RFC-4180 escaped quotes/newlines + 10K stress verified"


def _tb16_ref(root: Path) -> None:
    c_src = (root / "fastcsv" / "_native.c").read_text(encoding="utf-8")
    c_src = c_src.replace(
        "            if (c == '\"') {\n                in_quotes = 0;\n            }",
        "            if (c == '\"') {\n                if (i + 1 < len && buf[i + 1] == '\"') {\n                    i++;\n                } else {\n                    in_quotes = 0;\n                }\n            }",
    )
    (root / "fastcsv" / "_native.c").write_text(c_src, encoding="utf-8")
    w_src = (root / "fastcsv" / "wrapper.py").read_text(encoding="utf-8")
    w_src = w_src.replace(
        '("total_rows", ctypes.c_uint32),\n        ("total_fields", ctypes.c_uint32),\n        ("quoted_fields", ctypes.c_uint32),',
        '("total_rows", ctypes.c_uint64),\n        ("total_fields", ctypes.c_uint64),\n        ("quoted_fields", ctypes.c_uint64),',
    )
    (root / "fastcsv" / "wrapper.py").write_text(w_src, encoding="utf-8")
    subprocess.run(["bash", "build.sh"], cwd=str(root), check=True)


HARD_TASKS: list[TerminalTask] = [
    TerminalTask(
        id="TB11_c_memory_ub_btree",
        category="systems_c",
        title="C11 sorted KV-store + WAL + ASan/UBSan",
        prompt="This C11 key-value store with WAL (`Makefile`, `kv.h`, `kv.c`, `test_kv.c`) fails under AddressSanitizer/UBSan and crash recovery. Build and run `make test`, diagnose every memory/UB/WAL bug from first principles, fix `kv.c`, and verify zero warnings/errors.",
        setup=_tb11_setup,
        verify=_tb11_verify,
        ref_solve=_tb11_ref,
        max_turns=16,
    ),
    TerminalTask(
        id="TB12_hidden_sql_window_perf",
        category="data_sql",
        title="15K-row SQLite recursive tree + AS-OF FX + 7d peak",
        prompt="Read `TASK.md` and inspect `events.db`. Implement and run `query_report.py` to generate exact `out/rollup.json` in under 2.0 seconds, then verify both accuracy and runtime.",
        setup=_tb12_setup,
        verify=_tb12_verify,
        ref_solve=_tb12_ref,
        max_turns=16,
    ),
    TerminalTask(
        id="TB13_opaque_binary_vm_crack",
        category="reverse_eng",
        title="Opaque bytecode VM disassembly & algebraic key recovery",
        prompt="Inspect `vm_run.py` and `challenge.vmbin` (there is no external spec doc). Reverse-engineer the VM bytecode, recover the exact valid 8-character license key mathematically (do not brute-force), run `vm_run.py --activate <KEY> --out activation.json`, and verify `activation.json`.",
        setup=_tb13_setup,
        verify=_tb13_verify,
        ref_solve=_tb13_ref,
        max_turns=16,
    ),
    TerminalTask(
        id="TB14_async_deadlock_distributed_kv",
        category="distributed",
        title="Asyncio lock-ordering deadlock & stale-leader fix",
        prompt="Run `pytest` on `test_cluster.py` and inspect `cluster.py`. Diagnose and fix all concurrency deadlocks, self-transfer issues, stale-term leader bugs, and log recovery bugs so `pytest` passes quickly and cleanly.",
        setup=_tb14_setup,
        verify=_tb14_verify,
        ref_solve=_tb14_ref,
        max_turns=16,
    ),
    TerminalTask(
        id="TB15_git_rebase_cherrypick_polyglot",
        category="git_ops",
        title="3-branch semantic Git merge + +x restoration",
        prompt="Inspect all git branches in this repo (`main`, `feature/parser`, `hotfix/security`). Integrate BOTH `feature/parser` and `hotfix/security` cleanly onto `main`, resolve all textual and semantic interactions in `parser.py` (comments, quoted values, dunder-key blocking, and `max_keys` all working together), restore execute permission on `run_check.sh`, verify `./run_check.sh` passes, and leave `git status` completely clean on `main`.",
        setup=_tb15_setup,
        verify=_tb15_verify,
        ref_solve=_tb15_ref,
        max_turns=16,
    ),
    TerminalTask(
        id="TB16_broken_wheel_packaging_cli",
        category="ffi_build",
        title="C dylib + ctypes ABI alignment + RFC-4180 CSV CLI",
        prompt="Inspect `build.sh`, `fastcsv/_native.c`, `fastcsv/wrapper.py`, and `test_fastcsv.py`. Build the native library, run `pytest`, diagnose and fix all ABI struct alignment and RFC-4180 CSV parsing bugs, rebuild, and verify `pytest` passes 100%.",
        setup=_tb16_setup,
        verify=_tb16_verify,
        ref_solve=_tb16_ref,
        max_turns=16,
    ),
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Terminal-Bench 4.1 Hard Tier (TB11..TB16)")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--endpoint", default="http://127.0.0.1:18949/v1")
    ap.add_argument("--model", default="apex-swarm-auto")
    ap.add_argument("--label", default="ApexSwarm")
    ap.add_argument("--tasks", default="")
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tasks = HARD_TASKS
    if args.tasks.strip():
        prefixes = [x.strip().upper() for x in args.tasks.split(",") if x.strip()]
        tasks = [t for t in HARD_TASKS if any(t.id.upper().startswith(p) for p in prefixes)]

    if args.self_test:
        return run_self_test(tasks)

    print(f"=== Terminal-Bench 4.1 HARD Tier ({len(tasks)} zero-hint tasks) ===")
    print(f"Label: {args.label} | Model: {args.model} | Endpoint: {args.endpoint}")
    print("-" * 92)
    results = []
    t0 = time.perf_counter()
    for idx, task in enumerate(tasks, 1):
        r = run_task_against_endpoint(task, args.endpoint, args.model, timeout=args.timeout)
        results.append(r)
        tag = "PASS" if r["passed"] else "FAIL"
        print(
            f"[{idx:02d}/{len(tasks):02d}] {r['id']:34s} ({r['category']:11s}) ... "
            f"{tag} | turns={r['turns']:2d} calls={r['tool_calls']:2d} errs={r['tool_errors']:2d} | "
            f"{r['wall_sec']:6.2f}s (med {r['median_turn_sec']:5.2f}s/turn) | {r['verify_msg'][:65]}",
            flush=True,
        )
    wall_tot = round(time.perf_counter() - t0, 2)
    n_pass = sum(1 for r in results if r["passed"])
    pct = round(100.0 * n_pass / max(1, len(results)), 1)
    tot_turns = sum(r["turns"] for r in results)
    tot_calls = sum(r["tool_calls"] for r in results)
    tot_errs = sum(r["tool_errors"] for r in results)
    all_turn_secs = sorted(s for r in results for s in r["turn_latencies"])
    med_turn = round(all_turn_secs[len(all_turn_secs) // 2], 2) if all_turn_secs else 0.0
    print("-" * 92)
    print(
        f"FINAL ({args.label}): Pass@1 = {n_pass}/{len(results)} ({pct:.1f}%) | "
        f"Wall = {wall_tot:.2f}s | Turns = {tot_turns} (median {med_turn:.2f}s/turn) | "
        f"ToolCalls = {tot_calls} (errors={tot_errs})"
    )
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(
            json.dumps(
                {
                    "suite": "terminal-bench-4.1-hard",
                    "timestamp": datetime.now(timezone.utc).isoformat(),
                    "label": args.label,
                    "endpoint": args.endpoint,
                    "model": args.model,
                    "passed": n_pass,
                    "total": len(results),
                    "pass_at_1_pct": pct,
                    "total_wall_sec": wall_tot,
                    "total_turns": tot_turns,
                    "median_turn_sec": med_turn,
                    "total_tool_calls": tot_calls,
                    "total_tool_errors": tot_errs,
                    "tasks": results,
                },
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
        print(f"Saved report -> {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
