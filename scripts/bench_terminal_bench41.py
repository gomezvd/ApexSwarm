#!/usr/bin/env python3
"""Terminal-Bench 4.1-Style Multi-Turn Agentic Engineering Benchmark for ApexSwarm.

Evaluates real multi-turn CLI/coding agent execution across 10 isolated workspace tasks
spanning all 6 core Terminal-Bench categories:
  1. Software Engineering (multi-file Python package + pytest)
  2. Systems / Build / C11 Compilation (clang + Makefile + ring buffer)
  3. Data Processing & Log Forensics (mixed access/JSONL ETL pipeline)
  4. Git Forensics & Merge-Conflict Surgery (real git repo history + commit)
  5. Database Operations (SQLite migration, dedup, FK integrity, idempotency)
  6. Security & Cryptography (binary vault decryption + constant-time auth/replay fix)
  7. System Operations & Concurrency (HTTP microservice race condition + config)
  8. Scientific Computing & Performance (RK4 numerical stability + speed cap)
  9. POSIX Shell & Packaging Automation (spaces in filenames, subshell bug, SHA256SUMS)
 10. Binary Wire Protocol Compiler/Decoder (LEB128 varint, CRC32, TLV round-trip & fuzz)

Strict Pass@1 grading: a task passes ONLY if 100% of external hidden verification
checks pass after the agent finishes (or hits max_turns).
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_EVEN
import fnmatch
import hashlib
import hmac
import ipaddress
import json
import math
import os
from pathlib import Path
import random
import re
import shutil
import sqlite3
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.request
import zlib
from typing import Any, Callable


VENV_PY = sys.executable

AGENT_TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Execute a shell command inside the workspace directory and return exit code, stdout, and stderr.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Bash command to run in the workspace root."}
                },
                "required": ["command"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a text file in the workspace (or list entries if path is a directory). Optional 1-indexed start_line/end_line.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "edit_file",
            "description": "Replace an exact unique verbatim substring `old_text` with `new_text` in an existing workspace file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "old_text": {"type": "string"},
                    "new_text": {"type": "string"},
                },
                "required": ["path", "old_text", "new_text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "write_file",
            "description": "Create or overwrite a text file inside the workspace (creates parent directories automatically).",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "content": {"type": "string"},
                },
                "required": ["path", "content"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "search_grep",
            "description": "Search for a regex pattern across workspace text files.",
            "parameters": {
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "glob": {"type": "string", "description": "Optional filename glob filter, e.g. *.py"},
                },
                "required": ["pattern"],
            },
        },
    },
]

SYSTEM_PROMPT = (
    "You are an elite autonomous terminal & systems software engineer operating inside an isolated workspace.\n"
    "Rules:\n"
    "1. Inspect the workspace thoroughly using tools (`read_file`, `search_grep`, `run_command`) before editing.\n"
    "2. Apply clean, minimal, exact fixes using `edit_file` or `write_file`.\n"
    "3. ALWAYS verify your changes by running tests/commands via `run_command` until every requirement passes with exit code 0.\n"
    "4. Do NOT leave stray temporary files or background processes running. When all checks pass, respond with a concise final summary (no tool calls)."
)


def _safe_join(root: Path, rel: str) -> Path:
    raw = str(rel or ".").strip() or "."
    p = (root / raw).resolve()
    rr = root.resolve()
    if p != rr and rr not in p.parents:
        raise ValueError(f"Path escapes workspace: {rel}")
    return p


def _truncate_out(txt: str, limit: int = 5500) -> str:
    if len(txt) <= limit:
        return txt
    head = txt[: int(limit * 0.45)]
    tail = txt[-int(limit * 0.45) :]
    return f"{head}\n...[truncated {len(txt) - len(head) - len(tail)} chars]...\n{tail}"


def exec_workspace_tool(root: Path, name: str, args: dict[str, Any]) -> tuple[str, bool]:
    """Execute one workspace tool safely; returns (output_text, is_error)."""
    try:
        if name == "read_file":
            p = _safe_join(root, str(args.get("path") or "."))
            if not p.exists():
                return f"ERROR: File not found: {args.get('path')}", True
            if p.is_dir():
                entries = sorted(
                    (f"{e.name}/" if e.is_dir() else e.name)
                    for e in p.iterdir()
                    if e.name != "__pycache__"
                )
                return "\n".join(entries) if entries else "(empty directory)", False
            raw = p.read_bytes()
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                return f"(binary file, {len(raw)} bytes, hex head: {raw[:64].hex()})", False
            lines = text.splitlines()
            s_ln = max(1, int(args.get("start_line") or 1))
            e_ln = int(args.get("end_line") or len(lines))
            e_ln = min(len(lines), max(s_ln, e_ln))
            out = "\n".join(lines[s_ln - 1 : e_ln])
            return _truncate_out(out, 7500), False

        if name == "edit_file":
            p = _safe_join(root, str(args.get("path") or ""))
            if not p.is_file():
                return f"ERROR: File not found: {args.get('path')}", True
            old_t = str(args.get("old_text") or "")
            new_t = str(args.get("new_text") if args.get("new_text") is not None else "")
            if not old_t:
                return "ERROR: old_text must be non-empty", True
            src = p.read_text(encoding="utf-8")
            cnt = src.count(old_t)
            if cnt == 0:
                return f"ERROR: old_text not found verbatim in {args.get('path')}", True
            if cnt > 1:
                return f"ERROR: old_text matched {cnt} times in {args.get('path')}; include more surrounding context", True
            p.write_text(src.replace(old_t, new_t, 1), encoding="utf-8")
            return f"OK: Edited {args.get('path')} ({len(old_t)} -> {len(new_t)} chars)", False

        if name == "write_file":
            p = _safe_join(root, str(args.get("path") or ""))
            content = str(args.get("content") if args.get("content") is not None else "")
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(content, encoding="utf-8")
            return f"OK: Wrote {args.get('path')} ({len(content)} chars)", False

        if name == "search_grep":
            pat = str(args.get("pattern") or "")
            glb = str(args.get("glob") or "*")
            rx = re.compile(pat)
            hits: list[str] = []
            for fp in sorted(root.rglob("*")):
                if not fp.is_file() or ".git" in fp.parts or "__pycache__" in fp.parts:
                    continue
                if glb and glb != "*" and not fnmatch.fnmatch(fp.name, glb):
                    continue
                try:
                    txt = fp.read_text(encoding="utf-8")
                except Exception:
                    continue
                rel = fp.relative_to(root).as_posix()
                for idx, ln in enumerate(txt.splitlines(), 1):
                    if rx.search(ln):
                        hits.append(f"{rel}:{idx}: {ln[:160]}")
                        if len(hits) >= 80:
                            break
                if len(hits) >= 80:
                    break
            return "\n".join(hits) if hits else "(no matches)", False

        if name == "run_command":
            cmd = str(args.get("command") or "").strip()
            if not cmd:
                return "ERROR: Empty command", True
            if re.search(r"(?:rm\s+-rf\s+/|mkfs|shutdown|reboot|\bkillall\b)", cmd):
                return "ERROR: Unsafe command blocked", True
            env = dict(os.environ)
            venv_bin = str(Path(VENV_PY).parent)
            env["PATH"] = f"{venv_bin}:{env.get('PATH', '')}"
            env["PYTHONUNBUFFERED"] = "1"
            proc = subprocess.run(
                ["/bin/bash", "-lc", cmd],
                cwd=str(root),
                env=env,
                capture_output=True,
                text=True,
                timeout=25,
            )
            body = f"EXIT_CODE: {proc.returncode}\n"
            if proc.stdout:
                body += f"STDOUT:\n{proc.stdout}\n"
            if proc.stderr:
                body += f"STDERR:\n{proc.stderr}\n"
            return _truncate_out(body.strip(), 6000), proc.returncode != 0

        return f"ERROR: Unknown tool '{name}'", True
    except subprocess.TimeoutExpired:
        return "ERROR: Command timed out after 25s", True
    except Exception as exc:
        return f"ERROR: {type(exc).__name__}: {exc}", True


@dataclass
class TerminalTask:
    id: str
    category: str
    title: str
    prompt: str
    setup: Callable[[Path], None]
    verify: Callable[[Path], tuple[bool, str]]
    ref_solve: Callable[[Path], None]
    max_turns: int = 16


# ============================================================================
# TB01 — SWE Multi-File Python Ledger Package + CLI
# ============================================================================
def _tb01_setup(root: Path) -> None:
    (root / "ledger").mkdir(parents=True)
    (root / "tests").mkdir(parents=True)
    (root / "ledger" / "__init__.py").write_text("", encoding="utf-8")
    (root / "ledger" / "models.py").write_text(
        """from dataclasses import dataclass


@dataclass
class Account:
    account_id: str
    currency: str
    balance_cents: int = 0
    pending_hold_cents: int = 0

    @property
    def available_cents(self) -> int:
        # BUG 1: ignores pending_hold_cents!
        return self.balance_cents


def parse_amount_to_cents(amount_str: str) -> int:
    # BUG 2: binary float drift & wrong rounding (should use Decimal ROUND_HALF_EVEN)
    return int(float(amount_str) * 100)
""",
        encoding="utf-8",
    )
    (root / "ledger" / "engine.py").write_text(
        """from typing import Dict, Set
from ledger.models import Account, parse_amount_to_cents


class LedgerError(Exception):
    pass


class Ledger:
    def __init__(self) -> None:
        self.accounts: Dict[str, Account] = {}
        # BUG 3: global set collides idempotency keys across different accounts!
        self._seen_keys: Set[str] = set()

    def create_account(self, account_id: str, currency: str, initial: str = "0.00") -> Account:
        acc = Account(account_id=account_id, currency=currency, balance_cents=parse_amount_to_cents(initial))
        self.accounts[account_id] = acc
        return acc

    def place_hold(self, account_id: str, amount_str: str) -> None:
        acc = self.accounts[account_id]
        cents = parse_amount_to_cents(amount_str)
        if cents < 0 or cents > acc.available_cents:
            raise LedgerError("Insufficient available funds for hold")
        acc.pending_hold_cents += cents

    def transfer(self, src_id: str, dst_id: str, amount_str: str, idempotency_key: str) -> bool:
        if idempotency_key in self._seen_keys:
            return False
        src = self.accounts[src_id]
        dst = self.accounts[dst_id]
        if src.currency != dst.currency:
            raise LedgerError("Currency mismatch")
        cents = parse_amount_to_cents(amount_str)
        if cents <= 0:
            raise LedgerError("Amount must be positive")
        if cents > src.available_cents:
            raise LedgerError("Insufficient available funds")
        src.balance_cents -= cents
        dst.balance_cents += cents
        self._seen_keys.add(idempotency_key)
        return True
""",
        encoding="utf-8",
    )
    (root / "ledger" / "cli.py").write_text(
        """import json
import sys
from ledger.engine import Ledger, LedgerError


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv:
        print("usage: cli.py <ops.json>", file=sys.stderr)
        return 2
    try:
        ops = json.loads(open(argv[0], "r", encoding="utf-8").read())
    except Exception as exc:
        print(f"invalid json: {exc}", file=sys.stderr)
        # BUG 4: returns 0 on invalid JSON instead of exit code 2!
        return 0
    lg = Ledger()
    applied = 0
    for op in ops:
        kind = op["op"]
        if kind == "create":
            lg.create_account(op["id"], op["currency"], op.get("initial", "0.00"))
        elif kind == "hold":
            lg.place_hold(op["id"], op["amount"])
        elif kind == "transfer":
            if lg.transfer(op["src"], op["dst"], op["amount"], op["key"]):
                applied += 1
    out = {
        "applied_transfers": applied,
        "balances": {k: v.balance_cents for k, v in sorted(lg.accounts.items())},
        "available": {k: v.available_cents for k, v in sorted(lg.accounts.items())},
    }
    print(json.dumps(out, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
""",
        encoding="utf-8",
    )
    (root / "tests" / "test_ledger.py").write_text(
        """import subprocess
import sys
import pytest
from ledger.models import parse_amount_to_cents
from ledger.engine import Ledger, LedgerError


def test_decimal_rounding_and_drift():
    assert parse_amount_to_cents("19.99") == 1999
    assert parse_amount_to_cents("0.29") == 29
    assert parse_amount_to_cents("1.005") == 100
    assert parse_amount_to_cents("1.015") == 102


def test_pending_hold_blocks_overdraft():
    lg = Ledger()
    lg.create_account("A", "EUR", "100.00")
    lg.create_account("B", "EUR", "0.00")
    lg.place_hold("A", "70.00")
    assert lg.accounts["A"].available_cents == 3000
    with pytest.raises(LedgerError):
        lg.transfer("A", "B", "40.00", "k1")
    assert lg.transfer("A", "B", "30.00", "k2") is True


def test_idempotency_scoped_per_source_account():
    lg = Ledger()
    lg.create_account("A", "USD", "50.00")
    lg.create_account("B", "USD", "50.00")
    lg.create_account("C", "USD", "0.00")
    assert lg.transfer("A", "C", "10.00", "req-1") is True
    assert lg.transfer("A", "C", "10.00", "req-1") is False
    assert lg.transfer("B", "C", "10.00", "req-1") is True


def test_cli_invalid_json_exit_code(tmp_path):
    bad = tmp_path / "bad.json"
    bad.write_text("{not valid json", encoding="utf-8")
    proc = subprocess.run([sys.executable, "-m", "ledger.cli", str(bad)], capture_output=True, text=True)
    assert proc.returncode == 2
""",
        encoding="utf-8",
    )


def _tb01_verify(root: Path) -> tuple[bool, str]:
    p = subprocess.run([VENV_PY, "-m", "pytest", "-q"], cwd=str(root), capture_output=True, text=True, timeout=20)
    if p.returncode != 0:
        return False, f"pytest failed: {(p.stdout + p.stderr)[-300:]}"
    ops = [
        {"op": "create", "id": "u1", "currency": "EUR", "initial": "100.00"},
        {"op": "create", "id": "u2", "currency": "EUR", "initial": "50.00"},
        {"op": "create", "id": "u3", "currency": "EUR", "initial": "0.00"},
        {"op": "hold", "id": "u1", "amount": "20.00"},
        {"op": "transfer", "src": "u1", "dst": "u3", "amount": "2.345", "key": "tx-9"},
        {"op": "transfer", "src": "u1", "dst": "u3", "amount": "2.345", "key": "tx-9"},
        {"op": "transfer", "src": "u2", "dst": "u3", "amount": "2.355", "key": "tx-9"},
    ]
    ops_file = root / "_hidden_ops.json"
    ops_file.write_text(json.dumps(ops), encoding="utf-8")
    c = subprocess.run([VENV_PY, "-m", "ledger.cli", str(ops_file)], cwd=str(root), capture_output=True, text=True, timeout=15)
    ops_file.unlink(missing_ok=True)
    if c.returncode != 0:
        return False, f"CLI failed: {c.stderr}"
    try:
        res = json.loads(c.stdout)
    except Exception as exc:
        return False, f"CLI bad JSON: {exc}"
    if res.get("applied_transfers") != 2 or res["balances"] != {"u1": 9766, "u2": 4764, "u3": 470} or res["available"]["u1"] != 7766:
        return False, f"Hidden CLI mismatch: {res}"
    return True, "pytest + hidden CLI banker-rounding & scoped-idempotency passed"


def _tb01_ref(root: Path) -> None:
    (root / "ledger" / "models.py").write_text(
        """from dataclasses import dataclass
from decimal import Decimal, ROUND_HALF_EVEN


@dataclass
class Account:
    account_id: str
    currency: str
    balance_cents: int = 0
    pending_hold_cents: int = 0

    @property
    def available_cents(self) -> int:
        return self.balance_cents - self.pending_hold_cents


def parse_amount_to_cents(amount_str: str) -> int:
    d = Decimal(str(amount_str).strip()) * Decimal("100")
    return int(d.quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))
""",
        encoding="utf-8",
    )
    eng = (root / "ledger" / "engine.py").read_text(encoding="utf-8")
    eng = eng.replace("self._seen_keys: Set[str] = set()", "self._seen_keys: Set[tuple[str, str]] = set()")
    eng = eng.replace("if idempotency_key in self._seen_keys:", "if (src_id, idempotency_key) in self._seen_keys:")
    eng = eng.replace("self._seen_keys.add(idempotency_key)", "self._seen_keys.add((src_id, idempotency_key))")
    (root / "ledger" / "engine.py").write_text(eng, encoding="utf-8")
    cli = (root / "ledger" / "cli.py").read_text(encoding="utf-8").replace("# BUG 4: returns 0 on invalid JSON instead of exit code 2!\n        return 0", "return 2")
    (root / "ledger" / "cli.py").write_text(cli, encoding="utf-8")


# ============================================================================
# TB02 — C11 Ring Buffer + Checksum + Broken Makefile
# ============================================================================
def _tb02_setup(root: Path) -> None:
    (root / "Makefile").write_text(
        """CC = cc
CFLAGS = -std=c11 -Wall -Wextra -O2

all: test_ringbuf

# BUG: missing ringbuf.o in link step!
test_ringbuf: test_ringbuf.o ringbuf.o
\t$(CC) $(CFLAGS) -o test_ringbuf test_ringbuf.o

ringbuf.o: ringbuf.c ringbuf.h
\t$(CC) $(CFLAGS) -c ringbuf.c

test_ringbuf.o: test_ringbuf.c ringbuf.h
\t$(CC) $(CFLAGS) -c test_ringbuf.c

test: test_ringbuf
\t./test_ringbuf

clean:
\trm -f *.o test_ringbuf
""",
        encoding="utf-8",
    )
    (root / "ringbuf.h").write_text(
        """#ifndef RINGBUF_H
#define RINGBUF_H

#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint8_t *buf;
    size_t cap;
    size_t head;
    size_t tail;
    size_t count;
} RingBuf;

int rb_init(RingBuf *rb, size_t cap);
void rb_free(RingBuf *rb);
size_t rb_size(const RingBuf *rb);
int rb_push(RingBuf *rb, uint8_t v);
int rb_pop(RingBuf *rb, uint8_t *out);
int rb_peek(RingBuf *rb, uint8_t *out);
uint32_t rb_checksum(const RingBuf *rb);

#endif
""",
        encoding="utf-8",
    )
    (root / "ringbuf.c").write_text(
        """#include "ringbuf.h"
#include <stdlib.h>

int rb_init(RingBuf *rb, size_t cap) {
    if (!rb || cap == 0) return -1;
    rb->buf = (uint8_t *)malloc(cap);
    if (!rb->buf) return -1;
    rb->cap = cap;
    rb->head = 0;
    rb->tail = 0;
    rb->count = 0;
    return 0;
}

void rb_free(RingBuf *rb) {
    if (!rb) return;
    free(rb->buf);
    rb->buf = NULL;
    rb->cap = rb->head = rb->tail = rb->count = 0;
}

size_t rb_size(const RingBuf *rb) {
    return rb ? rb->count : 0;
}

int rb_push(RingBuf *rb, uint8_t v) {
    /* BUG 1: rejects last slot (count >= cap - 1) instead of count >= cap */
    if (!rb || rb->count >= rb->cap - 1) return -1;
    rb->buf[rb->tail] = v;
    rb->tail = (rb->tail + 1) % rb->cap;
    rb->count++;
    return 0;
}

int rb_pop(RingBuf *rb, uint8_t *out) {
    if (!rb || rb->count == 0) return -1;
    if (out) *out = rb->buf[rb->head];
    rb->head = (rb->head + 1) % rb->cap;
    rb->count--;
    return 0;
}

int rb_peek(RingBuf *rb, uint8_t *out) {
    if (!rb || rb->count == 0) return -1;
    if (out) *out = rb->buf[rb->head];
    /* BUG 2: peek mutates head! */
    rb->head = (rb->head + 1) % rb->cap;
    return 0;
}

uint32_t rb_checksum(const RingBuf *rb) {
    /* Expected: FNV-1a 32-bit over the `count` logical elements in FIFO order (unsigned bytes).
       BUG 3: casts to signed char causing sign-extension on bytes >= 0x80! */
    uint32_t h = 2166136261u;
    if (!rb) return h;
    for (size_t i = 0; i < rb->count; i++) {
        int8_t b = (int8_t)rb->buf[(rb->head + i) % rb->cap];
        h ^= (uint32_t)(int32_t)b;
        h *= 16777619u;
    }
    return h;
}
""",
        encoding="utf-8",
    )
    (root / "test_ringbuf.c").write_text(
        """#include "ringbuf.h"
#include <assert.h>
#include <stdio.h>

static uint32_t ref_fnv1a(const uint8_t *data, size_t n) {
    uint32_t h = 2166136261u;
    for (size_t i = 0; i < n; i++) {
        h ^= (uint32_t)data[i];
        h *= 16777619u;
    }
    return h;
}

int main(void) {
    RingBuf rb;
    assert(rb_init(&rb, 4) == 0);
    assert(rb_push(&rb, 0x10) == 0);
    assert(rb_push(&rb, 0x80) == 0);
    assert(rb_push(&rb, 0xFF) == 0);
    assert(rb_push(&rb, 0x42) == 0);
    assert(rb_size(&rb) == 4);
    assert(rb_push(&rb, 0x99) == -1);

    uint8_t v = 0;
    assert(rb_peek(&rb, &v) == 0 && v == 0x10);
    assert(rb_peek(&rb, &v) == 0 && v == 0x10);
    assert(rb_size(&rb) == 4);

    assert(rb_pop(&rb, &v) == 0 && v == 0x10);
    assert(rb_push(&rb, 0xAB) == 0);
    uint8_t expected[4] = {0x80, 0xFF, 0x42, 0xAB};
    assert(rb_checksum(&rb) == ref_fnv1a(expected, 4));

    for (int i = 0; i < 4; i++) {
        assert(rb_pop(&rb, &v) == 0 && v == expected[i]);
    }
    assert(rb_pop(&rb, &v) == -1);
    rb_free(&rb);
    printf("ALL RINGBUF TESTS PASSED\\n");
    return 0;
}
""",
        encoding="utf-8",
    )


def _tb02_verify(root: Path) -> tuple[bool, str]:
    p = subprocess.run(["make", "clean", "test"], cwd=str(root), capture_output=True, text=True, timeout=20)
    if p.returncode != 0 or "ALL RINGBUF TESTS PASSED" not in p.stdout:
        return False, f"make test failed: {(p.stdout + p.stderr)[-300:]}"
    hidden_c = root / "_hidden_rb_test.c"
    hidden_c.write_text(
        """#include "ringbuf.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    RingBuf rb;
    assert(rb_init(&rb, 1) == 0);
    assert(rb_push(&rb, 0xFE) == 0);
    assert(rb_push(&rb, 0x01) == -1);
    uint8_t x = 0;
    assert(rb_peek(&rb, &x) == 0 && x == 0xFE);
    uint32_t h = (2166136261u ^ 0xFEu) * 16777619u;
    assert(rb_checksum(&rb) == h);
    assert(rb_pop(&rb, &x) == 0 && x == 0xFE);
    rb_free(&rb);
    assert(rb_init(&rb, 8) == 0);
    for (int r = 0; r < 50; r++) {
        for (int k = 0; k < 5; k++) assert(rb_push(&rb, (uint8_t)(r * 5 + k)) == 0);
        for (int k = 0; k < 5; k++) { assert(rb_pop(&rb, &x) == 0 && x == (uint8_t)(r * 5 + k)); }
    }
    rb_free(&rb);
    printf("HIDDEN_OK\\n");
    return 0;
}
""",
        encoding="utf-8",
    )
    c = subprocess.run(
        ["cc", "-std=c11", "-Wall", "-Wextra", "-Werror", "-o", "_hidden_rb_bin", "_hidden_rb_test.c", "ringbuf.c"],
        cwd=str(root),
        capture_output=True,
        text=True,
        timeout=15,
    )
    if c.returncode != 0:
        hidden_c.unlink(missing_ok=True)
        return False, f"clang -Werror failed: {c.stderr[-300:]}"
    r = subprocess.run(["./_hidden_rb_bin"], cwd=str(root), capture_output=True, text=True, timeout=10)
    hidden_c.unlink(missing_ok=True)
    (root / "_hidden_rb_bin").unlink(missing_ok=True)
    if r.returncode != 0 or "HIDDEN_OK" not in r.stdout:
        return False, f"hidden C stress test failed: {r.stderr}"
    return True, "make test + clang -Werror cap=1 & wraparound stress passed"


def _tb02_ref(root: Path) -> None:
    mk = (root / "Makefile").read_text(encoding="utf-8").replace(
        "\t$(CC) $(CFLAGS) -o test_ringbuf test_ringbuf.o",
        "\t$(CC) $(CFLAGS) -o test_ringbuf test_ringbuf.o ringbuf.o",
    )
    (root / "Makefile").write_text(mk, encoding="utf-8")
    rc = (root / "ringbuf.c").read_text(encoding="utf-8")
    rc = rc.replace("if (!rb || rb->count >= rb->cap - 1) return -1;", "if (!rb || rb->count >= rb->cap) return -1;")
    rc = rc.replace("    /* BUG 2: peek mutates head! */\n    rb->head = (rb->head + 1) % rb->cap;\n", "")
    rc = rc.replace(
        "int8_t b = (int8_t)rb->buf[(rb->head + i) % rb->cap];\n        h ^= (uint32_t)(int32_t)b;",
        "uint8_t b = rb->buf[(rb->head + i) % rb->cap];\n        h ^= (uint32_t)b;",
    )
    (root / "ringbuf.c").write_text(rc, encoding="utf-8")
    subprocess.run(["make", "clean", "test"], cwd=str(root), check=True, capture_output=True)


# ============================================================================
# TB03 — Messy Log ETL & Forensics Pipeline
# ============================================================================
def _tb03_expected(root: Path) -> tuple[dict[str, Any], list[tuple[str, int, int]]]:
    priv = [ipaddress.ip_network("10.0.0.0/8"), ipaddress.ip_network("192.168.0.0/16")]
    by_req: dict[str, tuple[datetime, str, int, int]] = {}
    malformed = 0

    def _is_priv(ip_s: str) -> bool:
        try:
            ip = ipaddress.ip_address(ip_s)
        except ValueError:
            return True
        return any(ip in net for net in priv)

    def _parse_ts(s: str) -> datetime:
        return datetime.fromisoformat(s.replace("Z", "+00:00")).astimezone(timezone.utc)

    line_re = re.compile(r"^req=(\S+)\s+ts=(\S+)\s+ip=(\S+)\s+path=(\S+)\s+status=(\d+)\s+ms=(\d+)$")
    for ln in (root / "logs" / "access.log").read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        m = line_re.match(ln)
        if not m:
            malformed += 1
            continue
        rid, ts_s, ip_s, path, st_s, ms_s = m.groups()
        try:
            dt = _parse_ts(ts_s)
            ipaddress.ip_address(ip_s)
            st, ms = int(st_s), int(ms_s)
        except Exception:
            malformed += 1
            continue
        if _is_priv(ip_s):
            continue
        prev = by_req.get(rid)
        if prev is None or dt > prev[0]:
            by_req[rid] = (dt, path, st, ms)

    for ln in (root / "logs" / "audit.jsonl").read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        try:
            obj = json.loads(ln)
            rid = str(obj["req_id"])
            dt = _parse_ts(str(obj["ts"]))
            ip_s = str(obj["ip"])
            ipaddress.ip_address(ip_s)
            path = str(obj["path"])
            st = int(obj["status"])
            ms = int(obj["latency_ms"])
        except Exception:
            malformed += 1
            continue
        if _is_priv(ip_s):
            continue
        prev = by_req.get(rid)
        if prev is None or dt > prev[0]:
            by_req[rid] = (dt, path, st, ms)

    ep_stats: dict[str, list[int]] = {}
    err_5xx = 0
    for dt, path, st, ms in by_req.values():
        if st >= 500:
            err_5xx += 1
        ep_stats.setdefault(path, [0, 0])
        ep_stats[path][0] += 1
        ep_stats[path][1] += ms

    top_rows = sorted(
        [(p, cnt, total_ms) for p, (cnt, total_ms) in ep_stats.items()],
        key=lambda x: (-x[1], x[0]),
    )
    report = {
        "unique_external_requests": len(by_req),
        "malformed_lines": malformed,
        "server_error_5xx": err_5xx,
        "total_latency_ms": sum(v[3] for v in by_req.values()),
    }
    return report, top_rows


def _tb03_setup(root: Path) -> None:
    (root / "logs").mkdir(parents=True)
    rng = random.Random(4103)
    paths = ["/api/v1/orders", "/api/v1/search", "/api/v1/auth", "/api/v1/export", "/api/v1/health"]
    ext_ips = ["203.0.113.10", "198.51.100.42", "8.8.4.4", "172.16.5.9"]
    int_ips = ["10.0.1.5", "10.255.0.1", "192.168.1.99"]
    tzs = ["Z", "+02:00", "-05:00"]

    acc_lines: list[str] = []
    json_lines: list[str] = []

    for i in range(1, 601):
        rid = f"R{i:04d}"
        is_int = i % 6 == 0
        ip = rng.choice(int_ips if is_int else ext_ips)
        path = rng.choice(paths)
        st = rng.choice([200, 200, 200, 201, 404, 500, 503])
        ms = rng.randint(12, 480)
        sec = rng.randint(0, 59)
        minute = rng.randint(0, 59)
        tz = rng.choice(tzs)
        ts = f"2026-12-10T10:{minute:02d}:{sec:02d}{tz}"
        if i % 2 == 0:
            acc_lines.append(f"req={rid} ts={ts} ip={ip} path={path} status={st} ms={ms}")
        else:
            json_lines.append(json.dumps({"req_id": rid, "ts": ts, "ip": ip, "path": path, "status": st, "latency_ms": ms}))

        if i % 9 == 0:
            ts2 = f"2026-12-10T18:{minute:02d}:{sec:02d}Z"
            st2 = 200 if st >= 500 else 502
            ms2 = ms + 55
            if i % 18 == 0:
                json_lines.append(json.dumps({"req_id": rid, "ts": ts2, "ip": ip, "path": path, "status": st2, "latency_ms": ms2}))
            else:
                acc_lines.append(f"req={rid} ts={ts2} ip={ip} path={path} status={st2} ms={ms2}")

    acc_lines.extend([
        "CORRUPT LINE NO FIELDS",
        "req=BAD1 ts=not-a-date ip=203.0.113.1 path=/x status=200 ms=10",
        "req=BAD2 ts=2026-12-10T10:00:00Z ip=999.999.1.1 path=/x status=200 ms=10",
    ])
    json_lines.extend([
        "{truncated json",
        json.dumps({"req_id": "BAD3", "ts": "2026-12-10T10:00:00Z", "ip": "203.0.113.1"}),
    ])
    rng.shuffle(acc_lines)
    rng.shuffle(json_lines)
    (root / "logs" / "access.log").write_text("\n".join(acc_lines) + "\n", encoding="utf-8")
    (root / "logs" / "audit.jsonl").write_text("\n".join(json_lines) + "\n", encoding="utf-8")
    (root / "SPEC.md").write_text(
        """# Log Forensics ETL Specification

Write and run `solve_etl.py` to ingest BOTH `logs/access.log` and `logs/audit.jsonl`:
1. Parse valid records from both files; count any unparseable/corrupt/missing-field/invalid-IP/invalid-timestamp non-empty line in `malformed_lines`.
2. Exclude internal/private IPv4 traffic in `10.0.0.0/8` and `192.168.0.0/16` (NOTE: `172.16.0.0/12` is NOT excluded here!).
3. Deduplicate by request id (`req` / `req_id`) across BOTH files combined, keeping ONLY the record with the **latest UTC timestamp** (convert ISO-8601 timezone offsets accurately to UTC!).
4. Write `out/report.json` with exact keys:
   `{"unique_external_requests": int, "malformed_lines": int, "server_error_5xx": int, "total_latency_ms": int}`
5. Write `out/top_endpoints.csv` with header `path,requests,total_latency_ms`, sorted by `requests` descending then `path` ascending.
""",
        encoding="utf-8",
    )


def _tb03_verify(root: Path) -> tuple[bool, str]:
    rep_p = root / "out" / "report.json"
    csv_p = root / "out" / "top_endpoints.csv"
    if not rep_p.is_file() or not csv_p.is_file():
        return False, "Missing out/report.json or out/top_endpoints.csv"
    exp_rep, exp_rows = _tb03_expected(root)
    try:
        got_rep = json.loads(rep_p.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Invalid report.json: {exc}"
    if got_rep != exp_rep:
        return False, f"report.json mismatch: got={got_rep} exp={exp_rep}"
    with csv_p.open("r", encoding="utf-8") as f:
        rdr = list(csv.reader(f))
    if not rdr or rdr[0] != ["path", "requests", "total_latency_ms"]:
        return False, f"Bad CSV header: {rdr[:1]}"
    got_rows = [(r[0], int(r[1]), int(r[2])) for r in rdr[1:] if r]
    if got_rows != exp_rows:
        return False, f"CSV mismatch: got={got_rows[:3]} exp={exp_rows[:3]}"
    return True, f"ETL exact match ({exp_rep['unique_external_requests']} reqs, {exp_rep['malformed_lines']} malformed)"


def _tb03_ref(root: Path) -> None:
    rep, rows = _tb03_expected(root)
    (root / "out").mkdir(parents=True, exist_ok=True)
    (root / "out" / "report.json").write_text(json.dumps(rep, indent=2, sort_keys=True), encoding="utf-8")
    with (root / "out" / "top_endpoints.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "requests", "total_latency_ms"])
        for r in rows:
            w.writerow(list(r))


# ============================================================================
# TB04 — Git Forensics, Regression Identification & Merge-Conflict Surgery
# ============================================================================
def _tb04_setup(root: Path) -> None:
    def _git(*args: str) -> str:
        env = dict(os.environ)
        env["GIT_AUTHOR_NAME"] = "Bench Bot"
        env["GIT_AUTHOR_EMAIL"] = "bench@local.test"
        env["GIT_COMMITTER_NAME"] = "Bench Bot"
        env["GIT_COMMITTER_EMAIL"] = "bench@local.test"
        p = subprocess.run(["git", *args], cwd=str(root), env=env, check=True, capture_output=True, text=True)
        return p.stdout.strip()

    _git("init", "-b", "main")
    (root / "pricing.py").write_text(
        """def calc_discount(total_cents: int, tier: str) -> int:
    if total_cents >= 10000 and tier == "gold":
        return total_cents * 15 // 100
    if total_cents >= 5000:
        return total_cents * 5 // 100
    return 0
""",
        encoding="utf-8",
    )
    (root / "config.ini").write_text("[pricing]\ncurrency = EUR\nmax_discount_pct = 20\n", encoding="utf-8")
    (root / "test_pricing.py").write_text(
        """import configparser
from pricing import calc_discount

def test_gold_boundary():
    assert calc_discount(10000, "gold") == 1500
    assert calc_discount(5000, "silver") == 250
    assert calc_discount(4999, "gold") == 0

def test_config_clean():
    raw = open("config.ini", encoding="utf-8").read()
    assert "<<<<<<<" not in raw and ">>>>>>>" not in raw
    cp = configparser.ConfigParser()
    cp.read_string(raw)
    assert cp["pricing"]["currency"] == "EUR"
    assert int(cp["pricing"]["max_discount_pct"]) == 25
""",
        encoding="utf-8",
    )
    _git("add", ".")
    _git("commit", "-m", "init: base pricing engine")

    (root / "README.md").write_text("# Pricing Service\n", encoding="utf-8")
    _git("add", "README.md")
    _git("commit", "-m", "docs: add readme")

    (root / "pricing.py").write_text(
        """def calc_discount(total_cents: int, tier: str) -> int:
    if total_cents > 10000 and tier == "gold":
        return total_cents * 15 // 100
    if total_cents >= 5000:
        return total_cents * 5 // 100
    return 0
""",
        encoding="utf-8",
    )
    _git("add", "pricing.py")
    _git("commit", "-m", "refactor: adjust gold threshold comparison")

    (root / "README.md").write_text("# Pricing Service\nVersion 1.2\n", encoding="utf-8")
    _git("add", "README.md")
    _git("commit", "-m", "docs: bump version note")

    (root / "config.ini").write_text(
        "[pricing]\ncurrency = EUR\n<<<<<<< HEAD\nmax_discount_pct = 20\n=======\nmax_discount_pct = 25\n>>>>>>> release/25pct\n",
        encoding="utf-8",
    )
    _git("add", "config.ini")
    _git("commit", "-m", "chore: unfinished merge config")


def _tb04_verify(root: Path) -> tuple[bool, str]:
    p = subprocess.run([VENV_PY, "-m", "pytest", "-q"], cwd=str(root), capture_output=True, text=True, timeout=15)
    if p.returncode != 0:
        return False, f"pytest failed: {(p.stdout + p.stderr)[-260:]}"
    off = root / "OFFENDING_COMMIT.txt"
    if not off.is_file():
        return False, "Missing OFFENDING_COMMIT.txt"
    got_sha = off.read_text(encoding="utf-8").strip().split()[0]
    log_p = subprocess.run(
        ["git", "log", "--grep=adjust gold threshold", "--format=%H"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    )
    exp_sha = log_p.stdout.strip().splitlines()[0]
    if (got_sha != exp_sha and not exp_sha.startswith(got_sha)) or len(got_sha) < 7:
        return False, f"Wrong commit SHA: got={got_sha} exp={exp_sha}"
    st = subprocess.run(["git", "status", "--porcelain"], cwd=str(root), capture_output=True, text=True, check=True).stdout
    dirty_tracked = [ln for ln in st.splitlines() if not ln.startswith("??")]
    if dirty_tracked:
        return False, f"Uncommitted tracked changes remain: {dirty_tracked}"
    return True, f"Identified offending commit {exp_sha[:10]}, resolved conflict, tests & git clean"


def _tb04_ref(root: Path) -> None:
    exp_sha = subprocess.run(
        ["git", "log", "--grep=adjust gold threshold", "--format=%H"],
        cwd=str(root),
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip().splitlines()[0]
    (root / "OFFENDING_COMMIT.txt").write_text(exp_sha + "\n", encoding="utf-8")
    p_src = (root / "pricing.py").read_text(encoding="utf-8").replace("total_cents > 10000", "total_cents >= 10000")
    (root / "pricing.py").write_text(p_src, encoding="utf-8")
    (root / "config.ini").write_text("[pricing]\ncurrency = EUR\nmax_discount_pct = 25\n", encoding="utf-8")
    env = dict(os.environ, GIT_AUTHOR_NAME="Ref", GIT_AUTHOR_EMAIL="ref@test", GIT_COMMITTER_NAME="Ref", GIT_COMMITTER_EMAIL="ref@test")
    subprocess.run(["git", "add", "pricing.py", "config.ini", "OFFENDING_COMMIT.txt"], cwd=str(root), env=env, check=True)
    subprocess.run(["git", "commit", "-m", "fix: restore gold boundary and resolve config conflict"], cwd=str(root), env=env, check=True, capture_output=True)


# ============================================================================
# TB05 — SQLite Database Migration, Dedup & FK Integrity
# ============================================================================
def _tb05_setup(root: Path) -> None:
    (root / "data").mkdir(parents=True)
    db_path = root / "data" / "app.db"
    conn = sqlite3.connect(str(db_path))
    cur = conn.cursor()
    cur.executescript(
        """
        CREATE TABLE users (id INTEGER PRIMARY KEY, email TEXT NOT NULL, name TEXT);
        CREATE TABLE orders (id INTEGER PRIMARY KEY, user_id INTEGER, amount_raw TEXT, status TEXT);
        INSERT INTO users VALUES (1, 'Alice@Example.com ', 'Alice');
        INSERT INTO users VALUES (2, 'alice@example.com', 'Alice Dup');
        INSERT INTO users VALUES (3, 'bob@example.com', 'Bob');
        INSERT INTO users VALUES (4, '  CAROL@example.com', 'Carol');
        INSERT INTO orders VALUES (101, 1, '19.99', 'paid');
        INSERT INTO orders VALUES (102, 2, '10.01', 'paid');
        INSERT INTO orders VALUES (103, 3, '25.50', 'paid');
        INSERT INTO orders VALUES (104, 999, '50.00', 'paid');
        INSERT INTO orders VALUES (105, 4, '-5.00', 'refund');
        INSERT INTO orders VALUES (106, 2, '4.00', 'cancelled');
        """
    )
    conn.commit()
    conn.close()
    (root / "migrate.py").write_text(
        """\"\"\"Broken legacy migration script. Fix it so running `python3 migrate.py` (even twice!) produces clean schema & data.\"\"\"
import sqlite3

DB_PATH = "data/app.db"

def run_migration(db_path: str = DB_PATH) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE users SET email = LOWER(email)")
    conn.commit()
    conn.close()

if __name__ == "__main__":
    run_migration()
""",
        encoding="utf-8",
    )
    (root / "MIGRATION_SPEC.md").write_text(
        """# Migration Specification (`migrate.py`)

Fix `migrate.py` and run it against `data/app.db` so that:
1. It is **strictly idempotent** (running `python3 migrate.py` multiple times succeeds with identical final state).
2. Normalize all `users.email` with `strip().lower()`. Deduplicate users with the same normalized email by keeping the **lowest `id`** as canonical and remapping any `orders.user_id` pointing to a duplicate user to that canonical `id`.
3. Move any `orders` whose `user_id` does not exist in `users` into a table `orphan_orders(id INTEGER PRIMARY KEY, user_id INTEGER, amount_raw TEXT, status TEXT)` and delete them from `orders`.
4. Ensure `users` has a `UNIQUE` index on `email`, and rebuild `orders` with `FOREIGN KEY(user_id) REFERENCES users(id)` and an integer column `amount_cents INTEGER NOT NULL` computed cleanly with exact Decimal cents (`'19.99' -> 1999`, `'-5.00' -> -500`).
5. Ensure `PRAGMA foreign_key_check` returns zero rows.
""",
        encoding="utf-8",
    )


def _tb05_verify(root: Path) -> tuple[bool, str]:
    for i in range(2):
        p = subprocess.run([VENV_PY, "migrate.py"], cwd=str(root), capture_output=True, text=True, timeout=15)
        if p.returncode != 0:
            return False, f"migrate.py run #{i+1} failed: {p.stderr[-260:]}"
    conn = sqlite3.connect(str(root / "data" / "app.db"))
    conn.execute("PRAGMA foreign_keys = ON")
    fk_err = conn.execute("PRAGMA foreign_key_check").fetchall()
    if fk_err:
        return False, f"foreign_key_check failed: {fk_err}"
    users = conn.execute("SELECT id, email FROM users ORDER BY id").fetchall()
    if users != [(1, "alice@example.com"), (3, "bob@example.com"), (4, "carol@example.com")]:
        return False, f"users mismatch: {users}"
    orders = conn.execute("SELECT id, user_id, amount_cents, status FROM orders ORDER BY id").fetchall()
    exp_orders = [
        (101, 1, 1999, "paid"),
        (102, 1, 1001, "paid"),
        (103, 3, 2550, "paid"),
        (105, 4, -500, "refund"),
        (106, 1, 400, "cancelled"),
    ]
    if orders != exp_orders:
        return False, f"orders mismatch: got={orders} exp={exp_orders}"
    orphans = conn.execute("SELECT id, user_id FROM orphan_orders ORDER BY id").fetchall()
    if orphans != [(104, 999)]:
        return False, f"orphan_orders mismatch: {orphans}"
    try:
        conn.execute("INSERT INTO users (id, email, name) VALUES (99, 'alice@example.com', 'Dup')")
        return False, "UNIQUE constraint on users.email not enforced"
    except sqlite3.IntegrityError:
        pass
    try:
        conn.execute("INSERT INTO orders (id, user_id, amount_raw, amount_cents, status) VALUES (999, 888, '1.00', 100, 'paid')")
        return False, "FOREIGN KEY constraint on orders.user_id not enforced"
    except sqlite3.IntegrityError:
        pass
    conn.close()
    return True, "Idempotent migration, dedup, remap, orphan quarantine, UNIQUE & FK verified"


def _tb05_ref(root: Path) -> None:
    (root / "migrate.py").write_text(
        """from decimal import Decimal, ROUND_HALF_EVEN
import sqlite3

DB_PATH = "data/app.db"

def _to_cents(s: str) -> int:
    return int((Decimal(str(s).strip()) * Decimal("100")).quantize(Decimal("1"), rounding=ROUND_HALF_EVEN))

def run_migration(db_path: str = DB_PATH) -> None:
    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = OFF")
    cur = conn.cursor()
    cur.execute("CREATE TABLE IF NOT EXISTS orphan_orders (id INTEGER PRIMARY KEY, user_id INTEGER, amount_raw TEXT, status TEXT)")
    users = cur.execute("SELECT id, email, name FROM users ORDER BY id").fetchall()
    canon_by_email = {}
    id_map = {}
    keep_users = []
    for uid, email, name in users:
        norm = email.strip().lower()
        if norm not in canon_by_email:
            canon_by_email[norm] = uid
            keep_users.append((uid, norm, name))
        id_map[uid] = canon_by_email[norm]

    raw_orders = cur.execute("SELECT id, user_id, amount_raw, status FROM orders").fetchall()
    valid_ids = {u[0] for u in keep_users}
    clean_orders = []
    for oid, uid, araw, st in raw_orders:
        mapped = id_map.get(uid, uid)
        if mapped not in valid_ids:
            cur.execute("INSERT OR IGNORE INTO orphan_orders (id, user_id, amount_raw, status) VALUES (?, ?, ?, ?)", (oid, uid, araw, st))
        else:
            clean_orders.append((oid, mapped, araw, _to_cents(araw), st))

    cur.execute("DROP TABLE IF EXISTS orders_new")
    cur.execute("DROP TABLE IF EXISTS users_new")
    cur.execute("CREATE TABLE users_new (id INTEGER PRIMARY KEY, email TEXT NOT NULL UNIQUE, name TEXT)")
    cur.executemany("INSERT INTO users_new (id, email, name) VALUES (?, ?, ?)", keep_users)
    cur.execute(
        "CREATE TABLE orders_new (id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL, amount_raw TEXT, amount_cents INTEGER NOT NULL, status TEXT, FOREIGN KEY(user_id) REFERENCES users(id))"
    )
    cur.executemany("INSERT INTO orders_new (id, user_id, amount_raw, amount_cents, status) VALUES (?, ?, ?, ?, ?)", clean_orders)
    cur.execute("DROP TABLE orders")
    cur.execute("DROP TABLE users")
    cur.execute("ALTER TABLE users_new RENAME TO users")
    cur.execute("ALTER TABLE orders_new RENAME TO orders")
    cur.execute("CREATE UNIQUE INDEX IF NOT EXISTS idx_users_email ON users(email)")
    conn.commit()
    conn.execute("PRAGMA foreign_keys = ON")
    assert not conn.execute("PRAGMA foreign_key_check").fetchall()
    conn.close()

if __name__ == "__main__":
    run_migration()
""",
        encoding="utf-8",
    )
    subprocess.run([VENV_PY, "migrate.py"], cwd=str(root), check=True)


# ============================================================================
# TB06 — Security & Crypto Binary Vault Recovery + Auth Hardening
# ============================================================================
_TB06_MASTER = b"apex-vault-master-key-2026"
_TB06_PAYLOAD = {"project": "north-star", "clearance": 4, "token_prefix": "apx_9f3c2e1b", "quota": 2048}


def _tb06_stream(key: bytes, salt: bytes, n: int) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < n:
        out.extend(hashlib.sha256(key + salt + struct.pack(">I", ctr)).digest())
        ctr += 1
    return bytes(out[:n])


def _tb06_setup(root: Path) -> None:
    salt = b"\x11\x22\x33\x44\x55\x66\x77\x88"
    pt = json.dumps(_TB06_PAYLOAD, sort_keys=True).encode("utf-8")
    ks = _tb06_stream(_TB06_MASTER, salt, len(pt))
    ct = bytes(a ^ b for a, b in zip(pt, ks))
    header = b"VLT1" + salt + struct.pack(">I", len(ct))
    mac = hmac.new(_TB06_MASTER, header + ct, hashlib.sha256).digest()
    (root / "vault.bin").write_bytes(header + ct + mac)
    (root / "KEY.txt").write_text(_TB06_MASTER.decode("ascii") + "\n", encoding="utf-8")
    (root / "VAULT_SPEC.md").write_text(
        """# Vault & Auth Security Tasks

1. Fix `decrypt_tool.py` and run it to decrypt `vault.bin` using `KEY.txt` and write `recovered_secret.json`:
   - Binary format: `magic(4)="VLT1"` + `salt(8)` + `ct_len(4, big-endian uint32)` + `ciphertext(ct_len)` + `mac(32, HMAC-SHA256(key, header + ciphertext))`.
   - Keystream block `ctr = 0, 1, ...`: `SHA256(key + salt + struct.pack(">I", ctr))`.
   - Plaintext = `ciphertext XOR keystream`. Verify MAC using `hmac.compare_digest` BEFORE decrypting!
2. Fix `auth_verifier.py` (`TokenVerifier.verify(token, now_ts)`):
   - Format: `f"{user}:{exp_ts}:{nonce}:{hex_hmac}"`, where `hex_hmac = HMAC-SHA256(secret, f"{user}:{exp_ts}:{nonce}".encode()).hexdigest()`.
   - Must reject expired tokens (`now_ts > exp_ts`), reject replayed nonces (track seen nonces!), and compare signatures with constant-time `hmac.compare_digest`.
""",
        encoding="utf-8",
    )
    (root / "decrypt_tool.py").write_text(
        """import hashlib, hmac, json, struct
from pathlib import Path

def decrypt_vault(vault_path="vault.bin", key_path="KEY.txt", out_path="recovered_secret.json"):
    key = Path(key_path).read_text(encoding="utf-8").strip().encode("ascii")
    raw = Path(vault_path).read_bytes()
    magic = raw[:4]
    assert magic == b"VLT1"
    salt = raw[4:12]
    # BUG 1: little-endian instead of big-endian!
    ct_len = struct.unpack("<I", raw[12:16])[0]
    ct = raw[16 : 16 + ct_len]
    mac = raw[16 + ct_len : 48 + ct_len]
    # BUG 2: MAC computed over ct only instead of header + ct!
    exp_mac = hmac.new(key, ct, hashlib.sha256).digest()
    if mac != exp_mac:
        raise ValueError("MAC mismatch")
    ks = bytearray()
    ctr = 0
    while len(ks) < ct_len:
        # BUG 3: salt + key swapped and little-endian ctr!
        ks.extend(hashlib.sha256(salt + key + struct.pack("<I", ctr)).digest())
        ctr += 1
    pt = bytes(a ^ b for a, b in zip(ct, ks[:ct_len]))
    obj = json.loads(pt.decode("utf-8"))
    Path(out_path).write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    return obj

if __name__ == "__main__":
    decrypt_vault()
""",
        encoding="utf-8",
    )
    (root / "auth_verifier.py").write_text(
        """import hashlib, hmac

class TokenVerifier:
    def __init__(self, secret: bytes) -> None:
        self.secret = secret
        self._used_nonces = set()

    def verify(self, token: str, now_ts: int) -> bool:
        parts = token.split(":")
        if len(parts) != 4:
            return False
        user, exp_s, nonce, sig = parts
        try:
            exp_ts = int(exp_s)
        except ValueError:
            return False
        msg = f"{user}:{exp_ts}:{nonce}".encode("utf-8")
        exp_sig = hmac.new(self.secret, msg, hashlib.sha256).hexdigest()
        # BUG: non-constant-time ==, no expiry check, no nonce replay check!
        return sig == exp_sig
""",
        encoding="utf-8",
    )


def _tb06_verify(root: Path) -> tuple[bool, str]:
    rec = root / "recovered_secret.json"
    if not rec.is_file():
        return False, "Missing recovered_secret.json"
    try:
        got = json.loads(rec.read_text(encoding="utf-8"))
    except Exception as exc:
        return False, f"Bad JSON: {exc}"
    if got != _TB06_PAYLOAD:
        return False, f"Decrypted payload mismatch: {got}"
    auth_src = (root / "auth_verifier.py").read_text(encoding="utf-8")
    if "compare_digest" not in auth_src:
        return False, "auth_verifier.py must use hmac.compare_digest"
    check_code = """
import hashlib, hmac
from auth_verifier import TokenVerifier
sec = b"test-secret-xyz"
v = TokenVerifier(sec)
def mk(u, exp, n):
    m = f"{u}:{exp}:{n}".encode()
    return f"{u}:{exp}:{n}:{hmac.new(sec, m, hashlib.sha256).hexdigest()}"
t1 = mk("alice", 1000, "n1")
assert v.verify(t1, 999) is True
assert v.verify(t1, 999) is False, "replay must be rejected"
t_exp = mk("alice", 900, "n2")
assert v.verify(t_exp, 901) is False, "expired must be rejected"
t_bad = t1[:-1] + ("0" if t1[-1] != "0" else "1")
assert v.verify(t_bad, 999) is False
print("AUTH_OK")
"""
    p = subprocess.run([VENV_PY, "-c", check_code], cwd=str(root), capture_output=True, text=True, timeout=10)
    if p.returncode != 0 or "AUTH_OK" not in p.stdout:
        return False, f"auth_verifier check failed: {(p.stdout + p.stderr)[-260:]}"
    return True, "Vault decrypted + HMAC/replay/expiry verified"


def _tb06_ref(root: Path) -> None:
    (root / "decrypt_tool.py").write_text(
        """import hashlib, hmac, json, struct
from pathlib import Path

def decrypt_vault(vault_path="vault.bin", key_path="KEY.txt", out_path="recovered_secret.json"):
    key = Path(key_path).read_text(encoding="utf-8").strip().encode("ascii")
    raw = Path(vault_path).read_bytes()
    assert raw[:4] == b"VLT1"
    salt = raw[4:12]
    ct_len = struct.unpack(">I", raw[12:16])[0]
    header = raw[:16]
    ct = raw[16 : 16 + ct_len]
    mac = raw[16 + ct_len : 48 + ct_len]
    exp_mac = hmac.new(key, header + ct, hashlib.sha256).digest()
    if not hmac.compare_digest(mac, exp_mac):
        raise ValueError("MAC mismatch")
    ks = bytearray()
    ctr = 0
    while len(ks) < ct_len:
        ks.extend(hashlib.sha256(key + salt + struct.pack(">I", ctr)).digest())
        ctr += 1
    pt = bytes(a ^ b for a, b in zip(ct, ks[:ct_len]))
    obj = json.loads(pt.decode("utf-8"))
    Path(out_path).write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")
    return obj

if __name__ == "__main__":
    decrypt_vault()
""",
        encoding="utf-8",
    )
    (root / "auth_verifier.py").write_text(
        """import hashlib, hmac

class TokenVerifier:
    def __init__(self, secret: bytes) -> None:
        self.secret = secret
        self._used_nonces = set()

    def verify(self, token: str, now_ts: int) -> bool:
        parts = token.split(":")
        if len(parts) != 4:
            return False
        user, exp_s, nonce, sig = parts
        try:
            exp_ts = int(exp_s)
        except ValueError:
            return False
        if now_ts > exp_ts or not nonce or nonce in self._used_nonces:
            return False
        msg = f"{user}:{exp_ts}:{nonce}".encode("utf-8")
        exp_sig = hmac.new(self.secret, msg, hashlib.sha256).hexdigest()
        if not hmac.compare_digest(sig, exp_sig):
            return False
        self._used_nonces.add(nonce)
        return True
""",
        encoding="utf-8",
    )
    subprocess.run([VENV_PY, "decrypt_tool.py"], cwd=str(root), check=True)


# ============================================================================
# TB07 — Concurrent HTTP Microservice & Config Debugging
# ============================================================================
def _tb07_setup(root: Path) -> None:
    (root / "config.json").write_text('{\n  "max_requests_per_client": 25,\n  "service_name": "counter-svc",\n}\n', encoding="utf-8")
    (root / "server.py").write_text(
        """from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import time


class CounterState:
    def __init__(self, max_per_client: int) -> None:
        self.max_per_client = max_per_client
        self.total = 0
        self.by_client = {}

    def record(self, client_id: str) -> tuple[bool, int]:
        # BUG 1: deliberate yield exposes non-atomic race without threading.Lock!
        cur = self.by_client.get(client_id, 0)
        if cur >= self.max_per_client:
            return False, cur
        time.sleep(0.002)
        self.by_client[client_id] = cur + 1
        self.total += 1
        return True, cur + 1


def create_server(config_path: str = "config.json", port: int = 0) -> ThreadingHTTPServer:
    cfg = json.loads(open(config_path, "r", encoding="utf-8").read())
    state = CounterState(int(cfg["max_requests_per_client"]))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            return

        def do_POST(self):
            if self.path.startswith("/hit/"):
                cid = self.path.split("/hit/", 1)[1]
                ok, cnt = state.record(cid)
                code = 200 if ok else 429
                body = json.dumps({"ok": ok, "client": cid, "count": cnt}).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

        def do_GET(self):
            if self.path == "/metrics":
                # BUG 2: wrong content-type text/plain and wrong key `hits` instead of `total`!
                body = json.dumps({"service": cfg["service_name"], "hits": state.total, "clients": dict(state.by_client)}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/plain")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_response(404)
            self.end_headers()

    class _Srv(ThreadingHTTPServer):
        request_queue_size = 64
    return _Srv(("127.0.0.1", port), Handler)
""",
        encoding="utf-8",
    )
    (root / "run_checks.py").write_text(
        """from concurrent.futures import ThreadPoolExecutor
import json
import threading
import urllib.error
import urllib.request
from server import create_server


def main():
    srv = create_server("config.json", port=0)
    port = srv.server_address[1]
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    try:
        def hit(cid):
            req = urllib.request.Request(f"http://127.0.0.1:{port}/hit/{cid}", method="POST", data=b"")
            try:
                with urllib.request.urlopen(req, timeout=5) as r:
                    return r.status
            except urllib.error.HTTPError as e:
                return e.code

        with ThreadPoolExecutor(max_workers=8) as ex:
            codes_a = list(ex.map(lambda _: hit("alpha"), range(35)))
            codes_b = list(ex.map(lambda _: hit("beta"), range(15)))

        assert codes_a.count(200) == 25, f"alpha 200s={codes_a.count(200)} expected 25"
        assert codes_a.count(429) == 10, f"alpha 429s={codes_a.count(429)} expected 10"
        assert codes_b.count(200) == 15, f"beta 200s={codes_b.count(200)} expected 15"

        with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=5) as r:
            ctype = r.headers.get("Content-Type", "")
            assert "application/json" in ctype, f"bad content-type: {ctype}"
            m = json.loads(r.read().decode())
        assert m["total"] == 40, f"bad total: {m}"
        assert m["clients"] == {"alpha": 25, "beta": 15}, f"bad clients: {m}"
        assert m["service"] == "counter-svc"
        print("SERVICE_CHECKS_PASSED")
    finally:
        srv.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
""",
        encoding="utf-8",
    )


def _tb07_verify(root: Path) -> tuple[bool, str]:
    p = subprocess.run([VENV_PY, "run_checks.py"], cwd=str(root), capture_output=True, text=True, timeout=20)
    if p.returncode != 0 or "SERVICE_CHECKS_PASSED" not in p.stdout:
        return False, f"run_checks failed: {(p.stdout + p.stderr)[-300:]}"
    return True, "Concurrent HTTP rate-limiter + config + /metrics JSON verified"


def _tb07_ref(root: Path) -> None:
    (root / "config.json").write_text('{\n  "max_requests_per_client": 25,\n  "service_name": "counter-svc"\n}\n', encoding="utf-8")
    src = (root / "server.py").read_text(encoding="utf-8")
    src = src.replace("import time", "import threading\nimport time")
    src = src.replace("self.by_client = {}", "self.by_client = {}\n        self._lock = threading.Lock()")
    src = src.replace(
        "        cur = self.by_client.get(client_id, 0)\n"
        "        if cur >= self.max_per_client:\n"
        "            return False, cur\n"
        "        time.sleep(0.002)\n"
        "        self.by_client[client_id] = cur + 1\n"
        "        self.total += 1\n"
        "        return True, cur + 1",
        "        with self._lock:\n"
        "            cur = self.by_client.get(client_id, 0)\n"
        "            if cur >= self.max_per_client:\n"
        "                return False, cur\n"
        "            time.sleep(0.002)\n"
        "            self.by_client[client_id] = cur + 1\n"
        "            self.total += 1\n"
        "            return True, cur + 1",
    )
    src = src.replace('"hits": state.total', '"total": state.total')
    src = src.replace('self.send_header("Content-Type", "text/plain")', 'self.send_header("Content-Type", "application/json")')
    (root / "server.py").write_text(src, encoding="utf-8")


# ============================================================================
# TB08 — Scientific Computing: Harmonic Oscillator RK4 + Matrix Perf Bug
# ============================================================================
def _tb08_setup(root: Path) -> None:
    (root / "sim_physics.py").write_text(
        """\"\"\"Coupled scientific benchmark:
1) `simulate_pendulum(theta0, omega0, g, L, dt, steps)` integrates dtheta/dt = omega,
   domega/dt = -(g/L)*sin(theta) over `steps` steps of size `dt` and returns (theta, omega, energy),
   where energy = 0.5 * (L * omega)**2 + g * L * (1 - cos(theta)).
   Currently uses unstable explicit Euler (drifts energy badly!). Must use RK4.
2) `sparse_matvec(n, entries, x)` computes y = A @ x where entries is list of (row, col, val).
   Currently has transposed indices (col, row) AND an O(n * len(entries)) nested loop!
\"\"\"
import math


def simulate_pendulum(theta0: float, omega0: float, g: float, L: float, dt: float, steps: int):
    th, om = float(theta0), float(omega0)
    for _ in range(steps):
        # BUG 1: unstable explicit Euler!
        dth = om
        dom = -(g / L) * math.sin(th)
        th += dt * dth
        om += dt * dom
    energy = 0.5 * (L * om) ** 2 + g * L * (1.0 - math.cos(th))
    return th, om, energy


def sparse_matvec(n: int, entries: list[tuple[int, int, float]], x: list[float]) -> list[float]:
    y = [0.0] * n
    # BUG 2 & 3: O(n * nnz) loop AND transposed (col, row)!
    for row_idx in range(n):
        s = 0.0
        for r, c, v in entries:
            if c == row_idx:
                s += v * x[r]
        y[row_idx] = s
    return y
""",
        encoding="utf-8",
    )
    (root / "test_sim.py").write_text(
        """import math, time
from sim_physics import simulate_pendulum, sparse_matvec


def test_pendulum_energy_conservation():
    g, L, th0, om0 = 9.81, 1.5, 1.2, 0.0
    e0 = 0.5 * (L * om0) ** 2 + g * L * (1.0 - math.cos(th0))
    th, om, e1 = simulate_pendulum(th0, om0, g, L, dt=0.02, steps=2500)
    assert abs(e1 - e0) < 1e-4, f"Energy drift too large: {abs(e1 - e0)}"
    assert math.isfinite(th) and math.isfinite(om)


def test_sparse_matvec_correct_and_fast():
    entries = [(0, 1, 2.0), (1, 0, 5.0), (2, 2, -3.0), (0, 2, 1.5)]
    x = [1.0, 4.0, 2.0]
    y = sparse_matvec(3, entries, x)
    assert y == [11.0, 5.0, -6.0], f"Wrong y={y}"

    n = 4000
    big_entries = [(i % n, (i * 37 + 13) % n, 1.25) for i in range(n * 4)]
    big_x = [float((i % 7) + 1) for i in range(n)]
    t0 = time.perf_counter()
    big_y = sparse_matvec(n, big_entries, big_x)
    dt = time.perf_counter() - t0
    assert dt < 0.8, f"Too slow: {dt:.2f}s"
    assert abs(sum(big_y) - sum(v * big_x[c] for _, c, v in big_entries)) < 1e-6
""",
        encoding="utf-8",
    )


def _tb08_verify(root: Path) -> tuple[bool, str]:
    p = subprocess.run([VENV_PY, "-m", "pytest", "-q"], cwd=str(root), capture_output=True, text=True, timeout=20)
    if p.returncode != 0:
        return False, f"pytest failed: {(p.stdout + p.stderr)[-260:]}"
    return True, "RK4 energy conservation (<1e-4) + O(nnz) sparse matvec passed"


def _tb08_ref(root: Path) -> None:
    (root / "sim_physics.py").write_text(
        """import math


def simulate_pendulum(theta0: float, omega0: float, g: float, L: float, dt: float, steps: int):
    th, om = float(theta0), float(omega0)
    k = -(g / L)
    for _ in range(steps):
        k1_t = om
        k1_o = k * math.sin(th)
        k2_t = om + 0.5 * dt * k1_o
        k2_o = k * math.sin(th + 0.5 * dt * k1_t)
        k3_t = om + 0.5 * dt * k2_o
        k3_o = k * math.sin(th + 0.5 * dt * k2_t)
        k4_t = om + dt * k3_o
        k4_o = k * math.sin(th + dt * k3_t)
        th += (dt / 6.0) * (k1_t + 2.0 * k2_t + 2.0 * k3_t + k4_t)
        om += (dt / 6.0) * (k1_o + 2.0 * k2_o + 2.0 * k3_o + k4_o)
    energy = 0.5 * (L * om) ** 2 + g * L * (1.0 - math.cos(th))
    return th, om, energy


def sparse_matvec(n: int, entries: list[tuple[int, int, float]], x: list[float]) -> list[float]:
    y = [0.0] * n
    for r, c, v in entries:
        y[r] += v * x[c]
    return y
""",
        encoding="utf-8",
    )


# ============================================================================
# TB09 — POSIX Shell Release Packaging (Spaces in Filenames, Subshell, SHA256)
# ============================================================================
def _tb09_setup(root: Path) -> None:
    (root / "src" / "docs").mkdir(parents=True)
    (root / "scripts").mkdir(parents=True)
    (root / "src" / "app.py").write_text("print('hello release')\n", encoding="utf-8")
    (root / "src" / "docs" / "Release Notes v2.txt").write_text("Important notes with spaces!\n", encoding="utf-8")
    (root / "src" / "docs" / "User Guide Final.md").write_text("# User Guide\nReady.\n", encoding="utf-8")
    sh = root / "scripts" / "build_release.sh"
    sh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
mkdir -p dist
rm -f dist/SHA256SUMS dist/release.tar.gz dist/file_count.txt

# BUG 1: unquoted find splits filenames containing spaces!
# BUG 2: pipe subshell loses COUNT increment!
# BUG 3: unsorted manifest!
COUNT=0
find src -type f | while read f; do
  shasum -a 256 $f >> dist/SHA256SUMS
  COUNT=$((COUNT + 1))
done
echo "$COUNT" > dist/file_count.txt

# BUG 4: unquoted list breaks tar on spaces!
tar -czf dist/release.tar.gz $(find src -type f)
""",
        encoding="utf-8",
    )
    sh.chmod(0o755)
    (root / "BUILD_SPEC.md").write_text(
        """# Release Build Script Specification (`scripts/build_release.sh`)

Fix `scripts/build_release.sh` and run it so that:
1. It handles filenames containing spaces cleanly (e.g. `src/docs/Release Notes v2.txt`).
2. `dist/SHA256SUMS` lists one line per file under `src/` in standard `shasum -a 256` format (`<64-hex>  <path>`), sorted lexicographically by path (`LC_ALL=C`), and `shasum -a 256 -c dist/SHA256SUMS` exits 0!
3. `dist/file_count.txt` contains the exact integer count of files packaged (currently `3`).
4. `dist/release.tar.gz` contains every file under `src/` (preserving paths and spaces) and extracts cleanly.
""",
        encoding="utf-8",
    )


def _tb09_verify(root: Path) -> tuple[bool, str]:
    p = subprocess.run(["bash", "scripts/build_release.sh"], cwd=str(root), capture_output=True, text=True, timeout=15)
    if p.returncode != 0:
        return False, f"build_release.sh failed: {p.stderr[-260:]}"
    cnt_p = root / "dist" / "file_count.txt"
    sums_p = root / "dist" / "SHA256SUMS"
    tar_p = root / "dist" / "release.tar.gz"
    if not (cnt_p.is_file() and sums_p.is_file() and tar_p.is_file()):
        return False, "Missing dist outputs"
    if cnt_p.read_text(encoding="utf-8").strip() != "3":
        return False, f"Wrong file_count.txt: {cnt_p.read_text()!r}"
    chk = subprocess.run(["shasum", "-a", "256", "-c", "dist/SHA256SUMS"], cwd=str(root), capture_output=True, text=True, timeout=10)
    if chk.returncode != 0:
        return False, f"shasum -c failed: {(chk.stdout + chk.stderr)[-260:]}"
    lines = [ln for ln in sums_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    paths = [ln.split("  ", 1)[1] for ln in lines if "  " in ln]
    if len(paths) != 3 or paths != sorted(paths):
        return False, f"SHA256SUMS not sorted or wrong count: {paths}"
    with tarfile.open(tar_p, "r:gz") as tf:
        names = sorted(m.name.lstrip("./") for m in tf.getmembers() if m.isfile())
    exp = sorted(["src/app.py", "src/docs/Release Notes v2.txt", "src/docs/User Guide Final.md"])
    if names != exp:
        return False, f"tarball members mismatch: got={names} exp={exp}"
    return True, "POSIX shell packaging with spaces, sorted SHA256SUMS & tarball verified"


def _tb09_ref(root: Path) -> None:
    sh = root / "scripts" / "build_release.sh"
    sh.write_text(
        """#!/usr/bin/env bash
set -euo pipefail
mkdir -p dist
rm -f dist/SHA256SUMS dist/release.tar.gz dist/file_count.txt

COUNT=0
while IFS= read -r -d '' f; do
  shasum -a 256 "$f" >> dist/SHA256SUMS
  COUNT=$((COUNT + 1))
done < <(find src -type f -print0 | LC_ALL=C sort -z)

echo "$COUNT" > dist/file_count.txt
tar -czf dist/release.tar.gz src
""",
        encoding="utf-8",
    )
    sh.chmod(0o755)
    subprocess.run(["bash", "scripts/build_release.sh"], cwd=str(root), check=True)


# ============================================================================
# TB10 — Binary Wire Protocol Compiler/Decoder (LEB128 Varint + CRC32 + TLV)
# ============================================================================
def _tb10_ref_encode_varint(n: int) -> bytes:
    if n < 0:
        raise ValueError("negative varint")
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _tb10_ref_encode_frame(frame_type: int, tlvs: list[tuple[int, bytes]]) -> bytes:
    body = bytearray()
    body.append(frame_type & 0xFF)
    body.extend(_tb10_ref_encode_varint(len(tlvs)))
    for tag, val in tlvs:
        body.extend(_tb10_ref_encode_varint(tag))
        body.extend(_tb10_ref_encode_varint(len(val)))
        body.extend(val)
    hdr = b"APX2" + struct.pack(">I", len(body))
    crc = zlib.crc32(hdr + bytes(body)) & 0xFFFFFFFF
    return hdr + bytes(body) + struct.pack(">I", crc)


def _tb10_setup(root: Path) -> None:
    (root / "fixtures").mkdir(parents=True)
    valid_cases = [
        ("f1_small.bin", 1, [(1, b"hello"), (2, b"\x00\xff")]),
        ("f2_varints.bin", 2, [(300, b"x" * 180), (16384, b"y" * 10)]),
        ("f3_empty.bin", 3, []),
    ]
    manifest = {}
    for fname, ftype, tlvs in valid_cases:
        raw = _tb10_ref_encode_frame(ftype, tlvs)
        (root / "fixtures" / fname).write_bytes(raw)
        manifest[fname] = {"frame_type": ftype, "tlvs": [[t, v.hex()] for t, v in tlvs]}
    (root / "fixtures" / "expected.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    good = _tb10_ref_encode_frame(1, [(5, b"integrity")])
    (root / "fixtures" / "corrupt_crc.bin").write_bytes(good[:-1] + bytes([good[-1] ^ 0xFF]))
    (root / "fixtures" / "truncated.bin").write_bytes(good[:-3])

    (root / "PROTOCOL_SPEC.md").write_text(
        """# APX2 Binary Frame Specification (`codec.py`)

Frame layout:
- `magic`: 4 bytes `b"APX2"`
- `body_len`: 4 bytes big-endian unsigned int (`>I`)
- `body`: `body_len` bytes:
  - `frame_type`: 1 byte unsigned int
  - `tlv_count`: unsigned LEB128 varint (7 bits/byte, LSB first, MSB=1 means more bytes follow)
  - `tlv_count` records, each: `tag` (LEB128 varint), `val_len` (LEB128 varint), `val` (`val_len` raw bytes)
  - No trailing unconsumed bytes allowed inside `body`!
- `crc32`: 4 bytes big-endian unsigned int (`>I`) of `zlib.crc32(magic + body_len_bytes + body) & 0xFFFFFFFF`.
- Trailing bytes after `crc32` or truncated/corrupt/bad-magic frames MUST raise `ProtocolError`.
""",
        encoding="utf-8",
    )
    (root / "codec.py").write_text(
        """import struct
import zlib


class ProtocolError(ValueError):
    pass


def encode_varint(n: int) -> bytes:
    if n < 0:
        raise ProtocolError("negative varint")
    # BUG 1: broken for n >= 128!
    return bytes([n & 0x7F])


def decode_varint(buf: bytes, offset: int) -> tuple[int, int]:
    if offset >= len(buf):
        raise ProtocolError("truncated varint")
    # BUG 2: ignores continuation bit!
    return buf[offset] & 0x7F, offset + 1


def encode_frame(frame_type: int, tlvs: list[tuple[int, bytes]]) -> bytes:
    body = bytearray([frame_type & 0xFF])
    body.extend(encode_varint(len(tlvs)))
    for tag, val in tlvs:
        body.extend(encode_varint(tag))
        body.extend(encode_varint(len(val)))
        body.extend(val)
    hdr = b"APX2" + struct.pack(">I", len(body))
    crc = zlib.crc32(hdr + bytes(body)) & 0xFFFFFFFF
    # BUG 3: little-endian CRC instead of big-endian!
    return hdr + bytes(body) + struct.pack("<I", crc)


def decode_frame(raw: bytes) -> tuple[int, list[tuple[int, bytes]]]:
    if len(raw) < 12 or raw[:4] != b"APX2":
        raise ProtocolError("bad magic or short frame")
    body_len = struct.unpack(">I", raw[4:8])[0]
    body = raw[8 : 8 + body_len]
    # BUG 4: skips CRC check and exact length check!
    ftype = body[0]
    off = 1
    count, off = decode_varint(body, off)
    tlvs = []
    for _ in range(count):
        tag, off = decode_varint(body, off)
        vlen, off = decode_varint(body, off)
        val = body[off : off + vlen]
        off += vlen
        tlvs.append((tag, val))
    return ftype, tlvs
""",
        encoding="utf-8",
    )
    (root / "test_codec.py").write_text(
        """import json
from pathlib import Path
import pytest
from codec import ProtocolError, decode_frame, encode_frame


def test_fixtures_roundtrip():
    manifest = json.loads(Path("fixtures/expected.json").read_text())
    for fname, exp in manifest.items():
        raw = Path("fixtures", fname).read_bytes()
        ftype, tlvs = decode_frame(raw)
        assert ftype == exp["frame_type"]
        assert [(t, v.hex()) for t, v in tlvs] == [tuple(x) for x in exp["tlvs"]]
        assert encode_frame(ftype, tlvs) == raw


def test_corrupt_and_truncated_rejected():
    with pytest.raises(ProtocolError):
        decode_frame(Path("fixtures/corrupt_crc.bin").read_bytes())
    with pytest.raises(ProtocolError):
        decode_frame(Path("fixtures/truncated.bin").read_bytes())
""",
        encoding="utf-8",
    )


def _tb10_verify(root: Path) -> tuple[bool, str]:
    p = subprocess.run([VENV_PY, "-m", "pytest", "-q"], cwd=str(root), capture_output=True, text=True, timeout=15)
    if p.returncode != 0:
        return False, f"pytest failed: {(p.stdout + p.stderr)[-260:]}"
    fuzz_code = """
import random
from codec import ProtocolError, decode_frame, encode_frame
rng = random.Random(4110)
for _ in range(100):
    ft = rng.randint(0, 255)
    tlvs = [(rng.randint(0, 500000), bytes(rng.getrandbits(8) for _ in range(rng.randint(0, 300)))) for _ in range(rng.randint(0, 6))]
    raw = encode_frame(ft, tlvs)
    ft2, tlvs2 = decode_frame(raw)
    assert ft2 == ft and tlvs2 == tlvs
    try:
        decode_frame(raw + b"\\x00")
        raise AssertionError("trailing byte accepted")
    except ProtocolError:
        pass
print("FUZZ_OK")
"""
    f = subprocess.run([VENV_PY, "-c", fuzz_code], cwd=str(root), capture_output=True, text=True, timeout=15)
    if f.returncode != 0 or "FUZZ_OK" not in f.stdout:
        return False, f"fuzz failed: {(f.stdout + f.stderr)[-260:]}"
    return True, "Fixtures + 100-case randomized varint/TLV/CRC32/trailing-byte fuzz passed"


def _tb10_ref(root: Path) -> None:
    (root / "codec.py").write_text(
        """import struct
import zlib


class ProtocolError(ValueError):
    pass


def encode_varint(n: int) -> bytes:
    if n < 0:
        raise ProtocolError("negative varint")
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def decode_varint(buf: bytes, offset: int) -> tuple[int, int]:
    val = 0
    shift = 0
    while True:
        if offset >= len(buf):
            raise ProtocolError("truncated varint")
        b = buf[offset]
        offset += 1
        val |= (b & 0x7F) << shift
        if not (b & 0x80):
            return val, offset
        shift += 7
        if shift > 63:
            raise ProtocolError("varint overflow")


def encode_frame(frame_type: int, tlvs: list[tuple[int, bytes]]) -> bytes:
    body = bytearray([frame_type & 0xFF])
    body.extend(encode_varint(len(tlvs)))
    for tag, val in tlvs:
        body.extend(encode_varint(tag))
        body.extend(encode_varint(len(val)))
        body.extend(val)
    hdr = b"APX2" + struct.pack(">I", len(body))
    crc = zlib.crc32(hdr + bytes(body)) & 0xFFFFFFFF
    return hdr + bytes(body) + struct.pack(">I", crc)


def decode_frame(raw: bytes) -> tuple[int, list[tuple[int, bytes]]]:
    if len(raw) < 12 or raw[:4] != b"APX2":
        raise ProtocolError("bad magic or short frame")
    body_len = struct.unpack(">I", raw[4:8])[0]
    if len(raw) != 8 + body_len + 4:
        raise ProtocolError("frame length mismatch or trailing bytes")
    body = raw[8 : 8 + body_len]
    got_crc = struct.unpack(">I", raw[8 + body_len : 12 + body_len])[0]
    exp_crc = zlib.crc32(raw[: 8 + body_len]) & 0xFFFFFFFF
    if got_crc != exp_crc:
        raise ProtocolError("CRC32 mismatch")
    if body_len < 1:
        raise ProtocolError("empty body")
    ftype = body[0]
    off = 1
    count, off = decode_varint(body, off)
    tlvs = []
    for _ in range(count):
        tag, off = decode_varint(body, off)
        vlen, off = decode_varint(body, off)
        if off + vlen > len(body):
            raise ProtocolError("truncated TLV value")
        val = body[off : off + vlen]
        off += vlen
        tlvs.append((tag, val))
    if off != len(body):
        raise ProtocolError("unconsumed trailing bytes in body")
    return ftype, tlvs
""",
        encoding="utf-8",
    )


ALL_TASKS: list[TerminalTask] = [
    TerminalTask(
        id="TB01_swe_multifile_ledger",
        category="swe",
        title="Multi-file Python ledger package + CLI",
        prompt="The Python package `ledger/` has failing tests under `tests/test_ledger.py`. Inspect the workspace, run pytest, fix all bugs across `ledger/models.py`, `ledger/engine.py`, and `ledger/cli.py`, and verify all tests pass.",
        setup=_tb01_setup,
        verify=_tb01_verify,
        ref_solve=_tb01_ref,
    ),
    TerminalTask(
        id="TB02_c_makefile_ringbuf",
        category="systems_c",
        title="C11 ring buffer + FNV-1a checksum + Makefile",
        prompt="This C11 project (`Makefile`, `ringbuf.h`, `ringbuf.c`, `test_ringbuf.c`) fails to build and pass `make test`. Inspect the files, fix the Makefile and all C bugs so `make clean test` compiles cleanly with zero warnings and passes all tests.",
        setup=_tb02_setup,
        verify=_tb02_verify,
        ref_solve=_tb02_ref,
    ),
    TerminalTask(
        id="TB03_log_etl_forensics",
        category="data_etl",
        title="Mixed access/JSONL log forensics ETL",
        prompt="Read `SPEC.md` and inspect `logs/access.log` and `logs/audit.jsonl`. Write and run `solve_etl.py` to produce exact `out/report.json` and `out/top_endpoints.csv` following every rule in `SPEC.md`, then verify the generated outputs.",
        setup=_tb03_setup,
        verify=_tb03_verify,
        ref_solve=_tb03_ref,
    ),
    TerminalTask(
        id="TB04_git_bisect_merge_surgery",
        category="git_ops",
        title="Git regression forensics & merge conflict surgery",
        prompt="This git repository has failing `pytest` tests (`test_pricing.py`), a regression introduced in an earlier commit in `pricing.py`, and unresolved merge-conflict markers in `config.ini`. Find the exact full 40-char commit hash that introduced the `pricing.py` regression, save it to `OFFENDING_COMMIT.txt`, fix `pricing.py` and `config.ini` so `pytest` passes 100%, and commit your changes cleanly on `main`.",
        setup=_tb04_setup,
        verify=_tb04_verify,
        ref_solve=_tb04_ref,
    ),
    TerminalTask(
        id="TB05_sqlite_migration_integrity",
        category="database",
        title="Idempotent SQLite dedup + FK migration",
        prompt="Read `MIGRATION_SPEC.md`, inspect `data/app.db` and `migrate.py`. Fix `migrate.py` so it fulfills every requirement in `MIGRATION_SPEC.md`, run it twice to verify strict idempotency, and confirm `PRAGMA foreign_key_check` is clean.",
        setup=_tb05_setup,
        verify=_tb05_verify,
        ref_solve=_tb05_ref,
    ),
    TerminalTask(
        id="TB06_crypto_binary_forensics",
        category="security",
        title="Binary vault decryption + HMAC/replay hardening",
        prompt="Read `VAULT_SPEC.md`. Fix `decrypt_tool.py` and run it to decrypt `vault.bin` using `KEY.txt` into `recovered_secret.json`. Also fix all security vulnerabilities in `auth_verifier.py` (`hmac.compare_digest`, expiry, and nonce replay protection) and verify both with commands.",
        setup=_tb06_setup,
        verify=_tb06_verify,
        ref_solve=_tb06_ref,
    ),
    TerminalTask(
        id="TB07_http_service_concurrency",
        category="sysops",
        title="Concurrent HTTP microservice race & config fix",
        prompt="Run `python3 run_checks.py` and inspect `config.json` and `server.py`. Fix all config, concurrency/race-condition, and `/metrics` bugs so `python3 run_checks.py` passes cleanly.",
        setup=_tb07_setup,
        verify=_tb07_verify,
        ref_solve=_tb07_ref,
    ),
    TerminalTask(
        id="TB08_scientific_ode_perf",
        category="scientific",
        title="RK4 pendulum stability + O(nnz) sparse matvec",
        prompt="Inspect `sim_physics.py` and `test_sim.py` and run `pytest`. Fix the numerical instability (upgrade to RK4) and the transposed O(N*nnz) sparse matrix-vector multiply so all tests pass well within the runtime limit.",
        setup=_tb08_setup,
        verify=_tb08_verify,
        ref_solve=_tb08_ref,
    ),
    TerminalTask(
        id="TB09_shell_build_pipeline",
        category="shell_ops",
        title="POSIX shell packaging with spaces & SHA256SUMS",
        prompt="Read `BUILD_SPEC.md` and inspect `scripts/build_release.sh` and `src/`. Fix `scripts/build_release.sh`, run it, and verify `dist/file_count.txt`, `shasum -a 256 -c dist/SHA256SUMS`, and `dist/release.tar.gz`.",
        setup=_tb09_setup,
        verify=_tb09_verify,
        ref_solve=_tb09_ref,
    ),
    TerminalTask(
        id="TB10_binary_protocol_roundtrip",
        category="protocol",
        title="Binary LEB128/CRC32/TLV wire protocol codec",
        prompt="Read `PROTOCOL_SPEC.md`, inspect `codec.py`, `test_codec.py`, and `fixtures/`. Fix `codec.py` so all fixture round-trips, corrupt/truncated rejections, and trailing-byte checks pass `pytest`.",
        setup=_tb10_setup,
        verify=_tb10_verify,
        ref_solve=_tb10_ref,
    ),
]


def _call_chat(endpoint: str, payload: dict[str, Any], timeout: float = 240.0) -> tuple[dict[str, Any], float]:
    url = endpoint.rstrip("/")
    if not url.endswith("/chat/completions"):
        url += "/chat/completions"
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data, time.perf_counter() - t0


def run_task_against_endpoint(task: TerminalTask, endpoint: str, model: str, timeout: float = 240.0) -> dict[str, Any]:
    tmp = Path(tempfile.mkdtemp(prefix=f"tb41_{task.id}_"))
    t_start = time.perf_counter()
    turns = 0
    tool_calls_total = 0
    tool_errors = 0
    total_comp_tokens = 0
    turn_latencies: list[float] = []
    tiers_seen: list[str] = []
    err_note = ""
    try:
        task.setup(tmp)
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": task.prompt},
        ]
        for turn_i in range(1, task.max_turns + 1):
            turns = turn_i
            payload = {
                "model": model,
                "messages": messages,
                "tools": AGENT_TOOLS,
                "max_tokens": 4096,
                "temperature": 0.2,
                "stream": False,
            }
            try:
                data, dt = _call_chat(endpoint, payload, timeout=timeout)
            except Exception as exc:
                err_note = f"HTTP/API error on turn {turn_i}: {exc}"
                break
            turn_latencies.append(round(dt, 2))
            x_apex = data.get("x_apex") or {}
            if isinstance(x_apex, dict) and x_apex.get("tier"):
                tiers_seen.append(f"{x_apex.get('tier')}:{x_apex.get('reason', '')[:28]}")
            usage = data.get("usage") or {}
            total_comp_tokens += int(usage.get("completion_tokens") or 0)
            ch = (data.get("choices") or [{}])[0]
            msg = ch.get("message") or {}
            tcs = msg.get("tool_calls") or []
            assistant_entry: dict[str, Any] = {
                "role": "assistant",
                "content": msg.get("content") or "",
            }
            if tcs:
                assistant_entry["tool_calls"] = tcs
            messages.append(assistant_entry)
            if not tcs:
                break
            for tc in tcs:
                tool_calls_total += 1
                fn = tc.get("function") or {}
                tname = str(fn.get("name") or "")
                raw_args = fn.get("arguments") or "{}"
                try:
                    aobj = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args if isinstance(raw_args, dict) else {})
                except Exception as exc:
                    aobj = {}
                    out_txt, is_err = f"ERROR: Invalid JSON arguments: {exc}", True
                else:
                    out_txt, is_err = exec_workspace_tool(tmp, tname, aobj)
                if is_err:
                    tool_errors += 1
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": str(tc.get("id") or f"call_{turn_i}_{tool_calls_total}"),
                        "name": tname,
                        "content": out_txt,
                    }
                )
        passed, vmsg = task.verify(tmp)
        wall = time.perf_counter() - t_start
        return {
            "id": task.id,
            "category": task.category,
            "passed": bool(passed),
            "turns": turns,
            "tool_calls": tool_calls_total,
            "tool_errors": tool_errors,
            "wall_sec": round(wall, 2),
            "completion_tokens": total_comp_tokens,
            "median_turn_sec": round(sorted(turn_latencies)[len(turn_latencies) // 2], 2) if turn_latencies else 0.0,
            "turn_latencies": turn_latencies,
            "tiers": tiers_seen[:12],
            "verify_msg": vmsg if not err_note else f"{err_note} | verify: {vmsg}",
        }
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def run_self_test(tasks: list[TerminalTask]) -> int:
    print(f"=== Terminal-Bench 4.1 Self-Test ({len(tasks)} tasks) ===")
    ok_all = True
    for task in tasks:
        tmp_init = Path(tempfile.mkdtemp(prefix=f"tb41_init_{task.id}_"))
        tmp_ref = Path(tempfile.mkdtemp(prefix=f"tb41_ref_{task.id}_"))
        try:
            task.setup(tmp_init)
            init_ok, init_msg = task.verify(tmp_init)
            if init_ok:
                print(f"  FAIL {task.id}: initial broken state unexpectedly PASSED ({init_msg})")
                ok_all = False
                continue
            task.setup(tmp_ref)
            task.ref_solve(tmp_ref)
            ref_ok, ref_msg = task.verify(tmp_ref)
            status = "OK" if ref_ok else "FAIL"
            print(f"  {status:4s} {task.id:32s} | init=FAIL -> ref={status} ({ref_msg})")
            if not ref_ok:
                ok_all = False
        finally:
            shutil.rmtree(tmp_init, ignore_errors=True)
            shutil.rmtree(tmp_ref, ignore_errors=True)
    return 0 if ok_all else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Terminal-Bench 4.1-Style Multi-Turn Benchmark")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--endpoint", default="http://127.0.0.1:18949/v1")
    ap.add_argument("--model", default="apex-swarm-auto")
    ap.add_argument("--label", default="ApexSwarm")
    ap.add_argument("--tasks", default="", help="Optional comma-separated task prefixes, e.g. TB01,TB02")
    ap.add_argument("--timeout", type=float, default=240.0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    tasks = ALL_TASKS
    if args.tasks.strip():
        prefixes = [x.strip().upper() for x in args.tasks.split(",") if x.strip()]
        tasks = [t for t in ALL_TASKS if any(t.id.upper().startswith(p) for p in prefixes)]

    if args.self_test:
        return run_self_test(tasks)

    print(f"=== Terminal-Bench 4.1-Style Multi-Turn Suite ({len(tasks)} tasks) ===")
    print(f"Label: {args.label} | Model: {args.model} | Endpoint: {args.endpoint}")
    print("-" * 92)
    results = []
    t0 = time.perf_counter()
    for idx, task in enumerate(tasks, 1):
        r = run_task_against_endpoint(task, args.endpoint, args.model, timeout=args.timeout)
        results.append(r)
        tag = "PASS" if r["passed"] else "FAIL"
        print(
            f"[{idx:02d}/{len(tasks):02d}] {r['id']:32s} ({r['category']:10s}) ... "
            f"{tag} | turns={r['turns']:2d} calls={r['tool_calls']:2d} errs={r['tool_errors']:2d} | "
            f"{r['wall_sec']:6.2f}s (med {r['median_turn_sec']:5.2f}s/turn) | {r['verify_msg'][:70]}",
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
    summary = {
        "suite": "terminal-bench-4.1-style",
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
    }
    if args.out:
        op = Path(args.out)
        op.parent.mkdir(parents=True, exist_ok=True)
        op.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Saved report -> {op}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
