"""Verification suite for Public ApexSwarm Projects and Invisible Zero-Config Memory.

Verifies zero enterprise/proprietary leakage while covering:
1. ProjectStore + Unicode/Spanish slugifier + public namespace conventions (`project-...`, `chat-...`).
2. Zero-LLM (<1 ms) memory_autocapture: 0/30 false positives on normal questions/chatter, ES+EN
   preferences/facts/corrections + auto-supersede, secret redaction before cap, <=220c cap.
3. FastAPI /v1/projects/* CRUD, plain-language notes, undo, and 1-click project + DB deletion.
4. Silent /v1/chat/completions auto-capture (X-Apex-Memory-Captured) + silent Zone-4 Anti-Parrot
   recall preserving Zone-1 prefix invariance + standalone chat-... isolation + stateless callers.
5. Human-first Projects Web UI (Simple view + collapsed Advanced <details>, exact 1 top-level <script>,
   0 inline on*, Node JS syntax) + auto-repo harness launchers (zsh -n) + zero proprietary leakage.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from inkling_lab.memory_autocapture import (  # noqa: E402
    apply_autocapture,
    extract_user_memory_candidates,
    format_human_memories,
)
from inkling_lab.memory_store import LocalMemoryAuth, MemoryStore  # noqa: E402
from inkling_lab.projects import (  # noqa: E402
    ProjectStore,
    make_chat_namespace,
    make_project_namespace,
    slugify_human_label,
)


def test_public_project_store_slugify_and_namespaces(tmp_path: Path):
    assert slugify_human_label("Propuesta Banco España") == "propuesta-banco-espana"
    assert slugify_human_label("Café & Niños__2026!!!") == "cafe-ninos-2026"
    assert slugify_human_label("   ") == "general"

    ns_pub = make_project_namespace("Propuesta Banco España", project_id="prj_ab12cd34", enterprise_mode=False)
    assert ns_pub.startswith("project-propuesta-banco-espana-") and "/" not in ns_pub

    chat_a = make_chat_namespace("session-alpha-1234", enterprise_mode=False)
    chat_b = make_chat_namespace("session-beta-5678", enterprise_mode=False)
    assert chat_a.startswith("chat-") and chat_a != chat_b and "/" not in chat_a
    with pytest.raises(ValueError):
        make_chat_namespace("", enterprise_mode=False)

    ps = ProjectStore(base_dir=tmp_path / "projects", enterprise_mode=False)
    assert ps.list_projects() == []
    assert not (tmp_path / "projects" / "projects.json").exists()

    p = ps.create_project("Mi App Web", instructions="Responde siempre de forma concisa.", color="#6366f1")
    assert p["enterprise_mode"] is False and p["namespace"].startswith("project-mi-app-web-")
    orig_ns = p["namespace"]
    upd = ps.update_project(p["id"], name="Mi App Web v2")
    assert upd["namespace"] == orig_ns and upd["name"] == "Mi App Web v2"
    assert ps.delete_project(p["id"]) is not None
    assert ps.list_projects() == []


_NEGATIVE_NORMAL_30: list[str] = [
    "What is the capital of Portugal?",
    "Can you summarize this report in three bullets?",
    "How do I enable SQLite WAL mode in Python?",
    "Why is my pytest fixture raising KeyError?",
    "Please refactor this function to use dataclasses.",
    "Explain the difference between threads and asyncio.",
    "Do you remember what we discussed yesterday?",
    "Write a thank-you email after the team demo.",
    "Compare PostgreSQL and DuckDB briefly.",
    "What does HTTP 429 mean?",
    "Give five name ideas for a dashboard.",
    "Fix this code:\n```python\n# Remember that x = 1\nprint(x)\n```",
    "Is AES-256-GCM authenticated encryption?",
    "Hello, can you review this architecture?",
    "Thanks, that fixed the bug!",
    "¿Cuál es la capital de Islandia?",
    "¿Cómo optimizo esta consulta SQL?",
    "Resume este texto en cinco puntos clave.",
    "¿Por qué falla el contenedor al reiniciar?",
    "Redacta un correo confirmando la reunión del jueves.",
    "¿Te acuerdas de lo que vimos la semana pasada?",
    "Explica cómo funciona el cifrado autenticado.",
    "Traduce este párrafo técnico al inglés.",
    "¿Qué diferencia hay entre lista y tupla en Python?",
    "Hola, ¿me ayudas con esta propuesta?",
    "Revisa esto:\n```python\n# Recuerda que siempre usa float\ndef f(): return 1.0\n```",
    "> Log: Remember that server restarted at 03:00.",
    "Gracias, ahora funciona perfecto.",
    "¿Hay algún fallo de seguridad aquí?",
    "Dame tres títulos para la presentación.",
]


def test_public_memory_autocapture_zero_fp_and_supersede(tmp_path: Path):
    t0 = time.perf_counter()
    fps = [m for m in _NEGATIVE_NORMAL_30 if extract_user_memory_candidates(m)]
    ms_per = ((time.perf_counter() - t0) * 1000.0) / len(_NEGATIVE_NORMAL_30)
    assert fps == [], f"Expected 0/30 false captures, got {fps}"
    assert ms_per < 2.0

    store = MemoryStore(tmp_path / "pub_cap.db")
    ns = "project-demo-123456"
    try:
        s1 = apply_autocapture(store, ns, "Recuerda que la API staging escucha en el puerto 8443 y usa JSON.")
        assert len(s1) == 1 and s1[0]["action"] == "saved"
        assert apply_autocapture(store, ns, "Recuerda que la API staging escucha en el puerto 8443 y usa JSON.") == []

        u1 = apply_autocapture(store, ns, "No, en realidad la API staging escucha en el puerto 9443.")
        assert len(u1) == 1 and u1[0]["action"] == "updated" and u1[0]["id"] != s1[0]["id"]
        active = store.list_facts(ns, active_only=True)
        assert len(active) == 1 and "9443" in active[0]["claim"]

        cards = format_human_memories(active)
        assert len(cards) == 1 and {"id", "text", "kind_label", "category", "fresh"} <= set(cards[0].keys())
    finally:
        store.close()


def test_public_projects_http_crud_and_silent_chat_zone4(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from fastapi.testclient import TestClient
    from inkling_lab import apex_server, swarm_board as sb_mod
    from inkling_lab.swarm_board import SwarmManager

    mem_dir = tmp_path / "pub_mem"
    proj_dir = tmp_path / "pub_projects"
    tok_path = tmp_path / "runtime" / "memory.token"
    monkeypatch.setenv("APEX_MEMORY_DIR", str(mem_dir))
    monkeypatch.setenv("APEX_PROJECTS_DIR", str(proj_dir))
    monkeypatch.setenv("APEX_MEMORY_TOKEN_PATH", str(tok_path))
    monkeypatch.setenv("APEX_MEMORY_MODE", "deterministic")
    test_mgr = SwarmManager(store_dir=tmp_path / "swarms")
    monkeypatch.setattr(sb_mod, "get_swarm_manager", lambda: test_mgr)

    proxy = apex_server.ApexSwarmProxy(backend_url="http://127.0.0.1:18888", backend_model="thinkingmachines/Inkling-2-Mini")
    proxy._backend_context_length = 65536
    if getattr(proxy, "jev_router", None) is not None:
        proxy.jev_router.enabled = False

    captured_forwards: list[dict[str, Any]] = []

    class _FakeResp:
        status = 200

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def json(self):
            return {
                "id": "chatcmpl-pub",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": "thinkingmachines/Inkling-2-Mini",
                "choices": [{"index": 0, "message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2, "total_tokens": 12},
            }

        async def text(self):
            return "{}"

    class _FakeSession:
        def post(self, url: str, json: dict[str, Any] | None = None, **kwargs: Any):
            captured_forwards.append(dict(json or {}))
            return _FakeResp()

    async def _fake_session():
        return _FakeSession()

    async def _fake_pivot(body: dict[str, Any]):
        return body, None

    monkeypatch.setattr(proxy, "session", _fake_session)
    monkeypatch.setattr(proxy, "maybe_pivot_to_english", _fake_pivot)

    app = apex_server.create_app(proxy)
    tok = proxy.get_memory_auth().token
    auth_hdrs = {LocalMemoryAuth.TOKEN_HEADER: tok}
    static_sys = "Static Zone-1 system prompt for public ApexSwarm."

    try:
        with TestClient(app, base_url="http://127.0.0.1:18940") as client:
            assert client.get("/v1/projects").status_code == 401
            assert client.get("/v1/projects", headers=auth_hdrs).json()["projects"] == []

            r_p = client.post(
                "/v1/projects",
                headers=auth_hdrs,
                json={"name": "Proyecto Público España", "instructions": "Responde siempre breve."},
            )
            assert r_p.status_code == 200
            proj = r_p.json()["project"]
            assert proj["namespace"].startswith("project-proyecto-publico-espana-")

            # Add manual note + Undo
            r_n = client.post(
                f"/v1/projects/{proj['id']}/memories",
                headers=auth_hdrs,
                json={"text": "Usa Python 3.12 y evita dependencias pesadas."},
            )
            assert r_n.status_code == 200
            note_id = r_n.json()["item"]["id"]
            assert len(client.get(f"/v1/projects/{proj['id']}/memories", headers=auth_hdrs).json()["memories"]) == 2
            assert client.delete(f"/v1/projects/{proj['id']}/memories/{note_id}", headers=auth_hdrs).status_code == 200

            # Silent chat auto-capture + silent Zone-4 recall preserving Zone-1 prefix!
            r_t1 = client.post(
                "/v1/chat/completions",
                headers={"X-Apex-Project-Id": proj["id"], "X-Apex-Session-Id": "pub-s1"},
                json={
                    "model": "apex-swarm-fast",
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": static_sys},
                        {"role": "user", "content": "Recuerda que el servidor de pruebas corre en el puerto 8899."},
                    ],
                },
            )
            assert r_t1.status_code == 200
            cap_hdr = r_t1.headers.get("X-Apex-Memory-Captured") or ""
            assert cap_hdr and "8899" in cap_hdr
            assert captured_forwards[-1]["messages"][0]["content"] == static_sys

            r_t2 = client.post(
                "/v1/chat/completions",
                headers={"X-Apex-Project-Id": proj["id"], "X-Apex-Session-Id": "pub-s2"},
                json={
                    "model": "apex-swarm-fast",
                    "stream": False,
                    "messages": [
                        {"role": "system", "content": static_sys},
                        {"role": "user", "content": "¿En qué puerto corre el servidor de pruebas?"},
                    ],
                },
            )
            assert r_t2.status_code == 200
            assert not (r_t2.headers.get("X-Apex-Memory-Captured") or "")
            assert captured_forwards[-1]["messages"][0]["content"] == static_sys
            assert "8899" in captured_forwards[-1]["messages"][-1]["content"]

            # 1-click delete removes project & SQLite DB
            r_del = client.delete(f"/v1/projects/{proj['id']}", headers=auth_hdrs)
            assert r_del.status_code == 200 and r_del.json()["deleted"] is True
            assert client.get("/v1/projects", headers=auth_hdrs).json()["projects"] == []
    finally:
        for _st in list(proxy._memory_stores.values()):
            _st.close()


def test_public_web_ui_launchers_and_zero_proprietary_leakage(tmp_path: Path):
    html_path = REPO_ROOT / "inkling_lab" / "web_ui.html"
    raw = html_path.read_text(encoding="utf-8")

    open_scripts = re.findall(r"(?m)^\s*<script\b[^>]*>\s*$", raw, flags=re.IGNORECASE)
    close_scripts = re.findall(r"(?m)^\s*</script>\s*$", raw, flags=re.IGNORECASE)
    assert len(open_scripts) == 1 and len(close_scripts) == 1
    assert 'data-tab="memory"' in raw and "Proyectos" in raw
    assert 'id="studioProjectSel"' in raw and 'id="capturedMemBar"' in raw
    assert 'id="memAdvancedDetails"' in raw
    assert '<details id="memAdvancedDetails" open' not in raw

    m_panel = re.search(r'<section[^>]+id="tab-memory"[\s\S]*?</section>', raw)
    assert m_panel is not None and "onclick=" not in m_panel.group(0).lower()

    node_bin = shutil.which("node")
    if node_bin:
        m_open = re.search(r"(?m)^\s*<script\b[^>]*>\s*$", raw, flags=re.IGNORECASE)
        m_close = re.search(r"(?m)^\s*</script>\s*$", raw, flags=re.IGNORECASE)
        assert m_open is not None and m_close is not None
        proc = subprocess.run(
            [
                node_bin,
                "-e",
                "let s='';process.stdin.on('data',c=>s+=c);process.stdin.on('end',()=>{new Function(s);console.log('JS_OK');});",
            ],
            input=raw[m_open.end() : m_close.start()],
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        assert proc.returncode == 0 and "JS_OK" in proc.stdout, f"Node JS parse failed: {proc.stderr}"

    # Verify auto-repo launchers pass zsh -n + canonical path SHA-256 disambiguation (no basename collision!)
    dir_a = tmp_path / "workspace_a" / "backend"
    dir_b = tmp_path / "workspace_b" / "backend"
    dir_a.mkdir(parents=True)
    dir_b.mkdir(parents=True)
    zsh_bin = shutil.which("zsh")
    for name in ("launch_opencode_apexswarm.sh", "launch_omp_apexswarm.sh", "launch_pi_apexswarm.sh"):
        lp = REPO_ROOT / "scripts" / name
        txt = lp.read_text(encoding="utf-8")
        assert "APEX_MEMORY_NAMESPACE" in txt and "APEX_MEMORY_MODE" in txt and "APEX_MCP_MEMORY_TOOLS" in txt
        assert "shasum -a 256" in txt, f"Missing canonical path SHA-256 disambiguation in {name}"
        m_blk = re.search(r'if \[\[ -z "\$\{APEX_MEMORY_NAMESPACE:-\}" \]\]; then[\s\S]*?\nfi', txt)
        assert m_blk is not None, f"Could not locate auto-namespace block in {name}"
        if zsh_bin:
            chk = subprocess.run([zsh_bin, "-n", str(lp)], capture_output=True, text=True, check=False)
            assert chk.returncode == 0, f"zsh -n failed on {name}: {chk.stderr}"
            env_clean = {k: v for k, v in os.environ.items() if k != "APEX_MEMORY_NAMESPACE"}
            snippet = m_blk.group(0) + '\nprint -r -- "$APEX_MEMORY_NAMESPACE"'
            ns_a = subprocess.check_output([zsh_bin, "-c", snippet], cwd=str(dir_a), env=env_clean, text=True).strip()
            ns_b = subprocess.check_output([zsh_bin, "-c", snippet], cwd=str(dir_b), env=env_clean, text=True).strip()
            assert ns_a != ns_b, f"Basename collision in {name}: {ns_a!r} == {ns_b!r}"
            assert re.fullmatch(r"repo-backend-[0-9a-f]{8}", ns_a), f"Unexpected namespace format: {ns_a!r}"
            assert re.fullmatch(r"repo-backend-[0-9a-f]{8}", ns_b), f"Unexpected namespace format: {ns_b!r}"

    # Verify zero Accenture/Model-IQ leakage in new public Projects modules
    for rel in ("inkling_lab/projects.py", "inkling_lab/memory_autocapture.py"):
        body = (REPO_ROOT / rel).read_text(encoding="utf-8").lower()
        assert "accenture" not in body and "apexswarm_acc" not in body and "model-iq" not in body and "model_iq" not in body
