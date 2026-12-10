"""Persistent Swarm Board, Roster, Work Groups, Timeline & Git Worktree Engine for ApexSwarm.

Single source of truth shared between:
- ApexSwarm Control.app (SwiftUI `SwarmCoordinator` via REST + SSE `/v1/swarm/*`)
- Per-agent MCP servers (`inkling_lab.swarm_mcp_server` via localhost HTTP `/v1/swarm/*`)
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import Any

from inkling_lab.blackboard import WorkingBlackboard

_VALID_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,23}$")
_MENTION_RE = re.compile(r"@([a-zA-Z0-9][a-zA-Z0-9_-]{0,23})")
_ALLOWED_MODELS = {"apex-swarm-auto", "apex-swarm-max", "apex-swarm-fast"}
_ALLOWED_WORKSPACES = {"inherit", "share"}
_ALLOWED_GROUP_STATUSES = {"pending", "in_progress", "verified", "blocked", "done"}


def _now_iso() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def _default_store_dir() -> Path:
    env = os.environ.get("APEX_SWARM_STORE_DIR", "").strip()
    if env:
        return Path(env).expanduser()
    app_sup = os.environ.get("APEX_ACC_APP_SUPPORT_OVERRIDE", "").strip()
    if app_sup:
        return Path(app_sup).expanduser() / "swarms"
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        return base / "ApexSwarm" / "swarms"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ApexSwarm" / "swarms"
    return Path.home() / ".local" / "share" / "ApexSwarm" / "swarms"


def _git_bin() -> str:
    return shutil.which("git") or "git"


def _run_git(cwd: Path, args: list[str], timeout: float = 20.0) -> tuple[int, str, str]:
    proc = subprocess.run(
        [_git_bin(), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return proc.returncode, proc.stdout.strip(), proc.stderr.strip()


def _ensure_git_repo(ws: Path) -> str:
    """Ensure workspace is an initialized git repo with at least one commit so worktrees work cleanly."""
    ws.mkdir(parents=True, exist_ok=True)
    newly_initialized = not (ws / ".git").exists()
    if newly_initialized:
        _run_git(ws, ["init", "-q", "-b", "main"])
    # Preserve existing user git identity; only configure local fallback when unset.
    rc_un, cur_un, _ = _run_git(ws, ["config", "--get", "user.name"])
    if rc_un != 0 or not cur_un.strip():
        _run_git(ws, ["config", "user.name", "ApexSwarm"])
    rc_em, cur_em, _ = _run_git(ws, ["config", "--get", "user.email"])
    if rc_em != 0 or not cur_em.strip():
        _run_git(ws, ["config", "user.email", "swarm@apexswarm.local"])
    rc, branch, _ = _run_git(ws, ["rev-parse", "--abbrev-ref", "HEAD"])
    if rc != 0 or not branch or branch == "HEAD":
        # No initial commit yet — create a tiny anchor commit
        gi = ws / ".gitignore"
        if not gi.exists():
            gi.write_text(".swarm_worktrees/\n.swarm_briefs/\n.swarm_snaps/\nAGENTS.md\n.DS_Store\n", encoding="utf-8")
        else:
            txt = gi.read_text(encoding="utf-8", errors="ignore")
            missing = [p for p in (".swarm_worktrees/", ".swarm_briefs/", ".swarm_snaps/", "AGENTS.md") if p not in txt]
            if missing:
                gi.write_text(txt.rstrip() + "\n" + "\n".join(missing) + "\n", encoding="utf-8")
        _run_git(ws, ["add", ".gitignore"])
        _run_git(ws, ["commit", "-q", "--allow-empty", "-m", "swarm: initial workspace anchor"])
        rc, branch, _ = _run_git(ws, ["rev-parse", "--abbrev-ref", "HEAD"])
    else:
        # For existing user repos, record swarm dirs in .git/info/exclude without polluting tracked files/commits
        excl = ws / ".git" / "info" / "exclude"
        if excl.parent.is_dir():
            txt = excl.read_text(encoding="utf-8", errors="ignore") if excl.exists() else ""
            missing = [p for p in (".swarm_worktrees/", ".swarm_briefs/", ".swarm_snaps/", "AGENTS.md") if p not in txt]
            if missing:
                excl.write_text((txt.rstrip() + "\n" if txt.strip() else "") + "\n".join(missing) + "\n", encoding="utf-8")
    return branch if branch and branch != "HEAD" else "main"


def _parse_mentions(text: str, roster_names: set[str], explicit_to: str = "") -> list[str]:
    found: list[str] = []
    if explicit_to:
        for tok in re.split(r"[,\s]+", explicit_to.strip()):
            clean = tok.lstrip("@").strip().lower()
            if clean and clean not in found:
                if clean == "all" or clean in roster_names:
                    found.append(clean)
    for m in _MENTION_RE.finditer(text or ""):
        clean = m.group(1).lower()
        if clean not in found and (clean == "all" or clean in roster_names):
            found.append(clean)
    return found


class SwarmManager:
    """In-memory + disk-backed Swarm coordinator state & SSE hub."""

    def __init__(self, store_dir: Path | None = None) -> None:
        self.store_dir = store_dir or _default_store_dir()
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._swarms: dict[str, dict[str, Any]] = {}
        self._blackboards: dict[str, WorkingBlackboard] = {}
        self._subscribers: dict[str, list[tuple[asyncio.AbstractEventLoop | None, asyncio.Queue[dict[str, Any]]]]] = {}
        self._load_existing()

    def _swarm_state_path(self, swarm_id: str) -> Path:
        return self.store_dir / swarm_id / "state.json"

    def _load_existing(self) -> None:
        if not self.store_dir.is_dir():
            return
        with self._lock:
            for d in sorted(self.store_dir.iterdir()):
                sf = d / "state.json"
                if d.is_dir() and sf.is_file():
                    try:
                        data = json.loads(sf.read_text(encoding="utf-8"))
                        if isinstance(data, dict) and data.get("id"):
                            # Any members left 'working' across server restart become 'stopped'
                            for m in data.get("members") or []:
                                if m.get("state") == "working":
                                    m["state"] = "stopped"
                            if data.get("status") == "running":
                                data["status"] = "stopped"
                            raw_bb = data.get("blackboard")
                            bb = (
                                WorkingBlackboard.from_snapshot(raw_bb)
                                if isinstance(raw_bb, dict)
                                else WorkingBlackboard()
                            )
                            self._swarms[data["id"]] = data
                            self._blackboards[data["id"]] = bb
                    except Exception:
                        continue

    def _save(self, swarm_id: str) -> None:
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                return
            s["updated_at"] = _now_iso()
            p = self._swarm_state_path(swarm_id)
            p.parent.mkdir(parents=True, exist_ok=True)
            serialized = json.dumps(s, indent=2, ensure_ascii=False)
            tmp = p.with_name(f"state.{os.getpid()}.{uuid.uuid4().hex}.tmp")
            tmp.write_text(serialized, encoding="utf-8")
            os.replace(tmp, p)

    @staticmethod
    def _safe_put_nowait(q: asyncio.Queue[dict[str, Any]], ev: dict[str, Any]) -> None:
        try:
            q.put_nowait(ev)
        except asyncio.QueueFull:
            pass

    def _emit(self, swarm_id: str, event_type: str, payload: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers.get(swarm_id) or [])
        ev = {
            "type": event_type,
            "swarm_id": swarm_id,
            "ts": _now_iso(),
            "payload": payload,
        }
        try:
            current_loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            current_loop = None
        for loop, q in subs:
            if loop is not None and not loop.is_closed():
                if current_loop is loop:
                    self._safe_put_nowait(q, ev)
                else:
                    try:
                        loop.call_soon_threadsafe(self._safe_put_nowait, q, ev)
                    except RuntimeError:
                        pass
            else:
                self._safe_put_nowait(q, ev)

    def subscribe(self, swarm_id: str) -> asyncio.Queue[dict[str, Any]]:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=512)
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        with self._lock:
            self._subscribers.setdefault(swarm_id, []).append((loop, q))
        return q

    def unsubscribe(self, swarm_id: str, q: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            lst = self._subscribers.get(swarm_id)
            if lst:
                self._subscribers[swarm_id] = [pair for pair in lst if pair[1] is not q]

    def list_swarms(self) -> list[dict[str, Any]]:
        with self._lock:
            rows = sorted(self._swarms.values(), key=lambda x: x.get("updated_at") or "", reverse=True)
            return [
                {
                    "id": s["id"],
                    "title": s["title"],
                    "goal": s["goal"],
                    "status": s["status"],
                    "backend": s["backend"],
                    "workspace_path": s["workspace_path"],
                    "member_count": len(s.get("members") or []),
                    "working_count": sum(1 for m in (s.get("members") or []) if m.get("state") == "working"),
                    "post_count": len(s.get("posts") or []),
                    "created_at": s["created_at"],
                    "updated_at": s["updated_at"],
                }
                for s in rows
            ]

    def get_swarm(self, swarm_id: str) -> dict[str, Any] | None:
        with self._lock:
            return self._swarms.get(swarm_id)

    def create_swarm(
        self,
        *,
        goal: str,
        title: str = "",
        workspace_path: str = "",
        backend: str = "omp",
        coordinator_model: str = "apex-swarm-max",
        default_worker_model: str = "apex-swarm-auto",
        max_workers: int = 6,
    ) -> dict[str, Any]:
        swarm_id = uuid.uuid4().hex[:12]
        if workspace_path:
            ws = Path(workspace_path).expanduser().resolve()
        else:
            ws = (self.store_dir / swarm_id / "workspace").resolve()
        base_branch = _ensure_git_repo(ws)

        c_model = coordinator_model if coordinator_model in _ALLOWED_MODELS else "apex-swarm-max"
        w_model = default_worker_model if default_worker_model in _ALLOWED_MODELS else "apex-swarm-auto"
        clean_title = title.strip() or (goal.strip()[:56] + ("…" if len(goal.strip()) > 56 else ""))
        now = _now_iso()

        coord_member = {
            "name": "coordinator",
            "role": "Coordinador del Swarm",
            "model": c_model,
            "workspace_mode": "inherit",
            "workspace_path": str(ws),
            "branch": base_branch,
            "state": "waiting",
            "added_by": "user",
            "brief": goal,
            "active_tool": "",
            "tokens": 0,
            "wall_sec": 0.0,
            "merged": False,
            "created_at": now,
            "updated_at": now,
        }
        initial_post = {
            "id": uuid.uuid4().hex[:10],
            "author": "user",
            "mentions": ["coordinator"],
            "content": f"@coordinator {goal}",
            "kind": "goal",
            "ts": now,
        }
        bb = WorkingBlackboard()
        swarm = {
            "id": swarm_id,
            "title": clean_title,
            "goal": goal,
            "status": "running",
            "backend": backend if backend in ("omp", "opencode") else "omp",
            "workspace_path": str(ws),
            "base_branch": base_branch,
            "default_worker_model": w_model,
            "max_workers": max(1, min(12, int(max_workers))),
            "members": [coord_member],
            "posts": [initial_post],
            "groups": [],
            "timeline": [],
            "blackboard": bb.snapshot(),
            "created_at": now,
            "updated_at": now,
        }
        with self._lock:
            self._swarms[swarm_id] = swarm
            self._blackboards[swarm_id] = bb
            self._save(swarm_id)
        self._emit(swarm_id, "snapshot", swarm)
        return swarm

    def update_overview(self, swarm_id: str, *, title: str | None = None, goal: str | None = None) -> dict[str, Any]:
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            if title is not None and title.strip():
                s["title"] = title.strip()[:120]
            if goal is not None and goal.strip():
                s["goal"] = goal.strip()
            self._save(swarm_id)
            payload = {"title": s["title"], "goal": s["goal"]}
        self._emit(swarm_id, "overview_updated", payload)
        return payload

    def upsert_group(
        self,
        swarm_id: str,
        *,
        group_id: str,
        title: str,
        status: str = "pending",
        owner: str = "",
        progress: float | None = None,
        summary: str = "",
    ) -> dict[str, Any]:
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            gid = re.sub(r"[^a-zA-Z0-9_-]", "-", group_id.strip())[:40] or uuid.uuid4().hex[:8]
            st = status.strip().lower()
            if st not in _ALLOWED_GROUP_STATUSES:
                st = "in_progress"
            now = _now_iso()
            groups: list[dict[str, Any]] = s.setdefault("groups", [])
            existing = next((g for g in groups if g["id"] == gid), None)
            if existing:
                if title.strip():
                    existing["title"] = title.strip()[:100]
                existing["status"] = st
                if owner:
                    existing["owner"] = owner.lstrip("@").strip().lower()
                if progress is not None:
                    existing["progress"] = round(max(0.0, min(1.0, float(progress))), 3)
                elif st in ("done", "verified"):
                    existing["progress"] = 1.0
                if summary:
                    existing["summary"] = summary.strip()[:600]
                existing["updated_at"] = now
                grp = existing
            else:
                prog = 1.0 if st in ("done", "verified") else (0.0 if st == "pending" else 0.25)
                if progress is not None:
                    prog = round(max(0.0, min(1.0, float(progress))), 3)
                grp = {
                    "id": gid,
                    "title": title.strip()[:100] or gid,
                    "status": st,
                    "owner": owner.lstrip("@").strip().lower(),
                    "progress": prog,
                    "summary": summary.strip()[:600],
                    "updated_at": now,
                }
                groups.append(grp)
            self._save(swarm_id)
        self._emit(swarm_id, "group_updated", grp)
        return grp

    def capacity_snapshot(self, swarm_id: str) -> dict[str, Any]:
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            members = s.get("members") or []
            max_w = int(s.get("max_workers") or 6)
            active_workers = sum(1 for m in members if m["name"] != "coordinator" and m["state"] not in ("killed", "done"))
            live_names = {m["name"] for m in members if m["state"] != "killed"}
            unspawned_owners: list[dict[str, str]] = []
            for g in (s.get("groups") or []):
                st = str(g.get("status") or "").lower()
                if st in ("done", "verified"):
                    continue
                owner = str(g.get("owner") or "").lstrip("@").strip().lower()
                if owner and owner != "coordinator" and owner not in live_names:
                    unspawned_owners.append({"group_id": str(g.get("id") or ""), "owner": owner})
            return {
                "active_workers": active_workers,
                "max_workers": max_w,
                "free_worker_slots": max(0, max_w - active_workers),
                "unspawned_group_owners": unspawned_owners,
            }

    def add_workers(
        self,
        swarm_id: str,
        *,
        name: str,
        role: str,
        brief: str,
        added_by: str = "coordinator",
        model: str = "",
        workspace_mode: str = "inherit",
        n: int = 1,
        tasks: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        events_to_emit: list[tuple[dict[str, Any], dict[str, Any]]] = []
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            base_name = name.strip().lower()
            if not _VALID_NAME_RE.match(base_name) or base_name in ("all", "user", "coordinator") or base_name.startswith("coordinator-"):
                raise ValueError(f"Invalid worker name '{name}': must match ^[a-z0-9][a-z0-9_-]{{0,23}}$ and not be reserved.")

            ws_mode = workspace_mode.strip().lower()
            if ws_mode not in _ALLOWED_WORKSPACES:
                ws_mode = "inherit"

            chosen_model = model.strip() if model and model.strip() in _ALLOWED_MODELS else s["default_worker_model"]
            existing_names = {m["name"] for m in s["members"]}
            active_workers = sum(1 for m in s["members"] if m["name"] != "coordinator" and m["state"] not in ("killed", "done"))

            slice_specs: list[tuple[str, str]] = []
            if tasks and len(tasks) > 0:
                for idx, target in enumerate(tasks, 1):
                    wname = f"{base_name}-{idx}"
                    wbrief = f"{brief.strip()}\n\n[Assigned slice #{idx}]: {target.strip()}"
                    slice_specs.append((wname, wbrief))
            elif int(n) > 1:
                for idx in range(1, int(n) + 1):
                    wname = f"{base_name}-{idx}"
                    slice_specs.append((wname, brief.strip()))
            else:
                slice_specs.append((base_name, brief.strip()))

            max_w = int(s.get("max_workers") or 6)
            if active_workers + len(slice_specs) > max_w:
                raise ValueError(f"Worker limit exceeded ({active_workers} active + {len(slice_specs)} requested > max_workers={max_w}). Kill finished workers first.")

            for wname, _ in slice_specs:
                if not _VALID_NAME_RE.match(wname):
                    raise ValueError(f"Generated worker name '{wname}' exceeds 24 chars or has invalid characters.")
                if wname in existing_names:
                    existing_m = next((m for m in s["members"] if m["name"] == wname), None)
                    if existing_m and existing_m.get("state") == "killed":
                        raise ValueError(
                            f"Worker '{wname}' was previously killed; spawn a new instance with a fresh name such as '{wname}-2'."
                        )
                    raise ValueError(f"Worker '{wname}' already exists in this swarm.")

            root_ws = Path(s["workspace_path"])
            base_branch = s.get("base_branch") or "main"
            created: list[dict[str, Any]] = []
            now = _now_iso()

            for wname, wbrief in slice_specs:
                worker_ws_mode = ws_mode
                w_ws = root_ws
                w_branch = base_branch
                if worker_ws_mode == "share":
                    wt_parent = root_ws / ".swarm_worktrees"
                    wt_parent.mkdir(parents=True, exist_ok=True)
                    w_ws = wt_parent / wname
                    w_branch = f"swarm/{swarm_id[:6]}/{wname}"
                    if w_ws.exists():
                        _run_git(root_ws, ["worktree", "remove", "--force", str(w_ws)])
                        shutil.rmtree(w_ws, ignore_errors=True)
                    _run_git(root_ws, ["branch", "-D", w_branch])
                    rc, _, err = _run_git(root_ws, ["worktree", "add", "-b", w_branch, str(w_ws), base_branch])
                    if rc != 0:
                        # Fallback cleanly to inherit for this worker only
                        worker_ws_mode = "inherit"
                        w_ws = root_ws
                        w_branch = base_branch
                    else:
                        root_briefs = root_ws / ".swarm_briefs"
                        if root_briefs.is_dir():
                            try:
                                shutil.copytree(root_briefs, w_ws / ".swarm_briefs", dirs_exist_ok=True)
                            except OSError:
                                pass

                member = {
                    "name": wname,
                    "role": role.strip()[:80] or "Worker",
                    "model": chosen_model,
                    "workspace_mode": worker_ws_mode,
                    "workspace_path": str(w_ws),
                    "branch": w_branch,
                    "state": "waiting",
                    "added_by": added_by.lstrip("@").strip().lower() or "coordinator",
                    "brief": wbrief,
                    "active_tool": "",
                    "tokens": 0,
                    "wall_sec": 0.0,
                    "merged": False,
                    "created_at": now,
                    "updated_at": now,
                }
                s["members"].append(member)
                post = {
                    "id": uuid.uuid4().hex[:10],
                    "author": member["added_by"],
                    "mentions": [wname],
                    "content": f"@{wname} [{member['role']}] {wbrief}",
                    "kind": "brief",
                    "ts": now,
                }
                s["posts"].append(post)
                created.append(member)
                events_to_emit.append((member, post))

            self._save(swarm_id)
        for member, post in events_to_emit:
            self._emit(swarm_id, "member_added", {"member": member, "post": post})
        return created

    def add_post(
        self,
        swarm_id: str,
        *,
        author: str,
        content: str,
        to: str = "",
        kind: str = "message",
    ) -> dict[str, Any]:
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            roster = {m["name"] for m in s["members"] if m["state"] != "killed"}
            clean_author = author.lstrip("@").strip().lower() or "user"
            mentions = _parse_mentions(content, roster, explicit_to=to)
            txt = content.strip()
            if to and not any(f"@{m}" in txt.lower() for m in mentions):
                prefix = " ".join(f"@{m}" for m in mentions)
                if prefix:
                    txt = f"{prefix} {txt}"
            post = {
                "id": uuid.uuid4().hex[:10],
                "author": clean_author,
                "mentions": mentions,
                "content": txt,
                "kind": kind,
                "ts": _now_iso(),
            }
            s["posts"].append(post)
            self._save(swarm_id)
        self._emit(swarm_id, "board_post", post)
        return post

    def update_member_state(
        self,
        swarm_id: str,
        name: str,
        *,
        state: str | None = None,
        active_tool: str | None = None,
        tokens: int | None = None,
        wall_sec: float | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            clean = name.lstrip("@").strip().lower()
            m = next((x for x in s["members"] if x["name"] == clean), None)
            if not m:
                raise KeyError(f"Unknown member: {clean}")
            if m.get("state") == "killed":
                return m
            if state == "working" and s.get("status") != "running":
                state = None
            if state is not None:
                m["state"] = state
            if active_tool is not None:
                m["active_tool"] = active_tool[:120]
            if tokens is not None:
                m["tokens"] = int(tokens)
            if wall_sec is not None:
                m["wall_sec"] = round(float(wall_sec), 1)
            m["updated_at"] = _now_iso()
            self._save(swarm_id)
        self._emit(swarm_id, "member_updated", m)
        return m

    def switch_member_model(self, swarm_id: str, name: str, model: str, reason: str = "") -> dict[str, Any]:
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            clean = name.lstrip("@").strip().lower()
            m = next((x for x in s["members"] if x["name"] == clean), None)
            if not m:
                raise KeyError(f"Unknown member: {clean}")
            if model not in _ALLOWED_MODELS:
                raise ValueError(f"Unsupported model '{model}'. Allowed: {sorted(_ALLOWED_MODELS)}")
            old_model = m["model"]
            m["model"] = model
            m["updated_at"] = _now_iso()
            post = {
                "id": uuid.uuid4().hex[:10],
                "author": "system",
                "mentions": [clean],
                "content": f"@{clean} modelo cambiado: `{old_model}` → `{model}`" + (f" ({reason})" if reason else ""),
                "kind": "system",
                "ts": _now_iso(),
            }
            s["posts"].append(post)
            self._save(swarm_id)
        self._emit(swarm_id, "member_model_changed", {"member": m, "post": post})
        return m

    def merge_worker_worktree(self, swarm_id: str, name: str) -> dict[str, Any]:
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            clean = name.lstrip("@").strip().lower()
            m = next((x for x in s["members"] if x["name"] == clean), None)
            if not m:
                raise KeyError(f"Unknown member: {clean}")
            if m.get("workspace_mode") != "share":
                return {"ok": True, "merged": False, "note": f"Worker '{clean}' uses shared workspace (inherit); files are already in place."}
            root_ws = Path(s["workspace_path"])
            wt = Path(m["workspace_path"])
            branch = m["branch"]
            if not wt.is_dir():
                return {"ok": False, "merged": False, "error": f"Worktree directory missing: {wt}"}
            # Stage and commit any uncommitted worker edits inside its isolated worktree
            _run_git(wt, ["add", "-A"])
            rc_st, st_out, _ = _run_git(wt, ["status", "--porcelain"])
            if rc_st == 0 and st_out.strip():
                _run_git(wt, ["commit", "-q", "-m", f"swarm({clean}): worktree changes"])
            # NEVER run `git add -A` on main workspace (avoids committing untracked secrets/files)
            # and NEVER pass `-X theirs` (avoids silently clobbering main changes).
            rc_m, out_m, err_m = _run_git(root_ws, ["merge", "--no-ff", "-m", f"swarm: merge {clean}", branch])
            if rc_m != 0:
                _run_git(root_ws, ["merge", "--abort"])
                return {
                    "ok": False,
                    "merged": False,
                    "conflict": True,
                    "error": f"Git merge conflict/error for '{clean}': {err_m or out_m}",
                }
            m["merged"] = True
            m["updated_at"] = _now_iso()
            post = {
                "id": uuid.uuid4().hex[:10],
                "author": "system",
                "mentions": ["coordinator"],
                "content": f"@coordinator Rama `{branch}` de `{clean}` integrada limpiamente en el workspace principal.",
                "kind": "system",
                "ts": _now_iso(),
            }
            s["posts"].append(post)
            self._save(swarm_id)
        self._emit(swarm_id, "worktree_merged", {"member": m, "post": post})
        return {"ok": True, "merged": True, "branch": branch, "output": out_m}

    def kill_worker(self, swarm_id: str, name: str, *, caller: str = "coordinator") -> dict[str, Any]:
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            clean = name.lstrip("@").strip().lower()
            if clean == "coordinator":
                raise ValueError("Cannot kill coordinator; stop the swarm instead.")
            m = next((x for x in s["members"] if x["name"] == clean), None)
            if not m:
                raise KeyError(f"Unknown member: {clean}")
            clean_caller = caller.lstrip("@").strip().lower()
            if clean_caller not in ("coordinator", "user", "system") and m.get("added_by") != clean_caller:
                raise PermissionError(f"Worker '{clean_caller}' may only kill helpers it added.")
            m["state"] = "killed"
            m["active_tool"] = ""
            m["updated_at"] = _now_iso()
            # Clean up isolated worktree if present
            if m.get("workspace_mode") == "share":
                root_ws = Path(s["workspace_path"])
                wt = Path(m["workspace_path"])
                if wt.exists():
                    _run_git(root_ws, ["worktree", "remove", "--force", str(wt)])
                    shutil.rmtree(wt, ignore_errors=True)
                _run_git(root_ws, ["branch", "-D", m["branch"]])
            self._save(swarm_id)
        self._emit(swarm_id, "member_killed", m)
        return m

    def add_snapshot(self, swarm_id: str, *, caption: str, author: str = "system", image_path: str = "") -> dict[str, Any]:
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            snap_id = uuid.uuid4().hex[:10]
            stored_path = ""
            if image_path:
                src_p = Path(image_path).expanduser()
                if src_p.is_file():
                    snaps_dir = self.store_dir / swarm_id / "snapshots"
                    snaps_dir.mkdir(parents=True, exist_ok=True)
                    dst = snaps_dir / f"{snap_id}{src_p.suffix or '.png'}"
                    shutil.copy2(src_p, dst)
                    stored_path = str(dst)
            snap = {
                "id": snap_id,
                "caption": caption.strip()[:200] or "Hito del Swarm",
                "author": author.lstrip("@").strip().lower() or "system",
                "image_path": stored_path,
                "ts": _now_iso(),
            }
            s.setdefault("timeline", []).append(snap)
            self._save(swarm_id)
        self._emit(swarm_id, "timeline_added", snap)
        return snap

    def _ensure_blackboard_locked(self, swarm_id: str) -> WorkingBlackboard:
        s = self._swarms.get(swarm_id)
        if not s:
            raise KeyError(f"Unknown swarm: {swarm_id}")
        bb = self._blackboards.get(swarm_id)
        if bb is None:
            raw_bb = s.get("blackboard")
            bb = (
                WorkingBlackboard.from_snapshot(raw_bb)
                if isinstance(raw_bb, dict)
                else WorkingBlackboard()
            )
            self._blackboards[swarm_id] = bb
        return bb

    def get_blackboard(self, swarm_id: str) -> WorkingBlackboard:
        with self._lock:
            return self._ensure_blackboard_locked(swarm_id)

    def add_blackboard_entry(
        self,
        swarm_id: str,
        slot: str,
        key: str,
        value: Any,
        *,
        source: str = "deterministic",
        verified: bool = True,
        confidence: float = 1.0,
        file_anchors: list[Any] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            bb = self._ensure_blackboard_locked(swarm_id)
            entry = bb.add(
                slot,
                key,
                value,
                source=source,
                verified=verified,
                confidence=confidence,
                file_anchors=file_anchors,
                metadata=metadata,
            )
            s["blackboard"] = bb.snapshot()
            self._save(swarm_id)
            version = bb.version
        self._emit(
            swarm_id,
            "blackboard_updated",
            {"slot": slot, "key": key, "entry": entry, "version": version},
        )
        return entry

    def stop_swarm(self, swarm_id: str, status: str = "stopped") -> dict[str, Any]:
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            s["status"] = status if status in ("stopped", "completed") else "stopped"
            for m in s["members"]:
                if m["state"] == "working":
                    m["state"] = "done" if s["status"] == "completed" else "stopped"
                    m["active_tool"] = ""
            self._save(swarm_id)
            final_status = s["status"]
        self._emit(swarm_id, "swarm_stopped", {"status": final_status})
        return s

    def get_compacted_board_context(
        self,
        swarm_id: str,
        max_local_posts: int = 6,
        meta_chunk_size: int = 4,
        *,
        query: str | None = None,
        query_evidence_chars: int = 3600,
    ) -> dict[str, Any]:
        """Return PHOTON RecGen + Byte-Engram compacted board history for long multi-agent swarms."""
        with self._lock:
            s = self._swarms.get(swarm_id)
            if not s:
                raise KeyError(f"Unknown swarm: {swarm_id}")
            posts = list(s.get("posts") or [])
            bb = self._ensure_blackboard_locked(swarm_id)
            bb_summary = bb.render_compact(max_chars=1200) if not bb.is_empty() else ""
        local_cap = max(1, int(max_local_posts))
        chunk_b = max(1, int(meta_chunk_size))
        r_cond = min(2, max(0, local_cap // 3))
        c_win = max(1, local_cap - r_cond)

        from inkling_lab.photon_context import RecGenContextCompactor

        compactor = RecGenContextCompactor(
            chunk_size=chunk_b,
            local_conditioning=r_cond,
            local_window=c_win,
            preserve_initial_user_goal=True,
        )
        # Auto-anchor Byte-Engram retrieval on explicit turn query (or active Swarm goal when omitted); query="" disables it.
        eff_query = str(s.get("goal") or "").strip() if query is None else str(query).strip()
        res = compactor.compact_board_posts(
            posts,
            goal=str(s.get("goal") or ""),
            title=str(s.get("title") or ""),
            query=eff_query or None,
            query_evidence_chars=max(0, int(query_evidence_chars)),
        )
        meta_text = "\n".join(m.summary_text for m in res.meta_summaries)
        engram_text = ""
        for msg in res.messages:
            c_txt = str(msg.get("content") or "")
            if "<recgen_engram_evidence" in c_txt:
                st_idx = c_txt.find("<recgen_engram_evidence")
                engram_text = c_txt[st_idx:]
                break
        compacted_msgs = list(res.messages)
        if bb_summary:
            compacted_msgs.append({"role": "user", "content": bb_summary})
        return {
            "ok": True,
            "swarm_id": swarm_id,
            "title": s.get("title", ""),
            "goal": s.get("goal", ""),
            "query": eff_query,
            "total_posts": len(posts),
            "compacted": bool(res.meta_summaries),
            "max_local_posts": local_cap,
            "meta_chunk_size": chunk_b,
            "meta_summaries": [m.to_dict() for m in res.meta_summaries],
            "meta_summary_text": meta_text,
            "engram_evidence_text": engram_text,
            "blackboard_summary": bb_summary,
            "recent_posts": posts[-local_cap:],
            "compacted_messages": compacted_msgs,
            "stats": res.stats,
        }


_GLOBAL_SWARM_MANAGER: SwarmManager | None = None


def get_swarm_manager() -> SwarmManager:
    global _GLOBAL_SWARM_MANAGER
    if _GLOBAL_SWARM_MANAGER is None:
        _GLOBAL_SWARM_MANAGER = SwarmManager()
    return _GLOBAL_SWARM_MANAGER


def get_compacted_board_context(
    swarm_id: str,
    max_local_posts: int = 6,
    meta_chunk_size: int = 4,
    *,
    query: str | None = None,
    query_evidence_chars: int = 3600,
    manager: SwarmManager | None = None,
) -> dict[str, Any]:
    """Module-level convenience helper for RecGen + Byte-Engram compacted Swarm board context."""
    mgr = manager or get_swarm_manager()
    return mgr.get_compacted_board_context(
        swarm_id,
        max_local_posts=max_local_posts,
        meta_chunk_size=meta_chunk_size,
        query=query,
        query_evidence_chars=query_evidence_chars,
    )
