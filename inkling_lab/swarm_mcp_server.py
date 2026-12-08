#!/usr/bin/env python3
"""ApexSwarm Swarm Board MCP Server (stdio JSON-RPC 2.0).

Exposes Antigravity-style multi-agent Swarm coordination tools (`swarm_title`,
`swarm_add`, `swarm_post`, `swarm_status`, `swarm_update_group`,
`swarm_merge_worker`, `swarm_model`, `swarm_kill`, `swarm_snapshot`) to OMP v19.4
and OpenCode v2 agents connected via ACP.
"""
from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

SUPPORTED_PROTOCOLS = ("2025-06-18", "2025-03-26", "2024-11-05")
SERVER_INFO = {"name": "apexswarm-swarm", "version": "0.5.0"}


def _proxy_base_url() -> str:
    url = os.environ.get("APEX_PROXY_URL") or "http://127.0.0.1:18940"
    url = url.rstrip("/")
    if url.endswith("/v1"):
        url = url[:-3]
    return url


def _swarm_id() -> str:
    sid = os.environ.get("APEX_SWARM_ID", "").strip()
    if not sid:
        raise ValueError("APEX_SWARM_ID environment variable is not set")
    return sid


def _member_name() -> str:
    return (os.environ.get("APEX_SWARM_MEMBER") or "coordinator").strip().lower()


def _resolve_timeout(default: float = 30.0, *, heavy: bool = False, override: Any = None) -> float:
    """Resolve HTTP timeout: explicit override > APEX_SWARM_HTTP_TIMEOUT > default (90s for merges/snapshots)."""
    if override is not None:
        try:
            v = float(override)
            if v > 0:
                return max(1.0, min(600.0, v))
        except (TypeError, ValueError):
            pass
    env_raw = os.environ.get("APEX_SWARM_HTTP_TIMEOUT", "").strip()
    if env_raw:
        try:
            v = float(env_raw)
            if v > 0:
                return max(1.0, min(600.0, v))
        except ValueError:
            pass
    return 90.0 if heavy else float(default)


def _http_req(method: str, path: str, body: dict[str, Any] | None = None, timeout: float | None = None) -> dict[str, Any]:
    url = f"{_proxy_base_url()}{path}"
    eff_timeout = _resolve_timeout(30.0, override=timeout)
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Accept": "application/json"}
    if data is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=eff_timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return json.loads(raw) if raw.strip() else {"ok": True}
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")[:500]
        return {"ok": False, "status_code": int(e.code), "error": f"HTTP {e.code}: {raw}"}
    except Exception as e:
        return {"ok": False, "error": str(e)}


def _sse_wait_fallback(
    sid: str,
    *,
    since_seq: int,
    member: str,
    mentions_only: bool,
    timeout_sec: float,
) -> dict[str, Any]:
    """Event-driven SSE fallback over `/v1/swarm/{sid}/events` if server lacks `/wait`."""
    url = f"{_proxy_base_url()}/v1/swarm/{sid}/events"
    req = urllib.request.Request(url, headers={"Accept": "text/event-stream"}, method="GET")
    caller = member.lstrip("@").strip().lower()
    deadline = time.monotonic() + max(0.2, min(300.0, float(timeout_sec)))
    posts_seen = max(0, int(since_seq))
    collected: list[dict[str, Any]] = []

    def _matches(post: dict[str, Any]) -> bool:
        author = str(post.get("author") or "").lstrip("@").strip().lower()
        if caller and author == caller:
            return False
        if not mentions_only or not caller:
            return True
        mentions = [str(m).lstrip("@").strip().lower() for m in (post.get("mentions") or [])]
        if caller in mentions or "all" in mentions:
            return True
        txt = str(post.get("content") or "").lower()
        return (f"@{caller}" in txt) or ("@all" in txt)

    try:
        with urllib.request.urlopen(req, timeout=max(2.0, timeout_sec + 5.0)) as resp:
            for raw_line in resp:
                if time.monotonic() >= deadline:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                try:
                    ev = json.loads(line[5:].strip())
                except Exception:
                    continue
                etype = str(ev.get("type") or "")
                payload = ev.get("payload") or {}
                if etype == "snapshot" and isinstance(payload, dict):
                    posts = payload.get("posts") or []
                    posts_seen = len(posts)
                    unseen = [{**p, "seq": since_seq + i + 1} for i, p in enumerate(posts[since_seq:]) if isinstance(p, dict)]
                    if payload.get("status") not in ("running", "active", None):
                        return {"ok": True, "woken": True, "reason": "status", "since_seq": since_seq, "latest_seq": posts_seen, "new_posts": unseen}
                    if any(_matches(p) for p in unseen):
                        return {"ok": True, "woken": True, "reason": "mention" if mentions_only else "post", "since_seq": since_seq, "latest_seq": posts_seen, "new_posts": unseen}
                elif etype == "board_post" and isinstance(payload, dict):
                    posts_seen += 1
                    item = {**payload, "seq": posts_seen}
                    collected.append(item)
                    if _matches(item):
                        return {"ok": True, "woken": True, "reason": "mention" if mentions_only else "post", "since_seq": since_seq, "latest_seq": posts_seen, "new_posts": collected}
                elif etype in ("swarm_stopped", "member_killed"):
                    return {"ok": True, "woken": True, "reason": "status", "since_seq": since_seq, "latest_seq": posts_seen, "new_posts": collected}
    except Exception as exc:
        if "timed out" not in str(exc).lower():
            return {"ok": False, "error": str(exc)}
    return {"ok": True, "woken": False, "reason": "timeout", "since_seq": since_seq, "latest_seq": posts_seen, "new_posts": collected}


TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "swarm_title",
        "description": "Set or update the Swarm title and goal displayed in the Swarm Overview pane (coordinator only).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "title": {"type": "string", "description": "Short descriptive title for the Swarm."},
                "goal": {"type": "string", "description": "Concise 1-2 sentence goal summary."},
            },
            "required": ["title"],
        },
    },
    {
        "name": "swarm_update_group",
        "description": (
            "Create or update a Work Group card in the Swarm Overview pane (tracks milestone/subsystem progress). "
            "NOTE: this only updates the UI card; it does NOT spawn an agent — call swarm_add to launch parallel workers."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "group_id": {"type": "string", "description": "Stable slug id (e.g. 'architecture', 'ui', 'qa')."},
                "title": {"type": "string", "description": "Human-readable group title."},
                "status": {"type": "string", "enum": ["pending", "in_progress", "verified", "blocked", "done"]},
                "owner": {"type": "string", "description": "Roster name of the responsible member."},
                "progress": {"type": "number", "description": "Progress fraction 0.0 to 1.0."},
                "summary": {"type": "string", "description": "Short 1-2 sentence status note."},
            },
            "required": ["group_id", "title", "status"],
        },
    },
    {
        "name": "swarm_add",
        "description": (
            "Spawn one or more named parallel Swarm workers (OMP v19.4 / OpenCode ACP agents) and post their brief on the "
            "shared message board. Both the coordinator AND workers may dynamically open new parallel workers/helpers at any "
            "wave whenever a task can be split into independent subtasks (up to max_workers). Use workspace='share' "
            "(isolated git worktree) for parallel authors editing disjoint files, and workspace='inherit' for "
            "readers/researchers/verifiers."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Lowercase roster name (e.g. 'architect', 'builder', 'verifier')."},
                "role": {"type": "string", "description": "Short role label shown in the Roster UI."},
                "brief": {"type": "string", "description": "Complete assignment: what this worker owns, files to create/edit, and what done looks like. Alternatively pass brief_file."},
                "brief_file": {"type": "string", "description": "Path to a UTF-8 file containing the full brief (avoids shell backtick/quote escaping issues for long technical specs)."},
                "model": {
                    "type": "string",
                    "enum": ["apex-swarm-auto", "apex-swarm-max", "apex-swarm-fast"],
                    "description": "Model tier: default 'apex-swarm-auto' (recommended for parallel workers: frontier quality + fast 1-lane tool continuations), 'apex-swarm-fast' for lightweight exploration/QA, avoid putting multiple parallel workers on 'apex-swarm-max' (6 internal lanes per tool call).",
                },
                "workspace": {"type": "string", "enum": ["inherit", "share"], "default": "inherit"},
                "n": {"type": "integer", "minimum": 1, "maximum": 12, "description": "Spawn n homogeneous copies (<name>-1..<name>-n)."},
                "tasks": {"type": "array", "items": {"type": "string"}, "description": "Optional per-worker slices (<name>-1..<name>-k) combined with brief."},
            },
            "required": ["name", "role"],
        },
    },
    {
        "name": "swarm_post",
        "description": (
            "Post a public message to the Swarm shared message board and wake up waiting targets. "
            "IMPORTANT FOR OMP CLI: pass plain roster names in --to (e.g. 'coordinator', 'all', 'builder-1') "
            "and NEVER start --to or --message with '@' (OMP treats leading '@' as @FILE; the server adds @mentions automatically)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "message": {"type": "string", "description": "Board message body (do NOT start with '@' in OMP CLI; use --to or --message-file)."},
                "message_file": {"type": "string", "description": "Path to a UTF-8 file containing the message body."},
                "to": {"type": "string", "description": "Explicit target roster name(s) separated by commas WITHOUT leading '@' (e.g. 'coordinator', 'all', or 'builder-1,verifier')."},
            },
            "required": [],
        },
    },
    {
        "name": "swarm_status",
        "description": "List all Swarm members, their model, workspace mode, live state (working/waiting/done/killed), work groups, and recent board messages.",
        "inputSchema": {"type": "object", "properties": {}},
    },
    {
        "name": "swarm_merge_worker",
        "description": "Merge an author worker's isolated git worktree branch cleanly into the main Swarm workspace.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Roster name of the worker whose worktree should be merged."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "swarm_model",
        "description": "Switch a waiting member's model (apex-swarm-auto / apex-swarm-max / apex-swarm-fast) while keeping its conversation.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Roster name of the member."},
                "model": {"type": "string", "enum": ["apex-swarm-auto", "apex-swarm-max", "apex-swarm-fast"]},
                "reason": {"type": "string", "description": "Short reason for switching models."},
            },
            "required": ["name", "model"],
        },
    },
    {
        "name": "swarm_kill",
        "description": "Permanently stop a finished worker and delete its isolated worktree (merge its work first!).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Roster name of the worker to terminate."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "swarm_snapshot",
        "description": "Record a milestone screenshot or progress caption in the Swarm Overview visual timeline.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "caption": {"type": "string", "description": "Caption describing the milestone or visual state."},
                "path": {"type": "string", "description": "Optional path to a PNG screenshot inside the workspace."},
                "timeout_sec": {"type": "number", "description": "Optional HTTP timeout in seconds (default 90s)."},
            },
            "required": ["caption"],
        },
    },
    {
        "name": "swarm_wait",
        "description": (
            "Block reactively (long-poll / SSE, zero busy-polling) until another Swarm member posts a message "
            "addressing you (@your-name or @all), any post arrives (mentions_only=false), or swarm status changes."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "since_seq": {
                    "type": "integer",
                    "description": "Highest post sequence number already seen (0 wakes immediately if a matching post exists).",
                },
                "mentions_only": {
                    "type": "boolean",
                    "description": "Wake only on @your-name or @all mentions (default true). Set false to wake on any post.",
                },
                "timeout_sec": {
                    "type": "number",
                    "description": "Maximum seconds to wait before returning woken=false (default 60, max 300).",
                },
            },
        },
    },
]


def _dispatch_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
    sid = _swarm_id()
    me = _member_name()
    if name == "swarm_title":
        return _http_req("PATCH", f"/v1/swarm/{sid}/overview", {
            "title": str(args.get("title") or ""),
            "goal": str(args.get("goal") or "") or None,
        })
    if name == "swarm_update_group":
        return _http_req("POST", f"/v1/swarm/{sid}/groups", {
            "group_id": str(args.get("group_id") or ""),
            "title": str(args.get("title") or ""),
            "status": str(args.get("status") or "in_progress"),
            "owner": str(args.get("owner") or me),
            "progress": args.get("progress"),
            "summary": str(args.get("summary") or ""),
        })
    if name == "swarm_add":
        brief_txt = str(args.get("brief") or "")
        brief_file = str(args.get("brief_file") or "").strip()
        if brief_file:
            p = os.path.expanduser(brief_file)
            if not os.path.isabs(p):
                p = os.path.abspath(p)
            with open(p, "r", encoding="utf-8") as fh:
                brief_txt = fh.read()
        return _http_req("POST", f"/v1/swarm/{sid}/members", {
            "name": str(args.get("name") or ""),
            "role": str(args.get("role") or "Worker"),
            "brief": brief_txt,
            "added_by": me,
            "model": str(args.get("model") or ""),
            "workspace_mode": str(args.get("workspace") or "inherit"),
            "n": int(args.get("n") or 1),
            "tasks": args.get("tasks") or [],
        })
    if name == "swarm_post":
        msg_txt = str(args.get("message") or "")
        msg_file = str(args.get("message_file") or "").strip()
        if msg_file:
            p = os.path.expanduser(msg_file)
            if not os.path.isabs(p):
                p = os.path.abspath(p)
            with open(p, "r", encoding="utf-8") as fh:
                msg_txt = fh.read()
        return _http_req("POST", f"/v1/swarm/{sid}/posts", {
            "author": me,
            "content": msg_txt,
            "to": str(args.get("to") or ""),
            "kind": "message",
        })
    if name == "swarm_status":
        data = _http_req("GET", f"/v1/swarm/{sid}")
        if not data.get("id"):
            return data
        posts = data.get("posts") or []
        members = data.get("members") or []
        groups = data.get("groups") or []
        max_w = int(data.get("max_workers") or 6)
        active_w = sum(1 for m in members if m.get("name") != "coordinator" and m.get("state") not in ("killed", "done"))
        live_names = {m.get("name") for m in members if m.get("state") != "killed"}
        unspawned_owners = [
            {"group_id": g.get("id", ""), "owner": str(g.get("owner") or "").lstrip("@").strip().lower()}
            for g in groups
            if str(g.get("status") or "").lower() not in ("done", "verified")
            and str(g.get("owner") or "").lstrip("@").strip().lower() not in ("", "coordinator")
            and str(g.get("owner") or "").lstrip("@").strip().lower() not in live_names
        ]
        resp: dict[str, Any] = {
            "ok": True,
            "swarm_id": data["id"],
            "title": data["title"],
            "status": data["status"],
            "max_workers": max_w,
            "active_workers": active_w,
            "free_worker_slots": max(0, max_w - active_w),
            "unspawned_group_owners": unspawned_owners,
            "members": [
                {
                    "name": m["name"],
                    "role": m["role"],
                    "model": m["model"],
                    "state": m["state"],
                    "workspace_mode": m["workspace_mode"],
                    "merged": m.get("merged", False),
                    "active_tool": m.get("active_tool", ""),
                }
                for m in members
            ],
            "groups": groups,
            "total_posts": len(posts),
            "latest_seq": len(posts),
            "recent_posts": posts[-12:],
        }
        if len(posts) > 12:
            q_hint = str(args.get("query") or "").strip()
            if not q_hint and posts:
                q_hint = str(posts[-1].get("text") or "")[:240].strip()
            qs = "max_local_posts=6&meta_chunk_size=4"
            if q_hint:
                import urllib.parse as _up
                qs += "&" + _up.urlencode({"query": q_hint})
            comp = _http_req("GET", f"/v1/swarm/{sid}/compacted-context?{qs}")
            if isinstance(comp, dict) and comp.get("ok"):
                resp["compacted_board_summary"] = comp.get("meta_summary_text", "")
                if comp.get("engram_evidence_text"):
                    resp["compacted_engram_evidence"] = comp["engram_evidence_text"]
                resp["compaction_stats"] = comp.get("stats", {})
        return resp
    if name == "swarm_merge_worker":
        wname = str(args.get("name") or "").lstrip("@").strip().lower()
        return _http_req(
            "POST",
            f"/v1/swarm/{sid}/members/{wname}/merge",
            {},
            timeout=_resolve_timeout(90.0, heavy=True, override=args.get("timeout_sec")),
        )
    if name == "swarm_model":
        wname = str(args.get("name") or "").lstrip("@").strip().lower()
        return _http_req("POST", f"/v1/swarm/{sid}/members/{wname}/model", {
            "model": str(args.get("model") or ""),
            "reason": str(args.get("reason") or ""),
        })
    if name == "swarm_kill":
        wname = str(args.get("name") or "").lstrip("@").strip().lower()
        return _http_req("POST", f"/v1/swarm/{sid}/members/{wname}/kill", {"caller": me})
    if name == "swarm_snapshot":
        return _http_req(
            "POST",
            f"/v1/swarm/{sid}/snapshots",
            {
                "caption": str(args.get("caption") or ""),
                "author": me,
                "image_path": str(args.get("path") or ""),
            },
            timeout=_resolve_timeout(90.0, heavy=True, override=args.get("timeout_sec")),
        )
    if name == "swarm_wait":
        since_seq = max(0, int(args.get("since_seq") or 0))
        mentions_only = True if args.get("mentions_only") is None else bool(args.get("mentions_only"))
        wait_sec = max(0.1, min(300.0, float(args.get("timeout_sec") or 60.0)))
        qs = urllib.parse.urlencode({
            "since_seq": since_seq,
            "member": me,
            "mentions_only": "true" if mentions_only else "false",
            "timeout": f"{wait_sec:.2f}",
        })
        res = _http_req("GET", f"/v1/swarm/{sid}/wait?{qs}", timeout=wait_sec + 15.0)
        if not res.get("ok") and res.get("status_code") == 404:
            return _sse_wait_fallback(
                sid,
                since_seq=since_seq,
                member=me,
                mentions_only=mentions_only,
                timeout_sec=wait_sec,
            )
        return res
    return {"ok": False, "error": f"Unknown tool: {name}"}


def _write_json(obj: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except Exception:
            continue
        req_id = req.get("id")
        method = req.get("method") or ""
        params = req.get("params") or {}

        if method == "initialize":
            client_proto = str(params.get("protocolVersion") or SUPPORTED_PROTOCOLS[0])
            proto = client_proto if client_proto in SUPPORTED_PROTOCOLS else SUPPORTED_PROTOCOLS[0]
            _write_json({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": SERVER_INFO,
                },
            })
        elif method == "notifications/initialized":
            continue
        elif method == "ping":
            _write_json({"jsonrpc": "2.0", "id": req_id, "result": {}})
        elif method == "tools/list":
            _write_json({"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS_SPEC}})
        elif method == "tools/call":
            tname = str(params.get("name") or "")
            targs = params.get("arguments") or {}
            try:
                res = _dispatch_tool(tname, targs)
            except Exception as exc:
                res = {"ok": False, "error": str(exc)}
            _write_json({
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": json.dumps(res, ensure_ascii=False)}],
                    "isError": not bool(res.get("ok", True)),
                },
            })
        elif req_id is not None:
            _write_json({
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            })
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
