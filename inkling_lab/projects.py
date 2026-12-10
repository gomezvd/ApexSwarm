"""First-class human-friendly Projects registry and deterministic namespace derivation.

Provides zero-configuration project isolation for non-technical users:
- Plain human labels (e.g. "Propuesta Banco Espana") automatically map to safe,
  immutable, collision-free memory namespaces with zero manual syntax required.
- Enterprise mode derives `<client_slug>/<project_slug>-<id6>` namespaces that
  always satisfy strict corporate `client/project` validation (no `__` or `..`).
- Public mode derives `project-<project_slug>-<id6>` namespaces.
- Standalone chats automatically derive isolated `chat/sess-<slug16>` (enterprise)
  or `chat-<slug16>` (public) namespaces with zero cross-chat bleed.
- Atomic `0600` JSON persistence (`os.replace` + `fsync`) with zero disk side-effects
  on read-only operations and secret scrubbing on stored text fields.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import threading
import time
from typing import Any
import unicodedata

from .memory_store import _chmod_private, get_app_support_dir, scrub_secrets

DEFAULT_PROJECT_COLOR: str = "#6366f1"
HEX_COLOR_RE = re.compile(r"^#[0-9a-fA-F]{6}$")

MAX_PROJECT_NAME_CHARS: int = 100
MAX_CLIENT_NAME_CHARS: int = 80
MAX_DESCRIPTION_CHARS: int = 400
MAX_INSTRUCTIONS_CHARS: int = 1200

_PROJECTS_FILENAME: str = "projects.json"
_ENTERPRISE_SEG_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9]+")
_SPECIAL_LATIN_MAP: dict[str, str] = {
    "\u00df": "ss",  # German sharp s
    "\u00f8": "o",   # Nordic o-slash
    "\u00d8": "o",
    "\u0111": "d",   # d-stroke
    "\u0110": "d",
    "\u0142": "l",   # l-stroke
    "\u0141": "l",
    "\u00e6": "ae",
    "\u00c6": "ae",
    "\u0153": "oe",
    "\u0152": "oe",
}


def slugify_human_label(label: str, *, max_len: int = 40, default: str = "general") -> str:
    """Convert any human label (including Spanish/Unicode accents) to a safe lowercase ASCII slug.

    Collapses whitespace, punctuation, and `__` sequences into single `-` hyphens so
    output never contains `__`, `..`, slashes, or non-ASCII characters.
    """
    cap = max(1, int(max_len))
    raw = str(label or "")
    for src, dst in _SPECIAL_LATIN_MAP.items():
        if src in raw:
            raw = raw.replace(src, dst)
    decomposed = unicodedata.normalize("NFKD", raw)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    ascii_low = stripped.encode("ascii", "ignore").decode("ascii").lower()
    slug = _NON_ALNUM_RE.sub("-", ascii_low).strip("-")
    if len(slug) > cap:
        slug = slug[:cap].rstrip("-")
    if slug:
        return slug

    fb_raw = str(default or "general")
    fb = _NON_ALNUM_RE.sub("-", fb_raw.encode("ascii", "ignore").decode("ascii").lower()).strip("-")
    fb = fb[:cap].rstrip("-") if len(fb) > cap else fb
    return fb or "general"[:cap]


def _extract_id6(project_id: str) -> str:
    raw = str(project_id or "").strip().lower()
    if raw.startswith("proj_") or raw.startswith("proj-"):
        raw = raw[5:]
    cleaned = re.sub(r"[^a-z0-9]+", "", raw)
    if len(cleaned) >= 6:
        return cleaned[:6]
    if cleaned:
        suffix = hashlib.sha256(str(project_id).encode("utf-8", errors="replace")).hexdigest()
        return (cleaned + suffix)[:6]
    return secrets.token_hex(3)


def make_project_namespace(
    name: str,
    client_name: str = "",
    project_id: str = "",
    *,
    enterprise_mode: bool = True,
) -> str:
    """Derive a collision-free deterministic namespace from human project/client labels.

    - Enterprise (`enterprise_mode=True`): `<client_slug>/<project_slug>-<id6>`
      (defaults `client_slug="proyecto"` when `client_name` is empty; guaranteed valid
      `client/project` format with zero `__` or `..` segments).
    - Public (`enterprise_mode=False`): `project-<project_slug>-<id6>`.
    """
    id6 = _extract_id6(project_id)
    proj_slug = slugify_human_label(name, max_len=48, default="project")
    proj_seg = f"{proj_slug}-{id6}"

    if enterprise_mode:
        has_client = bool(str(client_name or "").strip())
        client_slug = (
            slugify_human_label(client_name, max_len=48, default="proyecto")
            if has_client
            else "proyecto"
        )
        ns = f"{client_slug}/{proj_seg}"
        if (
            not _ENTERPRISE_SEG_RE.fullmatch(client_slug)
            or not _ENTERPRISE_SEG_RE.fullmatch(proj_seg)
            or "__" in client_slug
            or "__" in proj_seg
            or ".." in client_slug
            or ".." in proj_seg
        ):
            raise ValueError(f"Derived enterprise namespace failed safety validation: {ns!r}")
        return ns

    return f"project-{proj_seg}"


def make_chat_namespace(session_id: str, *, enterprise_mode: bool = True) -> str:
    """Derive an isolated namespace for a standalone chat session (zero cross-chat bleed).

    - Enterprise (`enterprise_mode=True`): `chat/sess-<slug16>` (valid `client/project`).
    - Public (`enterprise_mode=False`): `chat-<slug16>`.
    """
    raw = str(session_id or "").strip()
    if not raw:
        raise ValueError("session_id must be a non-empty string")

    trimmed = re.sub(r"^(?:sess|chat)[_-]+", "", raw, flags=re.IGNORECASE)
    full_slug = slugify_human_label(trimmed or raw, max_len=128, default="chat")
    digest8 = hashlib.sha256(raw.encode("utf-8", errors="replace")).hexdigest()[:8]

    # Preserve readable short IDs verbatim when collision-free; hash long/punctuation-heavy IDs
    raw_alnum = re.sub(r"[^a-z0-9-]+", "", (trimmed or raw).lower()).strip("-")
    if len(full_slug) <= 16 and full_slug == raw_alnum and full_slug:
        slug16 = full_slug
    else:
        prefix = full_slug[:7].rstrip("-") or "s"
        slug16 = f"{prefix}-{digest8}"[:16].rstrip("-")

    if enterprise_mode:
        proj_seg = f"sess-{slug16}"
        if not _ENTERPRISE_SEG_RE.fullmatch(proj_seg) or "__" in proj_seg or ".." in proj_seg:
            proj_seg = f"sess-{digest8}"
        return f"chat/{proj_seg}"
    return f"chat-{slug16}"


def _default_projects_base_dir() -> Path:
    env_proj = os.environ.get("APEX_PROJECTS_DIR", "").strip()
    if env_proj:
        return Path(env_proj).expanduser()
    env_mem = os.environ.get("APEX_MEMORY_DIR", "").strip()
    if env_mem:
        return Path(env_mem).expanduser().parent / "projects"
    return get_app_support_dir() / "projects"


def _fsync_dir(dir_path: Path) -> None:
    if os.name == "nt":
        return
    try:
        fd = os.open(str(dir_path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    except OSError:
        pass


def _write_json_atomic_private(target: Path, payload: dict[str, Any]) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    _chmod_private(target.parent, is_dir=True)
    data = (json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n").encode("utf-8")
    tmp = target.with_name(f".{target.name}.{secrets.token_hex(4)}.tmp")
    flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
    fd = os.open(str(tmp), flags, 0o600)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
    except Exception:
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    _chmod_private(tmp, is_dir=False)
    os.replace(tmp, target)
    _chmod_private(target, is_dir=False)
    _fsync_dir(target.parent)


def _clean_text_field(value: Any, *, max_chars: int) -> str:
    raw = str(value or "").strip()
    if not raw:
        return ""
    scrubbed, _ = scrub_secrets(raw)
    cleaned = scrubbed.strip()
    if len(cleaned) > max_chars:
        cleaned = cleaned[:max_chars].rstrip()
    return cleaned


def _clean_color(color: Any) -> str:
    s = str(color or "").strip()
    if HEX_COLOR_RE.fullmatch(s):
        return s.lower()
    return DEFAULT_PROJECT_COLOR


class ProjectStore:
    """Thread-safe atomic `0600` JSON registry mapping human Projects to memory namespaces."""

    def __init__(
        self,
        base_dir: str | Path | None = None,
        *,
        enterprise_mode: bool = True,
    ) -> None:
        self.base_dir: Path = (
            Path(base_dir).expanduser() if base_dir is not None else _default_projects_base_dir()
        )
        self.registry_path: Path = self.base_dir / _PROJECTS_FILENAME
        self.enterprise_mode: bool = bool(enterprise_mode)
        self._lock = threading.RLock()
        self._cache_mtime_ns: int = -1
        self._cache_size: int = -1
        self._projects: dict[str, dict[str, Any]] = {}

    def _load_locked(self) -> dict[str, dict[str, Any]]:
        try:
            st = os.stat(self.registry_path)
        except OSError:
            self._projects = {}
            self._cache_mtime_ns = -1
            self._cache_size = -1
            return self._projects

        if st.st_mtime_ns == self._cache_mtime_ns and st.st_size == self._cache_size:
            return self._projects

        try:
            raw = json.loads(self.registry_path.read_text(encoding="utf-8"))
        except Exception:
            raw = {}

        loaded: dict[str, dict[str, Any]] = {}
        items = raw.get("projects") if isinstance(raw, dict) else []
        if isinstance(items, list):
            for entry in items:
                if not isinstance(entry, dict):
                    continue
                pid = str(entry.get("id") or "").strip()
                ns = str(entry.get("namespace") or "").strip()
                if pid and ns:
                    loaded[pid] = dict(entry)

        self._projects = loaded
        self._cache_mtime_ns = st.st_mtime_ns
        self._cache_size = st.st_size
        return self._projects

    def _save_locked(self) -> None:
        ordered = sorted(
            self._projects.values(),
            key=lambda p: (-float(p.get("updated_at") or 0.0), str(p.get("id") or "")),
        )
        payload = {
            "version": 1,
            "enterprise_mode": self.enterprise_mode,
            "projects": ordered,
        }
        _write_json_atomic_private(self.registry_path, payload)
        try:
            st = os.stat(self.registry_path)
            self._cache_mtime_ns = st.st_mtime_ns
            self._cache_size = st.st_size
        except OSError:
            self._cache_mtime_ns = -1
            self._cache_size = -1

    def list_projects(self) -> list[dict[str, Any]]:
        """List all projects sorted by most recently updated first (zero disk side-effects)."""
        with self._lock:
            projs = self._load_locked()
            ordered = sorted(
                projs.values(),
                key=lambda p: (-float(p.get("updated_at") or 0.0), str(p.get("id") or "")),
            )
            return [dict(p) for p in ordered]

    def get_project(self, project_id: str) -> dict[str, Any] | None:
        """Return project metadata by ID, or None if not found."""
        pid = str(project_id or "").strip()
        if not pid:
            return None
        with self._lock:
            projs = self._load_locked()
            rec = projs.get(pid)
            return dict(rec) if rec is not None else None

    def get_by_namespace(self, namespace: str) -> dict[str, Any] | None:
        """Return project metadata matching an exact memory namespace, or None."""
        ns = str(namespace or "").strip()
        if not ns:
            return None
        with self._lock:
            projs = self._load_locked()
            for rec in projs.values():
                if rec.get("namespace") == ns:
                    return dict(rec)
            return None

    def create_project(
        self,
        name: str,
        *,
        client_name: str = "",
        description: str = "",
        instructions: str = "",
        color: str = DEFAULT_PROJECT_COLOR,
    ) -> dict[str, Any]:
        """Create and atomically persist a new project with an immutable isolated namespace."""
        clean_name = _clean_text_field(name, max_chars=MAX_PROJECT_NAME_CHARS)
        if not clean_name:
            raise ValueError("Project name must be non-empty")
        clean_client = _clean_text_field(client_name, max_chars=MAX_CLIENT_NAME_CHARS)
        clean_desc = _clean_text_field(description, max_chars=MAX_DESCRIPTION_CHARS)
        clean_instr = _clean_text_field(instructions, max_chars=MAX_INSTRUCTIONS_CHARS)
        clean_color = _clean_color(color)

        with self._lock:
            projs = self._load_locked()
            existing_ns = {str(p.get("namespace") or "") for p in projs.values()}
            project_id = ""
            namespace = ""
            for _ in range(16):
                cand_id = f"proj_{secrets.token_hex(6)}"
                cand_ns = make_project_namespace(
                    clean_name,
                    client_name=clean_client,
                    project_id=cand_id,
                    enterprise_mode=self.enterprise_mode,
                )
                if cand_id not in projs and cand_ns not in existing_ns:
                    project_id = cand_id
                    namespace = cand_ns
                    break
            if not project_id or not namespace:
                raise RuntimeError("Failed to allocate unique project identifier")

            now_ts = time.time()
            record: dict[str, Any] = {
                "id": project_id,
                "name": clean_name,
                "client_name": clean_client,
                "description": clean_desc,
                "instructions": clean_instr,
                "instructions_fact_id": "",
                "namespace": namespace,
                "color": clean_color,
                "enterprise_mode": self.enterprise_mode,
                "created_at": now_ts,
                "updated_at": now_ts,
            }
            projs[project_id] = record
            self._save_locked()
            return dict(record)

    def update_project(
        self,
        project_id: str,
        *,
        name: str | None = None,
        client_name: str | None = None,
        description: str | None = None,
        instructions: str | None = None,
        instructions_fact_id: str | None = None,
        color: str | None = None,
    ) -> dict[str, Any]:
        """Update mutable display fields of an existing project (namespace stays immutable)."""
        pid = str(project_id or "").strip()
        with self._lock:
            projs = self._load_locked()
            if pid not in projs:
                raise KeyError(f"Project not found: {pid!r}")
            rec = dict(projs[pid])
            if name is not None:
                clean_name = _clean_text_field(name, max_chars=MAX_PROJECT_NAME_CHARS)
                if not clean_name:
                    raise ValueError("Project name must be non-empty")
                rec["name"] = clean_name
            if client_name is not None:
                rec["client_name"] = _clean_text_field(client_name, max_chars=MAX_CLIENT_NAME_CHARS)
            if description is not None:
                rec["description"] = _clean_text_field(description, max_chars=MAX_DESCRIPTION_CHARS)
            if instructions is not None:
                rec["instructions"] = _clean_text_field(instructions, max_chars=MAX_INSTRUCTIONS_CHARS)
            if instructions_fact_id is not None:
                rec["instructions_fact_id"] = str(instructions_fact_id).strip()[:128]
            if color is not None:
                rec["color"] = _clean_color(color)
            rec["updated_at"] = time.time()
            projs[pid] = rec
            self._save_locked()
            return dict(rec)

    def delete_project(self, project_id: str) -> dict[str, Any] | None:
        """Delete a project from the registry and return the removed record (or None if absent)."""
        pid = str(project_id or "").strip()
        if not pid:
            return None
        with self._lock:
            projs = self._load_locked()
            removed = projs.pop(pid, None)
            if removed is None:
                return None
            self._save_locked()
            return dict(removed)


__all__ = [
    "DEFAULT_PROJECT_COLOR",
    "HEX_COLOR_RE",
    "MAX_CLIENT_NAME_CHARS",
    "MAX_DESCRIPTION_CHARS",
    "MAX_INSTRUCTIONS_CHARS",
    "MAX_PROJECT_NAME_CHARS",
    "ProjectStore",
    "make_chat_namespace",
    "make_project_namespace",
    "slugify_human_label",
]
