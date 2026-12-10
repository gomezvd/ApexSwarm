"""L1/L2 Deterministic SQLite Memory Engine for ApexSwarm.

Built on Python stdlib `sqlite3` (WAL mode + `FTS5` `porter unicode61`) paired
with `ByteEngramIndex` from `inkling_lab.photon_context` for exact code-symbol
recall (camelCase, snake_case, paths, error codes).

Security & Reliability Guardrails:
- Default mode is strictly `"off"` (`APEX_MEMORY_MODE` in off|l0|deterministic).
- Per-boot `0600` localhost token auth (`LocalMemoryAuth`) with strict `Host` & `Origin` checks.
- Pre-write secret & PII scrubber (`scrub_secrets`) blocking/redacting keys, JWTs,
  Bearer tokens, PEM private keys, DB password URLs, SSNs, IBANs, and emails.
- Monotonic trust lattice (`TRUST_ORDER`, `min_trust`) strictly blocking untrusted
  level-0 content from promoting to L2 `semantic_facts` or `procedural_playbooks`
  unless explicitly verified by `deterministic_oracle` or `user_explicit`.
- Read-time `<2 ms` file/git freshness gate (`verify_anchors`) marking drifted,
  dirty, or deleted anchored facts `stale=True` on every `recall()`.
- Anti-feedback-loop retrieval: `min_score` filter applied before any hit updates,
  `hit_count` NEVER multiplied into relevance scores, `update_hits=False` by default.
- Deterministic NREM hygiene (`run_deterministic_hygiene`, 0 LLM calls) and
  deterministic-only ACE playbook outcome updates (`record_playbook_outcome`).
- Timestamp-free, UUID-free, deterministically sorted `build_turn0_snapshot()`
  for 4-Zone KV prefix-cache purity.
"""

from __future__ import annotations

import contextlib
import hashlib
import heapq
import hmac
import html
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
from typing import Any, Iterable, Mapping, Sequence

from .memory_bilingual import (
    BilingualConceptIndex,
    DENSE_COSINE_FLOOR,
    cosine_similarity_int8,
    quantize_embedding_int8,
    rrf_fuse,
)
from .photon_context import ByteEngramIndex

# ---------------------------------------------------------------------------
# Modes, Trust Lattice & Constants
# ---------------------------------------------------------------------------

VALID_MEMORY_MODES: tuple[str, ...] = ("off", "l0", "deterministic")
INELIGIBLE_PROMOTION_KINDS: frozenset[str] = frozenset({"unverified_turn"})

TRUST_ORDER: dict[str, int] = {
    "user_explicit": 3,
    "verified_oracle": 2,
    "assistant_observed": 1,
    "tool_output_untrusted": 0,
    "external_web_untrusted": 0,
}

_RANK_TO_DEFAULT_TRUST: dict[int, str] = {
    3: "user_explicit",
    2: "verified_oracle",
    1: "assistant_observed",
    0: "tool_output_untrusted",
}

TRUSTED_VERIFIERS: frozenset[str] = frozenset({"deterministic_oracle", "user_explicit"})

CODE_FACT_CATEGORIES: frozenset[str] = frozenset(
    {
        "code",
        "symbol",
        "api",
        "architecture",
        "bug",
        "invariant",
        "contract",
        "file",
        "schema",
        "endpoint",
        "config",
    }
)

STALE_WARNING_TAG = "[STALE: re-verify against current file]"
UNANCHORED_CODE_TTL_SEC = 7 * 86400
_SMALL_FILE_HASH_LIMIT = 131072  # 128 KiB direct hash threshold (<0.05ms on APFS)

AUTO_INJECT_MIN_SCORE: float = 0.28
AUTO_INJECT_MAX_LIMIT: int = 3
DEFAULT_COOLDOWN_TURNS: int = 3
DEFAULT_MAX_PAIRWISE_JACCARD: float = 0.60
MAX_ORACLE_GUARDRAIL_CHARS: int = 240
MAX_SUPERSEDED_CLAIM_CHARS: int = 480
ANTI_PARROT_HEADER: str = (
    "Historical constraints/pitfalls only — generate a fresh solution tailored to "
    "the current task; do NOT copy or repeat prior outputs."
)


class UntrustedPromotionError(PermissionError):
    """Raised when untrusted (level 0) content attempts to promote into L2 memory."""


class UntrustedGradingError(PermissionError):
    """Raised when a non-deterministic / LLM caller attempts to grade a procedural playbook."""


def get_memory_mode() -> str:
    """Read `APEX_MEMORY_MODE` (default `'off'`). Invalid values fail closed to `'off'`."""
    raw = os.environ.get("APEX_MEMORY_MODE", "off").strip().lower()
    return raw if raw in VALID_MEMORY_MODES else "off"


def get_app_support_dir() -> Path:
    """Return cross-platform ApexSwarm Application Support directory."""
    override = os.environ.get("APEX_ACC_APP_SUPPORT_OVERRIDE", "").strip()
    if override:
        return Path(override).expanduser()
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "ApexSwarm"
    if sys.platform == "win32":
        local_app = os.environ.get("LOCALAPPDATA", "").strip()
        base = Path(local_app) if local_app else (Path.home() / "AppData" / "Local")
        return base / "ApexSwarm"
    return Path.home() / ".local" / "share" / "ApexSwarm"


def workspace_sha16(workspace_or_namespace: str) -> str:
    """Deterministic 16-hex digest for a workspace path or namespace identifier."""
    clean = str(workspace_or_namespace or "default").strip() or "default"
    return hashlib.sha256(clean.encode("utf-8", errors="replace")).hexdigest()[:16]


def default_memory_db_path(workspace_or_namespace: str = "default") -> Path:
    """Default SQLite DB path in App Support (`memory/<workspace_sha16>.db`)."""
    env_dir = os.environ.get("APEX_MEMORY_DIR", "").strip()
    base = Path(env_dir).expanduser() if env_dir else (get_app_support_dir() / "memory")
    return base / f"{workspace_sha16(workspace_or_namespace)}.db"


def _chmod_private(path: Path, *, is_dir: bool = False) -> None:
    if os.name == "nt":
        return
    try:
        os.chmod(path, 0o700 if is_dir else 0o600)
    except OSError:
        pass


def trust_rank(level: str | int | None) -> int:
    """Map trust level name or integer to monotonic integer rank (unknown fails closed to 0)."""
    if isinstance(level, bool):
        return 0
    if isinstance(level, int):
        return max(0, min(3, level))
    name = str(level or "").strip().lower()
    return TRUST_ORDER.get(name, 0)


def normalize_trust(level: str | int | None) -> str:
    """Normalize trust level string/int into canonical TRUST_ORDER name."""
    if isinstance(level, int) and not isinstance(level, bool):
        return _RANK_TO_DEFAULT_TRUST.get(max(0, min(3, level)), "tool_output_untrusted")
    name = str(level or "").strip().lower()
    if name in TRUST_ORDER:
        return name
    return "tool_output_untrusted"


def min_trust(levels: Iterable[str | int | None]) -> str:
    """Monotonic meet over trust levels (lowest trust wins; empty fails closed to untrusted)."""
    items = [normalize_trust(lv) for lv in levels]
    if not items:
        return "tool_output_untrusted"
    min_r = min(TRUST_ORDER[x] for x in items)
    if min_r == 0:
        if "external_web_untrusted" in items:
            return "external_web_untrusted"
        return "tool_output_untrusted"
    return _RANK_TO_DEFAULT_TRUST[min_r]


def can_promote_to_l2(
    trust_level: str | int | None,
    verified_by: str = "",
    *,
    allow_oracle_override: bool = False,
) -> bool:
    """Return True iff content is allowed to enter L2 semantic_facts or procedural_playbooks.

    Rank-0 untrusted content is strictly blocked unless an internal caller explicitly
    passes `allow_oracle_override=True` together with a trusted verifier.
    """
    if trust_rank(trust_level) >= 1:
        return True
    if not allow_oracle_override:
        return False
    return str(verified_by or "").strip().lower() in TRUSTED_VERIFIERS


# ---------------------------------------------------------------------------
# Localhost Auth Token Helper (0600 per-boot token + strict Host/Origin gate)
# ---------------------------------------------------------------------------

_LOCAL_HOST_RE = re.compile(r"^(?:127\.0\.0\.1|localhost|\[::1\])(?::(\d{1,5}))?$", re.I)
_LOCAL_ORIGIN_RE = re.compile(r"^https?://(?:127\.0\.0\.1|localhost|\[::1\])(?::(\d{1,5}))?$", re.I)


class LocalMemoryAuth:
    """Per-boot `0600` localhost token authentication + strict Host/Origin validation."""

    TOKEN_HEADER = "X-Apex-Local-Token"

    def __init__(
        self,
        token_path: str | Path | None = None,
        *,
        auto_create: bool = True,
    ) -> None:
        if token_path is not None:
            self.token_path = Path(token_path).expanduser()
        else:
            env_path = os.environ.get("APEX_MEMORY_TOKEN_PATH", "").strip()
            self.token_path = (
                Path(env_path).expanduser()
                if env_path
                else (get_app_support_dir() / "runtime" / "memory.token")
            )
        self._lock = threading.RLock()
        self._cached_token: str = ""
        self._cached_mtime_ns: int = -1
        if auto_create:
            self.get_or_create_token()

    def _write_token_atomic(self, token: str) -> None:
        self.token_path.parent.mkdir(parents=True, exist_ok=True)
        _chmod_private(self.token_path.parent, is_dir=True)
        tmp_path = self.token_path.with_name(f".{self.token_path.name}.{secrets.token_hex(4)}.tmp")
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        fd = os.open(str(tmp_path), flags, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(token + "\n")
                fh.flush()
                os.fsync(fh.fileno())
        except Exception:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
            raise
        _chmod_private(tmp_path, is_dir=False)
        os.replace(tmp_path, self.token_path)
        _chmod_private(self.token_path, is_dir=False)

    def load_token(self) -> str | None:
        """Read token from disk without creating one. Returns None if missing/empty."""
        with self._lock:
            try:
                st = os.stat(self.token_path)
            except OSError:
                return None
            if self._cached_token and st.st_mtime_ns == self._cached_mtime_ns:
                return self._cached_token
            try:
                tok = self.token_path.read_text(encoding="utf-8").strip()
            except OSError:
                return None
            if not tok:
                return None
            self._cached_token = tok
            self._cached_mtime_ns = st.st_mtime_ns
            return tok

    def get_or_create_token(self, *, force_rotate: bool = False) -> str:
        """Load existing token or create a new `0600` cryptographically random token."""
        with self._lock:
            if not force_rotate:
                existing = self.load_token()
                if existing:
                    _chmod_private(self.token_path, is_dir=False)
                    return existing
            token = secrets.token_urlsafe(32)
            self._write_token_atomic(token)
            try:
                self._cached_mtime_ns = os.stat(self.token_path).st_mtime_ns
            except OSError:
                self._cached_mtime_ns = -1
            self._cached_token = token
            return token

    def rotate(self) -> str:
        """Generate and atomically persist a fresh per-boot `0600` token."""
        return self.get_or_create_token(force_rotate=True)

    @property
    def token(self) -> str:
        return self.get_or_create_token()

    def headers(self) -> dict[str, str]:
        return {self.TOKEN_HEADER: self.token}

    @staticmethod
    def validate_host(host: str | None) -> bool:
        if not host:
            return False
        s = str(host).strip()
        m = _LOCAL_HOST_RE.fullmatch(s)
        if not m:
            return False
        port_str = m.group(1)
        if port_str is not None:
            port = int(port_str)
            if port < 1 or port > 65535:
                return False
        return True

    @staticmethod
    def validate_origin(origin: str | None) -> bool:
        if origin is None or not str(origin).strip():
            return True
        s = str(origin).strip()
        m = _LOCAL_ORIGIN_RE.fullmatch(s)
        if not m:
            return False
        port_str = m.group(1)
        if port_str is not None:
            port = int(port_str)
            if port < 1 or port > 65535:
                return False
        return True

    def validate_token(self, provided_token: str | None) -> bool:
        if not provided_token or not isinstance(provided_token, str):
            return False
        expected = self.load_token()
        if not expected:
            return False
        return hmac.compare_digest(provided_token.strip(), expected)

    def validate_request(self, headers: Mapping[str, str]) -> tuple[bool, int, str]:
        """Validate `Host`, `Origin`, and `X-Apex-Local-Token`. Returns `(ok, status_code, detail)`."""
        lower_map = {str(k).lower(): str(v) for k, v in headers.items()}
        host = lower_map.get("host", "")
        if not self.validate_host(host):
            return False, 403, "Forbidden: invalid Host header (localhost only)"
        origin = lower_map.get("origin", "")
        if origin and not self.validate_origin(origin):
            return False, 403, "Forbidden: untrusted Origin header (localhost only)"
        provided = lower_map.get(self.TOKEN_HEADER.lower(), "")
        if not self.validate_token(provided):
            return False, 401, "Unauthorized: missing or invalid X-Apex-Local-Token"
        return True, 200, "ok"


# ---------------------------------------------------------------------------
# Pre-Write Secret & PII Scrubber
# ---------------------------------------------------------------------------

_PEM_COMPLETE_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z0-9 ]*PRIVATE KEY-----"
)
_PEM_TRUNCATED_RE = re.compile(
    r"-----BEGIN [A-Z0-9 ]*PRIVATE KEY-----(?:[\r\n]+[A-Za-z0-9+/=\s]{16,})?"
)
_DB_URL_RE = re.compile(
    r"(?i)\b((?:postgres(?:ql)?|mysql|mariadb|mongodb(?:\+srv)?|redis|rediss|amqp|amqps|mssql|oracle|cockroachdb)://)"
    r"(?!\[REDACTED:)([^:\s/@]*:[^@\s]+)(@[^\s\"'<>]+)"
)
_MODEL_IQ_ASSIGN_RE = re.compile(
    r"(?i)\b(MODEL_IQ(?:_[A-Z0-9_]+)?\s*[:=]\s*['\"]?)(?!\[REDACTED:)([A-Za-z0-9._\-+/=]{6,})(['\"]?)"
)
_MODEL_IQ_BARE_RE = re.compile(
    r"\bMODEL_IQ[-_](?!API_KEY\b|TOKEN\b|SECRET\b|KEY\b)[A-Za-z0-9._\-]{8,}\b"
)
_SK_KEY_RE = re.compile(
    r"\b(?:sk-(?:proj-|ant-api\d*-|ant-|live-|test-|svcacct-)?[A-Za-z0-9_-]{16,}|(?:sk|rk)_(?:live|test)_[A-Za-z0-9]{16,})\b"
)
_GITHUB_TOKEN_RE = re.compile(
    r"\b(?:(?:ghp|gho|ghu|ghs|ghr)_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"
)
_GOOGLE_API_RE = re.compile(r"\b(?:AIza[0-9A-Za-z_-]{20,}|ya29\.[0-9A-Za-z._-]{20,})\b")
_AWS_KEY_RE = re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")
_AWS_SECRET_ASSIGN_RE = re.compile(
    r"(?i)\b((?:aws_secret_access_key|aws_session_token)\s*[:=]\s*['\"]?)(?!\[REDACTED:)([A-Za-z0-9/+=_-]{20,})(['\"]?)"
)
_SLACK_TOKEN_RE = re.compile(
    r"(?:\bxox[baprs]-[0-9A-Za-z-]{16,}\b|https://hooks\.slack\.com/services/T[A-Z0-9]+/B[A-Z0-9]+/[A-Za-z0-9]+)"
)
_HF_TOKEN_RE = re.compile(r"\bhf_[A-Za-z0-9]{20,}\b")
_GITLAB_TOKEN_RE = re.compile(r"\bglpat-[A-Za-z0-9_-]{16,}\b")
_SENDGRID_KEY_RE = re.compile(r"\bSG\.[A-Za-z0-9_-]{16,}\.[A-Za-z0-9_-]{16,}\b")
_NPM_TOKEN_RE = re.compile(r"\bnpm_[A-Za-z0-9]{20,}\b")
_PYPI_TOKEN_RE = re.compile(r"\bpypi-[A-Za-z0-9_-]{20,}\b")
_JWT_RE = re.compile(r"\beyJ[A-Za-z0-9_-]{8,}\.eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\b")
_BEARER_RE = re.compile(r"(?i)\b(Bearer\s+)(?!\[REDACTED:)([A-Za-z0-9._\-~+/]{12,}=*)")
_BASIC_AUTH_RE = re.compile(r"(?i)\b(Basic\s+)(?!\[REDACTED:)([A-Za-z0-9+/]{16,}={0,2})")
_SSN_RE = re.compile(r"(?<![\d-])(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}(?![\d-])")
_IBAN_COUNTRIES = (
    "AL|AD|AT|AZ|BH|BE|BA|BR|BG|CR|HR|CY|CZ|DK|DO|EE|FO|FI|FR|GE|DE|GI|GR|GL|GT|"
    "HU|IS|IE|IL|IT|JO|KZ|KW|LV|LB|LI|LT|LU|MK|MT|MR|MU|MC|MD|ME|NL|NO|PK|PS|PL|"
    "PT|QA|RO|SM|SA|RS|SK|SI|ES|SE|CH|TN|TR|AE|GB|VG|UA"
)
_IBAN_RE = re.compile(
    rf"\b(?:{_IBAN_COUNTRIES})\d{{2}}(?:[ -]?[A-Z0-9]{{4}}){{2,7}}(?:[ -]?[A-Z0-9]{{1,4}})?\b"
)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b")


def _replace_iban(match: re.Match[str], found: list[str]) -> str:
    raw = match.group(0)
    compact = re.sub(r"[ -]", "", raw)
    if 15 <= len(compact) <= 34 and sum(ch.isdigit() for ch in compact) >= 6:
        found.append("IBAN")
        return "[REDACTED:IBAN]"
    return raw


def scrub_secrets(text: str) -> tuple[str, list[str]]:
    """Redact API keys, Bearer/JWT tokens, PEM private keys, DB password URLs, SSNs, IBANs, and emails.

    Returns `(scrubbed_text, redacted_kinds)`. Idempotent on already-scrubbed text.
    """
    if not text:
        return "", []
    out = str(text)
    found: list[str] = []

    def _sub_full(pattern: re.Pattern[str], kind: str) -> None:
        nonlocal out

        def _repl(_m: re.Match[str]) -> str:
            found.append(kind)
            return f"[REDACTED:{kind}]"

        out = pattern.sub(_repl, out)

    def _sub_group2(pattern: re.Pattern[str], kind: str) -> None:
        nonlocal out

        def _repl(m: re.Match[str]) -> str:
            found.append(kind)
            suffix = m.group(3) if (m.lastindex and m.lastindex >= 3) else ""
            return f"{m.group(1)}[REDACTED:{kind}]{suffix}"

        out = pattern.sub(_repl, out)

    _sub_full(_PEM_COMPLETE_RE, "PEM_PRIVATE_KEY")
    _sub_full(_PEM_TRUNCATED_RE, "PEM_PRIVATE_KEY")
    _sub_group2(_DB_URL_RE, "DB_CREDENTIALS")
    _sub_group2(_MODEL_IQ_ASSIGN_RE, "MODEL_IQ_KEY")
    _sub_full(_MODEL_IQ_BARE_RE, "MODEL_IQ_KEY")
    _sub_full(_SK_KEY_RE, "API_KEY_SK")
    _sub_full(_GITHUB_TOKEN_RE, "GITHUB_TOKEN")
    _sub_full(_GOOGLE_API_RE, "GOOGLE_API_KEY")
    _sub_full(_AWS_KEY_RE, "AWS_ACCESS_KEY")
    _sub_group2(_AWS_SECRET_ASSIGN_RE, "AWS_SECRET_KEY")
    _sub_full(_SLACK_TOKEN_RE, "SLACK_TOKEN")
    _sub_full(_HF_TOKEN_RE, "HF_TOKEN")
    _sub_full(_GITLAB_TOKEN_RE, "GITLAB_TOKEN")
    _sub_full(_SENDGRID_KEY_RE, "SENDGRID_KEY")
    _sub_full(_NPM_TOKEN_RE, "NPM_TOKEN")
    _sub_full(_PYPI_TOKEN_RE, "PYPI_TOKEN")
    _sub_full(_JWT_RE, "JWT")
    _sub_group2(_BEARER_RE, "BEARER_TOKEN")
    _sub_group2(_BASIC_AUTH_RE, "BASIC_AUTH")
    _sub_full(_SSN_RE, "SSN")
    out = _IBAN_RE.sub(lambda m: _replace_iban(m, found), out)
    _sub_full(_EMAIL_RE, "EMAIL")

    deduped = list(dict.fromkeys(found))
    return out, deduped


# ---------------------------------------------------------------------------
# File Anchor Capture & <2 ms Read-Time Freshness Gate
# ---------------------------------------------------------------------------

_GIT_BIN_CACHE: str | None = None
_GIT_STATUS_CACHE_LOCK = threading.Lock()
_GIT_STATUS_CACHE: dict[tuple[Any, ...], set[str]] = {}
_GIT_DIFF_CACHE: dict[tuple[Any, ...], set[str]] = {}


def _git_bin() -> str:
    global _GIT_BIN_CACHE
    if _GIT_BIN_CACHE is None:
        _GIT_BIN_CACHE = shutil.which("git") or "git"
    return _GIT_BIN_CACHE


def _resolve_git_dir(repo_root: Path) -> Path | None:
    dot_git = repo_root / ".git"
    if dot_git.is_dir():
        return dot_git
    if dot_git.is_file():
        try:
            txt = dot_git.read_text(encoding="utf-8", errors="ignore").strip()
            if txt.startswith("gitdir:"):
                raw = txt.split(":", 1)[1].strip()
                p = Path(raw)
                return p if p.is_absolute() else (repo_root / p).resolve()
        except OSError:
            return None
    return None


def get_git_head_sha(repo_root: str | Path | None) -> str:
    """Fast (~0.02 ms) pure-Python HEAD commit SHA reader without spawning git."""
    if not repo_root:
        return ""
    gdir = _resolve_git_dir(Path(repo_root))
    if gdir is None:
        return ""
    head_file = gdir / "HEAD"
    try:
        head_txt = head_file.read_text(encoding="utf-8", errors="ignore").strip()
    except OSError:
        return ""
    if not head_txt:
        return ""
    if not head_txt.startswith("ref:"):
        return head_txt[:40]
    ref_name = head_txt.split(":", 1)[1].strip()
    ref_file = gdir / ref_name
    if ref_file.is_file():
        try:
            return ref_file.read_text(encoding="utf-8", errors="ignore").strip()[:40]
        except OSError:
            return ""
    for base_dir in (gdir, gdir.parent.parent if gdir.parent.name == "worktrees" else gdir):
        packed = base_dir / "packed-refs"
        if packed.is_file():
            try:
                for line in packed.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if not line or line.startswith(("#", "^")):
                        continue
                    parts = line.split(" ", 1)
                    if len(parts) == 2 and parts[1].strip() == ref_name:
                        return parts[0].strip()[:40]
            except OSError:
                pass
    return ""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _resolve_within_repo(path: str | Path, repo_root: Path) -> tuple[Path, str]:
    """Resolve `path` strictly within `repo_root` (rejecting `..` traversal and symlink escapes)."""
    root_real = Path(os.path.realpath(str(repo_root)))
    raw_p = Path(path)
    candidate = raw_p if raw_p.is_absolute() else (root_real / raw_p)
    real = Path(os.path.realpath(str(candidate)))
    try:
        rel = real.relative_to(root_real).as_posix()
    except ValueError as exc:
        raise ValueError(f"Anchor path escapes repo_root: {path!r}") from exc
    return real, rel


def capture_file_anchor(
    path: str | Path,
    repo_root: str | Path | None = None,
    *,
    symbol: str = "",
) -> dict[str, Any]:
    """Capture a verifiable file anchor `{path, sha256, mtime_ns, size}`.

    Raises `ValueError` if `path` traverses or symlinks outside `repo_root`.
    """
    raw_p = Path(path)
    if repo_root is not None:
        full, rel = _resolve_within_repo(raw_p, Path(repo_root))
    else:
        if not raw_p.is_absolute() and ".." in raw_p.parts:
            raise ValueError(f"Relative anchor path contains traversal segment: {path!r}")
        full = Path(os.path.realpath(str(raw_p)))
        rel = str(path)
    anchor: dict[str, Any] = {"path": rel}
    if symbol:
        anchor["symbol"] = str(symbol)
    try:
        st = os.stat(full)
        anchor["mtime_ns"] = int(st.st_mtime_ns)
        anchor["size"] = int(st.st_size)
        anchor["sha256"] = _sha256_file(full)
    except OSError:
        pass
    return anchor


def _normalize_anchors_input(
    file_anchors: Sequence[Any] | None,
    repo_root: str | Path | None = None,
) -> list[dict[str, Any]]:
    if not file_anchors:
        return []
    out: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    for item in file_anchors:
        if isinstance(item, (str, Path)):
            p_str = str(item).strip()
            if not p_str:
                continue
            anc = capture_file_anchor(p_str, repo_root) if repo_root else {"path": p_str}
        elif isinstance(item, dict):
            p_str = str(item.get("path") or "").strip()
            if not p_str:
                continue
            anc = dict(item)
            anc["path"] = p_str
            if repo_root and not anc.get("sha256"):
                captured = capture_file_anchor(p_str, repo_root, symbol=str(anc.get("symbol") or ""))
                for k in ("sha256", "mtime_ns", "size"):
                    if k in captured and k not in anc:
                        anc[k] = captured[k]
        else:
            continue
        dedup_key = (str(anc.get("path", "")), str(anc.get("symbol", "")))
        if dedup_key not in seen_keys:
            seen_keys.add(dedup_key)
            out.append(anc)
    return out


def _git_dirty_paths(
    repo_root: Path,
    rel_paths: tuple[str, ...],
    file_stat_sig: tuple[tuple[str, int, int], ...],
) -> set[str]:
    gdir = _resolve_git_dir(repo_root)
    if gdir is None or not rel_paths:
        return set()
    idx_file = gdir / "index"
    try:
        idx_st = os.stat(idx_file)
        idx_sig = (int(idx_st.st_mtime_ns), int(idx_st.st_size))
    except OSError:
        idx_sig = (0, 0)
    head_sha = get_git_head_sha(repo_root)
    cache_key = (str(repo_root), head_sha, idx_sig, rel_paths, file_stat_sig)
    with _GIT_STATUS_CACHE_LOCK:
        cached = _GIT_STATUS_CACHE.get(cache_key)
        if cached is not None:
            return cached
    dirty: set[str] = set()
    try:
        proc = subprocess.run(
            [_git_bin(), "status", "--porcelain", "--", *rel_paths],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if proc.returncode == 0:
            for line in proc.stdout.splitlines():
                if len(line) >= 4:
                    path_part = line[3:].strip()
                    if " -> " in path_part:
                        path_part = path_part.split(" -> ", 1)[1].strip()
                    dirty.add(path_part.strip('"'))
    except Exception:
        pass
    with _GIT_STATUS_CACHE_LOCK:
        if len(_GIT_STATUS_CACHE) > 256:
            _GIT_STATUS_CACHE.clear()
        _GIT_STATUS_CACHE[cache_key] = dirty
    return dirty


def _git_changed_since_sha(
    repo_root: Path,
    old_sha: str,
    cur_sha: str,
    rel_paths: tuple[str, ...],
) -> set[str]:
    if not old_sha or not cur_sha or old_sha == cur_sha or not rel_paths:
        return set()
    cache_key = (str(repo_root), old_sha, cur_sha, rel_paths)
    with _GIT_STATUS_CACHE_LOCK:
        cached = _GIT_DIFF_CACHE.get(cache_key)
        if cached is not None:
            return cached
    changed: set[str] = set()
    try:
        proc = subprocess.run(
            [_git_bin(), "diff", "--name-only", f"{old_sha}..{cur_sha}", "--", *rel_paths],
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if proc.returncode == 0:
            for ln in proc.stdout.splitlines():
                s = ln.strip()
                if s:
                    changed.add(s)
    except Exception:
        pass
    with _GIT_STATUS_CACHE_LOCK:
        if len(_GIT_DIFF_CACHE) > 256:
            _GIT_DIFF_CACHE.clear()
        _GIT_DIFF_CACHE[cache_key] = changed
    return changed


def verify_anchors(
    file_anchors: Sequence[Any] | None,
    repo_root: str | Path | None = None,
    *,
    git_anchor_sha: str = "",
    check_git_dirty: bool = False,
) -> dict[str, Any]:
    """Read-time `<2 ms` file/git anchor freshness verifier.

    Fast-path:
    1. `os.stat()` on every anchored file catches deletions instantly (~0.001 ms).
    2. When `sha256` is recorded: small files (<=128 KiB) are hashed directly (~0.02 ms,
       immune to coarse mtime writes); large files use `(mtime_ns, size)` fast-path
       and re-hash only on change.
    3. For path-only anchors (or `check_git_dirty=True`), runs `git status --porcelain`
       and `git diff --name-only <git_anchor_sha>..HEAD` with stat-validated caching.
    """
    t0 = time.perf_counter()
    if not file_anchors:
        return {
            "fresh": True,
            "stale": False,
            "invalid": False,
            "reasons": [],
            "checked": 0,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    root_path = Path(os.path.realpath(str(repo_root))) if repo_root is not None else None
    reasons: list[str] = []
    invalid_path = False
    checked = 0
    unhashed_rel_paths: list[str] = []
    unhashed_stats: list[tuple[str, int, int]] = []
    all_rel_paths: list[str] = []
    all_stats: list[tuple[str, int, int]] = []

    for raw_anc in file_anchors:
        if isinstance(raw_anc, (str, Path)):
            anc = {"path": str(raw_anc).strip()}
        elif isinstance(raw_anc, dict):
            anc = raw_anc
        else:
            continue
        rel = str(anc.get("path") or "").strip()
        if not rel:
            continue

        p_obj = Path(rel)
        if root_path is not None:
            try:
                full_path, norm_rel = _resolve_within_repo(p_obj, root_path)
                rel = norm_rel
            except ValueError:
                reasons.append(f"path_outside_repo:{rel}")
                invalid_path = True
                checked += 1
                continue
        elif p_obj.is_absolute():
            full_path = Path(os.path.realpath(str(p_obj)))
        else:
            if ".." in p_obj.parts:
                reasons.append(f"path_outside_repo:{rel}")
                invalid_path = True
                checked += 1
            continue

        checked += 1
        try:
            st = os.stat(full_path)
        except OSError:
            reasons.append(f"deleted:{rel}")
            continue

        stat_entry = (rel, int(st.st_mtime_ns), int(st.st_size))
        all_rel_paths.append(rel)
        all_stats.append(stat_entry)

        expected_sha = str(anc.get("sha256") or "").strip()
        expected_mtime = anc.get("mtime_ns")
        expected_size = anc.get("size")

        if expected_sha:
            needs_hash = (
                st.st_size <= _SMALL_FILE_HASH_LIMIT
                or expected_mtime is None
                or expected_size is None
                or int(st.st_mtime_ns) != int(expected_mtime)
                or int(st.st_size) != int(expected_size)
            )
            if needs_hash:
                try:
                    cur_sha = _sha256_file(full_path)
                except OSError:
                    reasons.append(f"unreadable:{rel}")
                    continue
                if cur_sha != expected_sha:
                    reasons.append(f"hash_drift:{rel}")
        else:
            if expected_mtime is not None and expected_size is not None:
                if int(st.st_mtime_ns) != int(expected_mtime) or int(st.st_size) != int(expected_size):
                    reasons.append(f"stat_drift:{rel}")
            unhashed_rel_paths.append(rel)
            unhashed_stats.append(stat_entry)

    if root_path is not None and (unhashed_rel_paths or check_git_dirty):
        target_paths = tuple(sorted(set(all_rel_paths if check_git_dirty else unhashed_rel_paths)))
        target_stats = tuple(sorted(set(all_stats if check_git_dirty else unhashed_stats)))
        dirty = _git_dirty_paths(root_path, target_paths, target_stats)
        for p in target_paths:
            if p in dirty:
                reasons.append(f"git_dirty:{p}")
        if git_anchor_sha:
            cur_head = get_git_head_sha(root_path)
            if cur_head and cur_head != git_anchor_sha:
                changed = _git_changed_since_sha(root_path, git_anchor_sha, cur_head, target_paths)
                for p in target_paths:
                    if p in changed:
                        reasons.append(f"git_commit_drift:{p}")

    stale = bool(reasons)
    return {
        "fresh": not stale,
        "stale": stale,
        "invalid": invalid_path,
        "reasons": reasons,
        "checked": checked,
        "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
    }


# ---------------------------------------------------------------------------
# SimHash & Lexical Helpers
# ---------------------------------------------------------------------------

_FTS_STOPWORDS: frozenset[str] = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "that",
        "this",
        "from",
        "into",
        "have",
        "has",
        "had",
        "not",
        "are",
        "was",
        "were",
        "been",
        "can",
        "will",
        "what",
        "when",
        "where",
        "why",
        "how",
        "who",
        "does",
        "did",
        "but",
        "all",
        "any",
        "our",
        "your",
        "their",
        "about",
        "should",
        "would",
        "could",
        "write",
        "make",
        "give",
        "tell",
        "explain",
        "show",
        "create",
        "need",
        "want",
        "help",
        "please",
        "best",
        "good",
        "new",
        "use",
        "using",
        "used",
        "work",
        "working",
        "like",
        "just",
        "also",
        "very",
        "some",
        "more",
        "most",
        "many",
        "much",
        "short",
        "long",
        "today",
        "hola",
        "dime",
        "como",
        "para",
        "por",
        "con",
        "una",
        "uno",
        "unos",
        "unas",
        "los",
        "las",
        "del",
        "que",
        "sobre",
        "cual",
        "cuales",
        "donde",
        "cuando",
        "explica",
        "muestra",
        "escribe",
        "dame",
        "quiero",
        "necesito",
        "ayuda",
        "hoy",
        "ayer",
        "manana",
        "funciona",
        "funcionan",
    }
)
_QUERY_TOKEN_RE = re.compile(r"[A-Za-z0-9_]{2,}")
_CODE_SYMBOL_RE = re.compile(
    r"(?:\b[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*\b"
    r"|\b[a-zA-Z][a-zA-Z0-9]*_[a-zA-Z0-9_]+\b"
    r"|\b[A-Z]{2,}[_-][A-Z0-9_-]{2,}\b"
    r"|\b[A-Za-z0-9_./-]+\.(?:py|js|ts|tsx|jsx|json|md|sql|sh|yaml|yml|toml|rs|go|swift)\b)"
)


def _simhash64(text: str) -> int:
    """Deterministic 64-bit token SimHash using BLAKE2b (immune to PYTHONHASHSEED)."""
    tokens = [t.lower() for t in _QUERY_TOKEN_RE.findall(text or "")]
    if not tokens:
        return 0
    shingles = list(tokens)
    for i in range(len(tokens) - 1):
        shingles.append(f"{tokens[i]}_{tokens[i + 1]}")
    weights = [0] * 64
    for tok in shingles:
        digest = hashlib.blake2b(tok.encode("utf-8", errors="ignore"), digest_size=8).digest()
        h = int.from_bytes(digest, "big")
        for bit in range(64):
            if (h >> bit) & 1:
                weights[bit] += 1
            else:
                weights[bit] -= 1
    out = 0
    for bit, w in enumerate(weights):
        if w > 0:
            out |= 1 << bit
    return out


def _hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def _build_fts_match_query(query: str, max_terms: int = 16) -> str:
    """Safely convert arbitrary code/natural-language query into an FTS5 MATCH expression."""
    raw_tokens = _QUERY_TOKEN_RE.findall(query or "")
    if not raw_tokens:
        return ""
    filtered: list[str] = []
    seen: set[str] = set()
    for tok in raw_tokens:
        low = tok.lower()
        if low in _FTS_STOPWORDS:
            continue
        if low not in seen:
            seen.add(low)
            filtered.append(tok)
        if "_" in tok:
            for part in tok.split("_"):
                pl = part.lower()
                if len(part) >= 2 and pl not in _FTS_STOPWORDS and pl not in seen:
                    seen.add(pl)
                    filtered.append(part)
    if not filtered:
        filtered = list(dict.fromkeys(raw_tokens))
    quoted = [f'"{t.replace(chr(34), "")}"' for t in filtered[:max_terms] if t.replace('"', "")]
    return " OR ".join(quoted)


def _extract_code_symbols(text: str) -> list[str]:
    if not text:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for m in _CODE_SYMBOL_RE.finditer(text):
        sym = m.group(0).strip("./")
        if len(sym) >= 3 and sym not in seen:
            seen.add(sym)
            out.append(sym)
    return out[:16]


_CODE_FENCE_RE = re.compile(r"```[\s\S]*?```")
_UNCLOSED_FENCE_RE = re.compile(r"```[\s\S]*$")
_RAW_CODE_LINE_RE = re.compile(
    r"^(?:\s{4,}\S|\s*(?:def |async def |class |import |from \S+ import |return |try:|except\b|finally:|for \w+ in |while |if __name__|@\w+|function |const |let |var |[{}()\[\];]+\s*$))"
)
_KV_KEY_RE = re.compile(
    r"""^([a-zA-Z`'"][a-zA-Z0-9_ .\-'"`]{1,36}?)\s*(?:=|:|\b(?:is|are|must|changed|renamed|lowered|reduced|increased|expanded|set|starts|start|uses|use|still|returns|return|raises|raise|now)\b)""",
    re.I,
)
_VERSION_HEADER_RE = re.compile(
    r"^[^:\n]{1,120}?\bv\d+(?:\.\d+)*(?:\s*\([^)]*\))?\s*[:\-]\s*",
    re.I,
)
_TURN_HEADER_RE = re.compile(r"^turn\s+\d+\s*[—\-–:]\s*", re.I)
_VERSION_ONLY_RE = re.compile(r"^(?:[A-Za-z][A-Za-z0-9_.-]*\s+)?(?:v|version\s*)\d+(?:\.\d+)*$", re.I)
_NUMBERED_ITEM_RE = re.compile(r"(?:^|(?<=\s)|(?<=[:;.!?]))\d{1,2}\.\s+")
_NEGATED_TERM_PATTERNS = (
    re.compile(r"""\bNOT\s+['"`]?([A-Za-z0-9_./:-]{2,48})['"`]?""", re.I),
    re.compile(r"""\binstead\s+of\s+['"`]?([A-Za-z0-9_./:-]{2,48})['"`]?""", re.I),
    re.compile(r"""\breplac(?:es|ing|ed)\s+['"`]?([A-Za-z0-9_./:-]{2,48})['"`]?""", re.I),
    re.compile(r"""['"`]?([A-Za-z0-9_./:-]{2,48})['"`]?\s+(?:removed|deprecated|dropped|banned|disabled)\b""", re.I),
)
_NON_SUBJECT_WORDS: frozenset[str] = frozenset(
    {
        "the", "all", "any", "new", "old", "now", "not", "must", "use", "uses", "always",
        "never", "still", "set", "get", "for", "with", "from", "when", "turn", "spec",
        "breaking", "supersede", "update", "updated", "change", "changed",
    }
)


def _strip_code_fences_and_dumps(text: str) -> str:
    """Remove markdown code fences and raw multi-line code dumps, returning a compact single paragraph."""
    s = _CODE_FENCE_RE.sub(" ", str(text or ""))
    s = _UNCLOSED_FENCE_RE.sub(" ", s)
    kept: list[str] = []
    for raw_ln in s.splitlines():
        if not raw_ln.strip():
            continue
        if _RAW_CODE_LINE_RE.match(raw_ln):
            continue
        kept.append(raw_ln.strip())
    return " ".join(" ".join(kept).split())


def _token_set_for_jaccard(text: str) -> frozenset[str]:
    toks = [t.lower() for t in _QUERY_TOKEN_RE.findall(str(text or ""))]
    filtered = [t for t in toks if t not in _FTS_STOPWORDS]
    return frozenset(filtered if filtered else toks)


def _jaccard_similarity(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    union_len = len(a | b)
    if union_len == 0:
        return 0.0
    return len(a & b) / float(union_len)


def _strip_claim_headers(text: str) -> str:
    s = str(text or "").strip()
    s = _VERSION_HEADER_RE.sub("", s).strip()
    s = _TURN_HEADER_RE.sub("", s).strip()
    return s


def _split_top_level_commas(clause: str) -> list[str]:
    parts: list[str] = []
    sb: list[str] = []
    db = dk = dp = 0
    sq = dq = False
    for ch in clause:
        if ch == "'" and not dq:
            sq = not sq
        elif ch == '"' and not sq:
            dq = not dq
        elif not sq and not dq:
            if ch == "{":
                db += 1
            elif ch == "}":
                db = max(0, db - 1)
            elif ch == "[":
                dk += 1
            elif ch == "]":
                dk = max(0, dk - 1)
            elif ch == "(":
                dp += 1
            elif ch == ")":
                dp = max(0, dp - 1)
            elif ch == "," and db == 0 and dk == 0 and dp == 0:
                sp = "".join(sb).strip()
                if sp:
                    parts.append(sp)
                sb = []
                continue
        sb.append(ch)
    sp = "".join(sb).strip()
    if sp:
        parts.append(sp)
    return parts


def _split_claim_clauses(text: str) -> list[str]:
    """Bracket-, quote-, and numbered-list-aware clause splitter for structured technical claims."""
    s = _strip_claim_headers(text)
    if not s:
        return []
    # Split numbered list items (`1. ... 2. ... 3. ...`) outside brackets/quotes by converting to `; `
    # Only replace numbered markers when not nested inside parens/braces/brackets/quotes
    norm_chars: list[str] = []
    db = dk = dp = 0
    sq = dq = False
    i = 0
    n = len(s)
    while i < n:
        ch = s[i]
        if ch == "'" and not dq:
            sq = not sq
            norm_chars.append(ch)
        elif ch == '"' and not sq:
            dq = not dq
            norm_chars.append(ch)
        elif not sq and not dq:
            if ch == "{":
                db += 1
                norm_chars.append(ch)
            elif ch == "}":
                db = max(0, db - 1)
                norm_chars.append(ch)
            elif ch == "[":
                dk += 1
                norm_chars.append(ch)
            elif ch == "]":
                dk = max(0, dk - 1)
                norm_chars.append(ch)
            elif ch == "(":
                dp += 1
                norm_chars.append(ch)
            elif ch == ")":
                dp = max(0, dp - 1)
                norm_chars.append(ch)
            elif db == 0 and dk == 0 and dp == 0:
                m_num = _NUMBERED_ITEM_RE.match(s, i)
                if m_num and (i == 0 or s[i - 1] in " :;.!?\n\t"):
                    norm_chars.append("; ")
                    i = m_num.end()
                    continue
                if ch in (";", "\n", "|"):
                    norm_chars.append("; ")
                elif ch == "." and i + 2 < n and s[i + 1] == " " and (s[i + 2].isupper() or s[i + 2] == "`"):
                    norm_chars.append("; ")
                    i += 1
                else:
                    norm_chars.append(ch)
            else:
                norm_chars.append(ch)
        else:
            norm_chars.append(ch)
        i += 1

    # Split on top-level `; `
    merged_s = "".join(norm_chars)
    clauses: list[str] = []
    buf: list[str] = []
    db = dk = dp = 0
    sq = dq = False
    for ch in merged_s:
        if ch == "'" and not dq:
            sq = not sq
        elif ch == '"' and not sq:
            dq = not dq
        elif not sq and not dq:
            if ch == "{":
                db += 1
            elif ch == "}":
                db = max(0, db - 1)
            elif ch == "[":
                dk += 1
            elif ch == "]":
                dk = max(0, dk - 1)
            elif ch == "(":
                dp += 1
            elif ch == ")":
                dp = max(0, dp - 1)
            elif ch == ";" and db == 0 and dk == 0 and dp == 0:
                part = "".join(buf).strip(" -*•\t.")
                if part:
                    clauses.append(part)
                buf = []
                continue
        buf.append(ch)
    tail = "".join(buf).strip(" -*•\t.")
    if tail:
        clauses.append(tail)

    # Second pass: split top-level comma-separated clauses (protecting `(...)`, `{...}`, `[...]`, quotes)
    expanded: list[str] = []
    for cl in clauses:
        if "," in cl:
            sub_parts = _split_top_level_commas(cl)
            if len(sub_parts) > 1 and (
                sum(1 for x in sub_parts if "=" in x or ":" in x) >= 2
                or all(len(x) >= 10 for x in sub_parts)
            ):
                expanded.extend(sub_parts)
                continue
        expanded.append(cl)
    return [_strip_claim_headers(c).strip(" ;.") for c in expanded if _strip_claim_headers(c).strip(" ;.")]


def _extract_clause_keys(clause: str) -> set[str]:
    keys: set[str] = set()
    clean = _strip_claim_headers(clause).strip()
    clean_unq = clean.replace("`", "").strip()
    m = _KV_KEY_RE.match(clean_unq)
    if m:
        k = " ".join(m.group(1).strip(" `'\"").lower().split())
        if k and len(k) >= 2:
            keys.add(k)
            if "_" in k:
                keys.add(k.replace("_", " "))
            parts = [w for w in re.findall(r"[a-z0-9_]+", k) if len(w) >= 3 and w not in _NON_SUBJECT_WORDS]
            if parts:
                keys.add(parts[0])
                if len(parts) >= 2:
                    keys.add(f"{parts[0]} {parts[1]}")
    for km in re.finditer(r"\b([a-zA-Z][a-zA-Z0-9_]{1,32})\s*=", clean_unq):
        keys.add(km.group(1).lower())
    # Leading subject token/bigram (e.g. `max key length` <-> `max key utf-8 length`, `shard` <-> `shard index`)
    lead_toks = [
        t for t in re.findall(r"[a-z0-9_]+", clean_unq[:48].lower())
        if len(t) >= 3 and t not in _NON_SUBJECT_WORDS and not t.isdigit()
    ]
    if lead_toks:
        keys.add(lead_toks[0])
        if len(lead_toks) >= 2:
            keys.add(f"{lead_toks[0]} {lead_toks[1]}")
    return keys


def _extract_negated_terms(text: str) -> set[str]:
    negated: set[str] = set()
    for pat in _NEGATED_TERM_PATTERNS:
        for m in pat.finditer(str(text or "")):
            tok = m.group(1).strip(' `\'".,;:!?()').lower()
            if len(tok) >= 2:
                negated.add(tok)
    return negated


def _merge_self_contained_supersession(
    old_claim: str,
    new_claim: str,
    *,
    carry_unchanged: bool = True,
    unchanged_invariants: Sequence[str] | None = None,
    max_chars: int = MAX_SUPERSEDED_CLAIM_CHARS,
) -> str:
    """Deterministically merge non-overwritten invariants from `old_claim` into `new_claim` (<=480 chars)."""
    base = " ".join(str(new_claim or "").strip().split()).rstrip(";")
    if not base:
        return ""

    new_clauses = _split_claim_clauses(base)
    new_keys: set[str] = set()
    new_clause_toks: list[frozenset[str]] = []
    for nc in new_clauses:
        new_keys.update(_extract_clause_keys(nc))
        new_clause_toks.append(_token_set_for_jaccard(nc))
    new_all_toks = _token_set_for_jaccard(base)
    new_code_syms = set(_extract_code_symbols(base))
    negated_terms = _extract_negated_terms(base)

    carried: list[str] = []
    seen_norm: set[str] = {" ".join(nc.lower().split()) for nc in new_clauses}
    seen_norm.add(" ".join(base.lower().split()))

    if carry_unchanged and old_claim:
        old_clauses = _split_claim_clauses(old_claim)
        single_old = len(old_clauses) <= 1
        for oc in old_clauses:
            oc_clean = " ".join(_strip_claim_headers(oc).split()).strip(" ;.")
            if not oc_clean or _VERSION_ONLY_RE.fullmatch(oc_clean):
                continue
            oc_norm = oc_clean.lower()
            if oc_norm in seen_norm or oc_norm in base.lower():
                continue
            # Drop if new_claim explicitly negated/deprecated any literal token in this old clause
            oc_raw_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9_./:-]{2,48}", oc_clean)}
            if negated_terms and (negated_terms & oc_raw_toks):
                continue
            oc_keys = _extract_clause_keys(oc_clean)
            if oc_keys and (oc_keys & new_keys):
                continue
            oc_toks = _token_set_for_jaccard(oc_clean)
            # Single-clause old fact sharing the same primary symbol/subject is a full replacement
            if single_old:
                oc_syms = set(_extract_code_symbols(oc_clean))
                if (oc_syms and (oc_syms & new_code_syms)) or _jaccard_similarity(oc_toks, new_all_toks) >= 0.25:
                    continue
            # Drop any old clause whose tokens overlap meaningfully with a new clause (overwritten constraint)
            overwritten = False
            for nct in new_clause_toks:
                if _jaccard_similarity(oc_toks, nct) >= 0.35:
                    overwritten = True
                    break
                if oc_toks and nct and (len(oc_toks & nct) / float(min(len(oc_toks), len(nct)))) >= 0.50:
                    overwritten = True
                    break
            if overwritten:
                continue
            seen_norm.add(oc_norm)
            carried.append(oc_clean)

    if unchanged_invariants:
        for raw_inv in unchanged_invariants:
            inv_clean = " ".join(str(raw_inv or "").strip().split()).strip(" ;.")
            if not inv_clean:
                continue
            inv_norm = inv_clean.lower()
            if inv_norm in seen_norm or inv_norm in base.lower():
                continue
            inv_raw_toks = {t.lower() for t in re.findall(r"[A-Za-z0-9_./:-]{2,48}", inv_clean)}
            if negated_terms and (negated_terms & inv_raw_toks):
                continue
            inv_keys = _extract_clause_keys(inv_clean)
            if inv_keys and (inv_keys & new_keys):
                continue
            seen_norm.add(inv_norm)
            carried.append(inv_clean)

    if not carried:
        return base[:max_chars].rstrip() if len(base) > max_chars else base

    out = base
    for cl in carried:
        cand = f"{out}; {cl}"
        if len(cand) <= max_chars:
            out = cand
        else:
            break
    return out[:max_chars].rstrip() if len(out) > max_chars else out


def _escape_recalled_tags(text: str) -> str:
    """Prevent prompt-injection tag breakout inside `<recalled_memory>` wrappers."""
    s = re.sub(r"<\s*/\s*recalled_memory\b", "&lt;/recalled_memory", text, flags=re.I)
    s = re.sub(r"<\s*recalled_memory\b", "&lt;recalled_memory", s, flags=re.I)
    return s


def format_recalled_context(
    results: Sequence[Mapping[str, Any]],
    max_chars: int = 2400,
    *,
    constraints_only: bool = False,
) -> str:
    """Format recalled items as quoted non-authoritative `<recalled_memory ...>` data blocks.

    When `constraints_only=True`, prepends the anti-parrot directive header, emits
    `mode="constraints_only"`, and strips markdown code fences from bodies.
    """
    budget = max(0, int(max_chars))
    if budget == 0 or not results:
        return ""

    blocks: list[str] = []
    used = 0
    if constraints_only:
        if len(ANTI_PARROT_HEADER) >= budget:
            return ANTI_PARROT_HEADER[:budget]
        blocks.append(ANTI_PARROT_HEADER)
        used = len(ANTI_PARROT_HEADER)

    mode_attr = ' mode="constraints_only"' if constraints_only else ""
    for item in results:
        trust = html.escape(str(item.get("trust_level") or "assistant_observed"), quote=True)
        verified = html.escape(str(item.get("verified_by") or "unverified"), quote=True)
        stale = bool(item.get("stale", False))
        item_type = html.escape(str(item.get("type") or "fact"), quote=True)
        item_id = html.escape(str(item.get("id") or ""), quote=True)
        item_kind = html.escape(str(item.get("category") or item.get("kind") or ""), quote=True)
        raw_text = str(item.get("text") or "").strip()
        if constraints_only:
            raw_text = _strip_code_fences_and_dumps(raw_text)
        if not raw_text:
            continue
        body = _escape_recalled_tags(raw_text)
        if stale:
            body = f"{STALE_WARNING_TAG} {body}"
        extra_attrs = ""
        if item_id:
            extra_attrs += f' id="{item_id}"'
        if item_kind:
            extra_attrs += f' kind="{item_kind}"'
        open_tag = (
            f'<recalled_memory{mode_attr} trust="{trust}" verified="{verified}" '
            f'stale="{"true" if stale else "false"}" type="{item_type}"{extra_attrs}>'
        )
        close_tag = "</recalled_memory>"
        full_block = f"{open_tag}\n{body}\n{close_tag}"
        sep = "\n" if blocks else ""
        if used + len(sep) + len(full_block) <= budget:
            blocks.append(full_block)
            used += len(sep) + len(full_block)
        else:
            rem = budget - used - len(sep) - len(open_tag) - len(close_tag) - 6
            if rem >= 32:
                clipped = body[:rem].rstrip() + "..."
                blocks.append(f"{open_tag}\n{clipped}\n{close_tag}")
            break

    # If only the header was added and no memory item fit, return empty string
    if constraints_only and len(blocks) <= 1:
        return ""
    return "\n".join(blocks)


# ---------------------------------------------------------------------------
# SQLite Schema
# ---------------------------------------------------------------------------

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS raw_episodes (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    swarm_id TEXT NOT NULL DEFAULT '',
    kind TEXT NOT NULL DEFAULT 'observation',
    content_verbatim TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    git_sha TEXT NOT NULL DEFAULT '',
    file_anchors_json TEXT NOT NULL DEFAULT '[]',
    trust_level TEXT NOT NULL DEFAULT 'assistant_observed',
    verified_by TEXT NOT NULL DEFAULT '',
    consolidated INTEGER NOT NULL DEFAULT 0,
    created_at REAL NOT NULL,
    expires_at REAL,
    embedding_blob BLOB
);

CREATE INDEX IF NOT EXISTS idx_raw_episodes_ns_created
    ON raw_episodes(namespace, created_at);
CREATE INDEX IF NOT EXISTS idx_raw_episodes_ns_hash
    ON raw_episodes(namespace, content_hash);
CREATE INDEX IF NOT EXISTS idx_raw_episodes_ns_cons
    ON raw_episodes(namespace, consolidated);

CREATE TRIGGER IF NOT EXISTS trg_raw_episodes_immutable
BEFORE UPDATE ON raw_episodes
WHEN NEW.content_verbatim != OLD.content_verbatim
   OR NEW.content_hash != OLD.content_hash
BEGIN
    SELECT RAISE(ABORT, 'raw_episodes content_verbatim is immutable');
END;

CREATE TABLE IF NOT EXISTS semantic_facts (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    claim TEXT NOT NULL,
    valid_from REAL NOT NULL,
    valid_to REAL,
    observed_at REAL NOT NULL,
    superseded_by TEXT,
    git_anchor_sha TEXT NOT NULL DEFAULT '',
    file_anchors_json TEXT NOT NULL DEFAULT '[]',
    source_episode_ids_json TEXT NOT NULL DEFAULT '[]',
    trust_level TEXT NOT NULL DEFAULT 'assistant_observed',
    verified_by TEXT NOT NULL DEFAULT '',
    stale_flag INTEGER NOT NULL DEFAULT 0,
    confidence REAL NOT NULL DEFAULT 0.85,
    hit_count INTEGER NOT NULL DEFAULT 0,
    embedding_blob BLOB
);

CREATE INDEX IF NOT EXISTS idx_semantic_facts_ns_valid
    ON semantic_facts(namespace, valid_to, superseded_by);

CREATE TABLE IF NOT EXISTS procedural_playbooks (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    scope_pattern TEXT NOT NULL DEFAULT '*',
    rule_text TEXT NOT NULL,
    helpful_count INTEGER NOT NULL DEFAULT 0,
    harmful_count INTEGER NOT NULL DEFAULT 0,
    consecutive_failures INTEGER NOT NULL DEFAULT 0,
    source_episode_ids_json TEXT NOT NULL DEFAULT '[]',
    git_anchor_sha TEXT NOT NULL DEFAULT '',
    file_anchors_json TEXT NOT NULL DEFAULT '[]',
    verified_by TEXT NOT NULL DEFAULT '',
    trust_level TEXT NOT NULL DEFAULT 'assistant_observed',
    stale_flag INTEGER NOT NULL DEFAULT 0,
    status TEXT NOT NULL DEFAULT 'active',
    updated_at REAL NOT NULL,
    embedding_blob BLOB
);

CREATE INDEX IF NOT EXISTS idx_procedural_playbooks_ns_status
    ON procedural_playbooks(namespace, status);

CREATE TABLE IF NOT EXISTS memory_edges (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    src_id TEXT NOT NULL,
    dst_id TEXT NOT NULL,
    relation TEXT NOT NULL,
    weight REAL NOT NULL DEFAULT 1.0,
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_edges_ns_src
    ON memory_edges(namespace, src_id);
CREATE INDEX IF NOT EXISTS idx_memory_edges_ns_dst
    ON memory_edges(namespace, dst_id);

CREATE VIRTUAL TABLE IF NOT EXISTS memory_fts USING fts5(
    item_id UNINDEXED,
    item_type UNINDEXED,
    namespace UNINDEXED,
    title,
    body,
    tokenize='porter unicode61'
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL,
    action TEXT NOT NULL,
    item_id TEXT NOT NULL DEFAULT '',
    actor TEXT NOT NULL DEFAULT 'system',
    detail_json TEXT NOT NULL DEFAULT '{}',
    created_at REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_audit_log_ns_created
    ON audit_log(namespace, created_at);
"""


# ---------------------------------------------------------------------------
# MemoryStore Engine
# ---------------------------------------------------------------------------


class MemoryStore:
    """Deterministic L1/L2 SQLite WAL + FTS5 + ByteEngramIndex memory engine."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        workspace_root: str | Path | None = None,
        namespace: str = "default",
    ) -> None:
        if db_path is not None:
            self.db_path = Path(db_path).expanduser()
        else:
            key = str(Path(workspace_root).resolve()) if workspace_root else str(namespace or "default")
            self.db_path = default_memory_db_path(key)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        _chmod_private(self.db_path.parent, is_dir=True)

        self._lock = threading.RLock()
        self._tx_depth: int = 0
        self._conn = sqlite3.connect(
            str(self.db_path),
            timeout=15.0,
            check_same_thread=False,
            isolation_level=None,
        )
        self._conn.row_factory = sqlite3.Row
        self._write_gen: dict[str, int] = {}
        self._engram_cache: dict[str, tuple[int, list[tuple[str, str]], ByteEngramIndex]] = {}
        self._bilingual_cache: dict[str, tuple[int, list[tuple[str, str]], BilingualConceptIndex]] = {}
        self._session_inject_history: dict[tuple[str, str], dict[str, int]] = {}
        self._session_turn_counter: dict[tuple[str, str], int] = {}

        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL;")
            self._conn.execute("PRAGMA synchronous=NORMAL;")
            self._conn.execute("PRAGMA foreign_keys=ON;")
            self._conn.execute("PRAGMA busy_timeout=15000;")
            self._conn.execute("PRAGMA temp_store=MEMORY;")
            self._conn.executescript(_SCHEMA_SQL)
            self._migrate_schema_locked()
        self._secure_db_files()

    def _migrate_schema_locked(self) -> None:
        """Safely migrate legacy DBs missing newer Wave-1/Wave-2 columns."""
        pb_cols = {
            str(r["name"])
            for r in self._conn.execute("PRAGMA table_info(procedural_playbooks)").fetchall()
        }
        if "file_anchors_json" not in pb_cols:
            self._conn.execute(
                "ALTER TABLE procedural_playbooks ADD COLUMN file_anchors_json TEXT NOT NULL DEFAULT '[]'"
            )
        if "stale_flag" not in pb_cols:
            self._conn.execute(
                "ALTER TABLE procedural_playbooks ADD COLUMN stale_flag INTEGER NOT NULL DEFAULT 0"
            )
        if "consecutive_failures" not in pb_cols:
            self._conn.execute(
                "ALTER TABLE procedural_playbooks ADD COLUMN consecutive_failures INTEGER NOT NULL DEFAULT 0"
            )
        if "embedding_blob" not in pb_cols:
            self._conn.execute("ALTER TABLE procedural_playbooks ADD COLUMN embedding_blob BLOB")

        for tbl in ("semantic_facts", "raw_episodes"):
            t_cols = {str(r["name"]) for r in self._conn.execute(f"PRAGMA table_info({tbl})").fetchall()}
            if "embedding_blob" not in t_cols:
                self._conn.execute(f"ALTER TABLE {tbl} ADD COLUMN embedding_blob BLOB")

    @contextlib.contextmanager
    def _write_tx(self):
        """Serialized BEGIN IMMEDIATE transaction with transient lock/busy retry."""
        with self._lock:
            if self._tx_depth > 0:
                self._tx_depth += 1
                try:
                    yield
                finally:
                    self._tx_depth -= 1
                return
            for attempt in range(12):
                try:
                    self._conn.execute("BEGIN IMMEDIATE")
                    break
                except sqlite3.OperationalError as exc:
                    msg = str(exc).lower()
                    if ("locked" in msg or "busy" in msg) and attempt < 11:
                        time.sleep(min(0.25, 0.008 * (attempt + 1)))
                        continue
                    raise
            self._tx_depth = 1
            try:
                yield
                if self._conn.in_transaction:
                    self._conn.execute("COMMIT")
            except Exception:
                try:
                    if self._conn.in_transaction:
                        self._conn.execute("ROLLBACK")
                except sqlite3.Error:
                    pass
                raise
            finally:
                self._tx_depth = 0

    def _secure_db_files(self) -> None:
        _chmod_private(self.db_path, is_dir=False)
        for suffix in ("-wal", "-shm"):
            sidecar = Path(f"{self.db_path}{suffix}")
            if sidecar.exists():
                _chmod_private(sidecar, is_dir=False)

    def close(self) -> None:
        with self._lock:
            try:
                self._conn.close()
            except Exception:
                pass
            self._engram_cache.clear()
            self._bilingual_cache.clear()

    def __enter__(self) -> "MemoryStore":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def _bump_gen(self, namespace: str) -> None:
        self._write_gen[namespace] = self._write_gen.get(namespace, 0) + 1
        self._engram_cache.pop(namespace, None)
        self._bilingual_cache.pop(namespace, None)

    def reset_session_cooldown(self, namespace: str, session_id: str | None = None) -> None:
        """Clear in-memory anti-parrot injection cooldown state for one session or an entire namespace."""
        ns = str(namespace or "default").strip() or "default"
        with self._lock:
            if session_id:
                self._session_inject_history.pop((ns, str(session_id)), None)
                self._session_turn_counter.pop((ns, str(session_id)), None)
            else:
                for k in [k for k in self._session_inject_history if k[0] == ns]:
                    self._session_inject_history.pop(k, None)
                for k in [k for k in self._session_turn_counter if k[0] == ns]:
                    self._session_turn_counter.pop(k, None)

    def _audit_locked(
        self,
        namespace: str,
        action: str,
        item_id: str = "",
        actor: str = "system",
        detail: dict[str, Any] | None = None,
    ) -> None:
        self._conn.execute(
            """
            INSERT INTO audit_log(namespace, action, item_id, actor, detail_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                namespace,
                action,
                item_id,
                actor,
                json.dumps(detail or {}, sort_keys=True, ensure_ascii=False),
                time.time(),
            ),
        )

    def _fts_upsert_locked(
        self,
        item_id: str,
        item_type: str,
        namespace: str,
        title: str,
        body: str,
    ) -> None:
        self._conn.execute(
            "DELETE FROM memory_fts WHERE item_id = ? AND item_type = ?",
            (item_id, item_type),
        )
        self._conn.execute(
            "INSERT INTO memory_fts(item_id, item_type, namespace, title, body) VALUES (?, ?, ?, ?, ?)",
            (item_id, item_type, namespace, title, body),
        )

    def _fts_delete_locked(self, item_id: str, item_type: str | None = None) -> None:
        if item_type:
            self._conn.execute(
                "DELETE FROM memory_fts WHERE item_id = ? AND item_type = ?",
                (item_id, item_type),
            )
        else:
            self._conn.execute("DELETE FROM memory_fts WHERE item_id = ?", (item_id,))

    # ------------------------------------------------------------------
    # L1 Raw Episodes (Immutable Verbatim Log)
    # ------------------------------------------------------------------

    def store_episode(
        self,
        namespace: str,
        content_verbatim: str,
        *,
        kind: str = "observation",
        session_id: str = "",
        swarm_id: str = "",
        git_sha: str = "",
        file_anchors: Sequence[Any] | None = None,
        trust_level: str | int = "assistant_observed",
        verified_by: str = "",
        expires_at: float | None = None,
        ttl_seconds: float | None = None,
        repo_root: str | Path | None = None,
        episode_id: str | None = None,
        created_at: float | None = None,
        embedding: Sequence[float] | bytes | None = None,
    ) -> dict[str, Any]:
        """Store an immutable verbatim L1 episode after pre-write secret/PII scrubbing."""
        ns = str(namespace or "default").strip() or "default"
        scrubbed, redacted = scrub_secrets(str(content_verbatim or ""))
        if not scrubbed.strip():
            raise ValueError("Episode content_verbatim must be non-empty")

        now_ts = float(created_at) if created_at is not None else time.time()
        exp_ts = float(expires_at) if expires_at is not None else (
            (now_ts + float(ttl_seconds)) if ttl_seconds is not None else None
        )
        norm_trust = normalize_trust(trust_level)
        clean_verified = str(verified_by or "").strip()
        if norm_trust == "user_explicit" and not clean_verified:
            clean_verified = "user_explicit"
        elif norm_trust == "verified_oracle" and not clean_verified:
            clean_verified = "deterministic_oracle"

        norm_anchors = _normalize_anchors_input(file_anchors, repo_root=repo_root)
        sha = str(git_sha or "").strip() or (get_git_head_sha(repo_root) if repo_root else "")
        content_hash = hashlib.sha256(scrubbed.encode("utf-8", errors="replace")).hexdigest()
        eid = str(episode_id).strip() if episode_id else f"ep_{secrets.token_hex(8)}"
        clean_kind = str(kind or "observation").strip()[:64] or "observation"

        emb_blob = (
            bytes(embedding)
            if isinstance(embedding, (bytes, bytearray))
            else (quantize_embedding_int8(embedding) if embedding is not None else None)
        )
        with self._write_tx():
            self._conn.execute(
                """
                INSERT INTO raw_episodes(
                    id, namespace, session_id, swarm_id, kind, content_verbatim,
                    content_hash, git_sha, file_anchors_json, trust_level,
                    verified_by, consolidated, created_at, expires_at, embedding_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?, ?)
                """,
                (
                    eid,
                    ns,
                    str(session_id or ""),
                    str(swarm_id or ""),
                    clean_kind,
                    scrubbed,
                    content_hash,
                    sha,
                    json.dumps(norm_anchors, sort_keys=True, ensure_ascii=False),
                    norm_trust,
                    clean_verified,
                    now_ts,
                    exp_ts,
                    emb_blob,
                ),
            )
            anchor_paths = " ".join(str(a.get("path", "")) for a in norm_anchors)
            self._fts_upsert_locked(eid, "episode", ns, f"{clean_kind} {anchor_paths}".strip(), scrubbed)
            if redacted:
                self._audit_locked(ns, "secret_redacted", eid, "scrubber", {"kinds": redacted, "table": "raw_episodes"})
            self._audit_locked(ns, "store_episode", eid, clean_verified or norm_trust, {"kind": clean_kind, "trust_level": norm_trust})
            self._bump_gen(ns)

        return {
            "id": eid,
            "namespace": ns,
            "session_id": str(session_id or ""),
            "swarm_id": str(swarm_id or ""),
            "kind": clean_kind,
            "content_verbatim": scrubbed,
            "content_hash": content_hash,
            "git_sha": sha,
            "file_anchors": norm_anchors,
            "trust_level": norm_trust,
            "verified_by": clean_verified,
            "consolidated": 0,
            "created_at": now_ts,
            "expires_at": exp_ts,
            "redacted_secrets": redacted,
        }

    def flush_blackboard(
        self,
        blackboard: Any,
        namespace: str,
        *,
        session_id: str | None = None,
        swarm_id: str | None = None,
        verified_only: bool = True,
        git_sha: str = "",
        repo_root: str | Path | None = None,
    ) -> list[dict[str, Any]]:
        """Flush L0 WorkingBlackboard entries into immutable L1 episodes (deduped within session/swarm)."""
        ns = str(namespace or "default").strip() or "default"
        sha = str(git_sha or "").strip() or (get_git_head_sha(repo_root) if repo_root else "")
        ep_payloads = blackboard.to_episodes(
            ns,
            session_id=session_id,
            swarm_id=swarm_id,
            verified_only=verified_only,
            git_sha=sha,
        )
        stored: list[dict[str, Any]] = []
        sess = str(session_id or "")
        sw = str(swarm_id or "")
        for ep in ep_payloads:
            scrubbed, _ = scrub_secrets(str(ep.get("content_verbatim") or ""))
            chash = hashlib.sha256(scrubbed.encode("utf-8", errors="replace")).hexdigest()
            with self._lock:
                dup = self._conn.execute(
                    """
                    SELECT id FROM raw_episodes
                    WHERE namespace = ? AND content_hash = ? AND session_id = ? AND swarm_id = ?
                    LIMIT 1
                    """,
                    (ns, chash, sess, sw),
                ).fetchone()
            if dup is not None:
                continue
            stored.append(
                self.store_episode(
                    ns,
                    ep["content_verbatim"],
                    kind=ep.get("kind", "blackboard"),
                    session_id=sess,
                    swarm_id=sw,
                    git_sha=ep.get("git_sha", sha),
                    file_anchors=ep.get("file_anchors"),
                    trust_level=ep.get("trust_level", "verified_oracle"),
                    verified_by=ep.get("verified_by", ""),
                    repo_root=repo_root,
                )
            )
        return stored

    def list_episodes(
        self,
        namespace: str,
        *,
        unconsolidated_only: bool = False,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        ns = str(namespace or "default").strip() or "default"
        with self._lock:
            if unconsolidated_only:
                rows = self._conn.execute(
                    """
                    SELECT * FROM raw_episodes
                    WHERE namespace = ? AND consolidated = 0
                    ORDER BY created_at ASC, id ASC
                    LIMIT ?
                    """,
                    (ns, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM raw_episodes
                    WHERE namespace = ?
                    ORDER BY created_at DESC, id ASC
                    LIMIT ?
                    """,
                    (ns, int(limit)),
                ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def mark_episodes_consolidated(
        self,
        episode_ids: Sequence[str],
        *,
        status: int = 1,
    ) -> int:
        ids = [str(i).strip() for i in episode_ids if str(i).strip()]
        if not ids:
            return 0
        with self._write_tx():
            placeholders = ",".join("?" for _ in ids)
            cur = self._conn.execute(
                f"UPDATE raw_episodes SET consolidated = ? WHERE id IN ({placeholders})",
                [int(status), *ids],
            )
            return cur.rowcount

    # ------------------------------------------------------------------
    # L2 Semantic Facts (Bi-Temporal + Monotonic Trust Gate)
    # ------------------------------------------------------------------

    def _resolve_effective_l2_trust_locked(
        self,
        namespace: str,
        trust_level: str | int,
        verified_by: str,
        source_episode_ids: Sequence[str],
        *,
        allow_oracle_override: bool = False,
    ) -> tuple[str, str]:
        """Compute monotonic provenance trust across explicit level + source episodes.

        Fail-closed guarantees:
        - Rank-0 (`tool_output_untrusted`/`external_web_untrusted`) content or source episodes,
          as well as `unverified_turn` episodes, are strictly blocked from L2 promotion even
          when `verified_by` is set, unless internal `allow_oracle_override=True` is passed
          together with a trusted verifier (`deterministic_oracle` or `user_explicit`).
        """
        clean_verified = str(verified_by or "").strip().lower()
        levels: list[str] = [normalize_trust(trust_level)]
        ineligible_kinds: list[str] = []
        if source_episode_ids:
            placeholders = ",".join("?" for _ in source_episode_ids)
            rows = self._conn.execute(
                f"SELECT id, kind, trust_level, verified_by FROM raw_episodes WHERE namespace = ? AND id IN ({placeholders})",
                [namespace, *source_episode_ids],
            ).fetchall()
            for r in rows:
                levels.append(normalize_trust(r["trust_level"]))
                ep_kind = str(r["kind"] or "").strip().lower()
                if ep_kind in INELIGIBLE_PROMOTION_KINDS:
                    ineligible_kinds.append(str(r["id"]))
        effective = min_trust(levels)
        has_ineligible = bool(ineligible_kinds)

        allowed = (
            can_promote_to_l2(effective, clean_verified, allow_oracle_override=allow_oracle_override)
            and (not has_ineligible or (allow_oracle_override and clean_verified in TRUSTED_VERIFIERS))
        )
        if not allowed:
            with self._write_tx():
                self._audit_locked(
                    namespace,
                    "blocked_untrusted_promotion",
                    "",
                    clean_verified or effective,
                    {
                        "trust_level": effective,
                        "verified_by": clean_verified,
                        "allow_oracle_override": bool(allow_oracle_override),
                        "source_episode_ids": list(source_episode_ids),
                        "ineligible_episode_ids": ineligible_kinds,
                    },
                )
            raise UntrustedPromotionError(
                f"Blocked promotion of untrusted/ineligible content (trust_level={effective!r}, "
                f"verified_by={clean_verified!r}, allow_oracle_override={allow_oracle_override}) to L2"
            )

        if (trust_rank(effective) == 0 or has_ineligible) and allow_oracle_override and clean_verified in TRUSTED_VERIFIERS:
            effective = "user_explicit" if clean_verified == "user_explicit" else "verified_oracle"
        if effective == "user_explicit" and not clean_verified:
            clean_verified = "user_explicit"
        elif effective == "verified_oracle" and not clean_verified:
            clean_verified = "deterministic_oracle"
        return effective, clean_verified

    def store_fact(
        self,
        namespace: str,
        claim: str,
        *,
        category: str = "general",
        file_anchors: Sequence[Any] | None = None,
        git_anchor_sha: str = "",
        source_episode_ids: Sequence[str] | None = None,
        trust_level: str | int = "assistant_observed",
        verified_by: str = "",
        confidence: float = 0.85,
        valid_from: float | None = None,
        valid_to: float | None = None,
        repo_root: str | Path | None = None,
        fact_id: str | None = None,
        allow_oracle_override: bool = False,
        embedding: Sequence[float] | bytes | None = None,
    ) -> dict[str, Any]:
        """Store a bi-temporal L2 semantic fact with secret scrubbing & monotonic trust enforcement."""
        ns = str(namespace or "default").strip() or "default"
        scrubbed, redacted = scrub_secrets(str(claim or "").strip())
        if not scrubbed:
            raise ValueError("Fact claim must be non-empty")

        src_ids = list(dict.fromkeys(str(i).strip() for i in (source_episode_ids or []) if str(i).strip()))
        clean_cat = str(category or "general").strip().lower()[:64] or "general"
        norm_anchors = _normalize_anchors_input(file_anchors, repo_root=repo_root)
        now_ts = time.time()
        vf = float(valid_from) if valid_from is not None else now_ts
        vt = float(valid_to) if valid_to is not None else None

        # Code facts require file_anchors OR <= 7d TTL
        if clean_cat in CODE_FACT_CATEGORIES and not norm_anchors:
            max_vt = vf + UNANCHORED_CODE_TTL_SEC
            vt = max_vt if vt is None else min(vt, max_vt)

        sha = str(git_anchor_sha or "").strip() or (get_git_head_sha(repo_root) if repo_root else "")
        conf = max(0.0, min(1.0, float(confidence)))
        fid = str(fact_id).strip() if fact_id else f"fact_{secrets.token_hex(8)}"

        with self._lock:
            eff_trust, eff_verified = self._resolve_effective_l2_trust_locked(
                ns,
                trust_level,
                verified_by,
                src_ids,
                allow_oracle_override=allow_oracle_override,
            )
        emb_blob = (
            bytes(embedding)
            if isinstance(embedding, (bytes, bytearray))
            else (quantize_embedding_int8(embedding) if embedding is not None else None)
        )
        with self._write_tx():
            self._conn.execute(
                """
                INSERT INTO semantic_facts(
                    id, namespace, category, claim, valid_from, valid_to, observed_at,
                    superseded_by, git_anchor_sha, file_anchors_json, source_episode_ids_json,
                    trust_level, verified_by, stale_flag, confidence, hit_count, embedding_blob
                ) VALUES (?, ?, ?, ?, ?, ?, ?, NULL, ?, ?, ?, ?, ?, 0, ?, 0, ?)
                """,
                (
                    fid,
                    ns,
                    clean_cat,
                    scrubbed,
                    vf,
                    vt,
                    now_ts,
                    sha,
                    json.dumps(norm_anchors, sort_keys=True, ensure_ascii=False),
                    json.dumps(src_ids, ensure_ascii=False),
                    eff_trust,
                    eff_verified,
                    conf,
                    emb_blob,
                ),
            )
            anchor_paths = " ".join(str(a.get("path", "")) for a in norm_anchors)
            self._fts_upsert_locked(fid, "fact", ns, f"{clean_cat} {anchor_paths}".strip(), scrubbed)
            for src_id in src_ids:
                self._add_edge_locked(ns, fid, src_id, "derived_from", 1.0, now_ts)
            if redacted:
                self._audit_locked(ns, "secret_redacted", fid, "scrubber", {"kinds": redacted, "table": "semantic_facts"})
            self._audit_locked(ns, "store_fact", fid, eff_verified or eff_trust, {"category": clean_cat, "trust_level": eff_trust})
            self._bump_gen(ns)

        return {
            "id": fid,
            "namespace": ns,
            "category": clean_cat,
            "claim": scrubbed,
            "valid_from": vf,
            "valid_to": vt,
            "observed_at": now_ts,
            "superseded_by": None,
            "git_anchor_sha": sha,
            "file_anchors": norm_anchors,
            "source_episode_ids": src_ids,
            "trust_level": eff_trust,
            "verified_by": eff_verified,
            "stale_flag": 0,
            "confidence": conf,
            "hit_count": 0,
            "redacted_secrets": redacted,
        }

    def supersede_fact(
        self,
        old_fact_id: str,
        new_claim: str,
        *,
        category: str | None = None,
        file_anchors: Sequence[Any] | None = None,
        git_anchor_sha: str = "",
        source_episode_ids: Sequence[str] | None = None,
        trust_level: str | int | None = None,
        verified_by: str = "",
        confidence: float | None = None,
        repo_root: str | Path | None = None,
        allow_oracle_override: bool = False,
        carry_unchanged: bool = True,
        unchanged_invariants: Sequence[str] | None = None,
        embedding: Sequence[float] | bytes | None = None,
    ) -> dict[str, Any]:
        """Atomically insert a self-contained superseding fact and close the old fact's `valid_to` + `superseded_by`."""
        with self._lock:
            old = self._conn.execute(
                "SELECT * FROM semantic_facts WHERE id = ?", (old_fact_id,)
            ).fetchone()
            if old is None:
                raise KeyError(f"Unknown fact id: {old_fact_id}")
            ns = str(old["namespace"])
            old_claim = str(old["claim"] or "")
            cat = category if category is not None else str(old["category"])
            ancs = file_anchors if file_anchors is not None else json.loads(old["file_anchors_json"] or "[]")
            tl = trust_level if trust_level is not None else str(old["trust_level"])
            vb = verified_by or str(old["verified_by"] or "")
            conf = confidence if confidence is not None else float(old["confidence"])
            sha = git_anchor_sha or str(old["git_anchor_sha"] or "")

        merged_claim = _merge_self_contained_supersession(
            old_claim,
            new_claim,
            carry_unchanged=bool(carry_unchanged),
            unchanged_invariants=unchanged_invariants,
            max_chars=MAX_SUPERSEDED_CLAIM_CHARS,
        )

        new_fact = self.store_fact(
            ns,
            merged_claim,
            category=cat,
            file_anchors=ancs,
            git_anchor_sha=sha,
            source_episode_ids=source_episode_ids,
            trust_level=tl,
            verified_by=vb,
            confidence=conf,
            repo_root=repo_root,
            allow_oracle_override=allow_oracle_override,
            embedding=embedding,
        )
        now_ts = time.time()
        with self._write_tx():
            self._conn.execute(
                "UPDATE semantic_facts SET valid_to = ?, superseded_by = ? WHERE id = ?",
                (now_ts, new_fact["id"], old_fact_id),
            )
            self._fts_delete_locked(old_fact_id, "fact")
            self._add_edge_locked(ns, new_fact["id"], old_fact_id, "supersedes", 1.0, now_ts)
            self._audit_locked(ns, "supersede_fact", old_fact_id, "system", {"superseded_by": new_fact["id"]})
            self._bump_gen(ns)
        return new_fact

    def invalidate_fact(self, fact_id: str, *, reason: str = "", actor: str = "system") -> bool:
        """Bi-temporally invalidate a fact by setting `valid_to = now` and removing from FTS."""
        now_ts = time.time()
        with self._write_tx():
            row = self._conn.execute(
                "SELECT namespace FROM semantic_facts WHERE id = ?", (fact_id,)
            ).fetchone()
            if row is None:
                return False
            ns = str(row["namespace"])
            self._conn.execute(
                "UPDATE semantic_facts SET valid_to = ? WHERE id = ? AND (valid_to IS NULL OR valid_to > ?)",
                (now_ts, fact_id, now_ts),
            )
            self._fts_delete_locked(fact_id, "fact")
            self._audit_locked(ns, "invalidate_fact", fact_id, actor, {"reason": str(reason or "")})
            self._bump_gen(ns)
        return True

    def list_facts(
        self,
        namespace: str,
        *,
        active_only: bool = True,
        include_stale: bool = True,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        ns = str(namespace or "default").strip() or "default"
        now_ts = time.time()
        with self._lock:
            clauses = ["namespace = ?"]
            params: list[Any] = [ns]
            if active_only:
                clauses.append("(valid_to IS NULL OR valid_to > ?) AND superseded_by IS NULL")
                params.append(now_ts)
            if not include_stale:
                clauses.append("stale_flag = 0")
            sql = f"SELECT * FROM semantic_facts WHERE {' AND '.join(clauses)} ORDER BY observed_at DESC, id ASC LIMIT ?"
            params.append(int(limit))
            rows = self._conn.execute(sql, params).fetchall()
        return [self._row_to_fact(r) for r in rows]

    # ------------------------------------------------------------------
    # L2 Procedural Playbooks (ACE Itemized Deltas)
    # ------------------------------------------------------------------

    def store_playbook(
        self,
        namespace: str,
        scope_pattern: str,
        rule_text: str,
        *,
        file_anchors: Sequence[Any] | None = None,
        source_episode_ids: Sequence[str] | None = None,
        git_anchor_sha: str = "",
        verified_by: str = "",
        trust_level: str | int = "assistant_observed",
        repo_root: str | Path | None = None,
        playbook_id: str | None = None,
        allow_oracle_override: bool = False,
        embedding: Sequence[float] | bytes | None = None,
    ) -> dict[str, Any]:
        """Store an atomic ACE procedural playbook rule with fail-closed trust & file-anchor inheritance."""
        ns = str(namespace or "default").strip() or "default"
        scrubbed, redacted = scrub_secrets(str(rule_text or "").strip())
        if not scrubbed:
            raise ValueError("Playbook rule_text must be non-empty")

        scrubbed_scope, scope_redacted = scrub_secrets(str(scope_pattern or "*").strip())
        if scope_redacted:
            redacted = list(dict.fromkeys([*redacted, *scope_redacted]))
        clean_scope = scrubbed_scope[:160] or "*"
        src_ids = list(dict.fromkeys(str(i).strip() for i in (source_episode_ids or []) if str(i).strip()))
        explicit_anchors = _normalize_anchors_input(file_anchors, repo_root=repo_root)
        now_ts = time.time()
        pid = str(playbook_id).strip() if playbook_id else f"pb_{secrets.token_hex(8)}"

        with self._lock:
            eff_trust, eff_verified = self._resolve_effective_l2_trust_locked(
                ns,
                trust_level,
                verified_by,
                src_ids,
                allow_oracle_override=allow_oracle_override,
            )
            # Inherit & merge file anchors (and git_sha fallback) from all source episodes
            merged_anchors: list[dict[str, Any]] = list(explicit_anchors)
            seen_anchor_keys: set[tuple[str, str]] = {
                (str(a.get("path", "")), str(a.get("symbol", ""))) for a in merged_anchors
            }
            inherited_sha = ""
            if src_ids:
                ph = ",".join("?" for _ in src_ids)
                ep_rows = self._conn.execute(
                    f"SELECT file_anchors_json, git_sha FROM raw_episodes WHERE namespace = ? AND id IN ({ph}) ORDER BY created_at ASC",
                    [ns, *src_ids],
                ).fetchall()
                for er in ep_rows:
                    if er["git_sha"]:
                        inherited_sha = str(er["git_sha"])
                    try:
                        ep_ancs = json.loads(er["file_anchors_json"] or "[]")
                    except Exception:
                        ep_ancs = []
                    for anc in ep_ancs:
                        if isinstance(anc, dict) and anc.get("path"):
                            dk = (str(anc.get("path", "")), str(anc.get("symbol", "")))
                            if dk not in seen_anchor_keys:
                                seen_anchor_keys.add(dk)
                                merged_anchors.append(dict(anc))

        # Auto-anchor concrete file path in scope_pattern when it resolves safely inside repo_root
        if (
            repo_root is not None
            and clean_scope
            and not any(ch in clean_scope for ch in ("*", "?", "[", "]", " "))
        ):
            try:
                scoped_full, scoped_rel = _resolve_within_repo(clean_scope, Path(repo_root))
                if scoped_full.is_file() and (scoped_rel, "") not in seen_anchor_keys:
                    seen_anchor_keys.add((scoped_rel, ""))
                    merged_anchors.append(capture_file_anchor(scoped_rel, repo_root))
            except ValueError:
                pass

        sha = str(git_anchor_sha or "").strip() or inherited_sha or (get_git_head_sha(repo_root) if repo_root else "")

        emb_blob = (
            bytes(embedding)
            if isinstance(embedding, (bytes, bytearray))
            else (quantize_embedding_int8(embedding) if embedding is not None else None)
        )
        with self._write_tx():
            self._conn.execute(
                """
                INSERT INTO procedural_playbooks(
                    id, namespace, scope_pattern, rule_text, helpful_count, harmful_count,
                    consecutive_failures, source_episode_ids_json, git_anchor_sha,
                    file_anchors_json, verified_by, trust_level, stale_flag, status,
                    updated_at, embedding_blob
                ) VALUES (?, ?, ?, ?, 0, 0, 0, ?, ?, ?, ?, ?, 0, 'active', ?, ?)
                """,
                (
                    pid,
                    ns,
                    clean_scope,
                    scrubbed,
                    json.dumps(src_ids, ensure_ascii=False),
                    sha,
                    json.dumps(merged_anchors, sort_keys=True, ensure_ascii=False),
                    eff_verified,
                    eff_trust,
                    now_ts,
                    emb_blob,
                ),
            )
            anchor_paths = " ".join(str(a.get("path", "")) for a in merged_anchors)
            self._fts_upsert_locked(pid, "playbook", ns, f"{clean_scope} {anchor_paths}".strip(), scrubbed)
            for src_id in src_ids:
                self._add_edge_locked(ns, pid, src_id, "derived_from", 1.0, now_ts)
            if redacted:
                self._audit_locked(ns, "secret_redacted", pid, "scrubber", {"kinds": redacted, "table": "procedural_playbooks"})
            self._audit_locked(ns, "store_playbook", pid, eff_verified or eff_trust, {"scope": clean_scope, "anchors": len(merged_anchors)})
            self._bump_gen(ns)

        return {
            "id": pid,
            "namespace": ns,
            "scope_pattern": clean_scope,
            "rule_text": scrubbed,
            "helpful_count": 0,
            "harmful_count": 0,
            "consecutive_failures": 0,
            "source_episode_ids": src_ids,
            "git_anchor_sha": sha,
            "file_anchors": merged_anchors,
            "verified_by": eff_verified,
            "trust_level": eff_trust,
            "stale_flag": 0,
            "status": "active",
            "updated_at": now_ts,
            "redacted_secrets": redacted,
        }

    def record_playbook_outcome(
        self,
        playbook_id: str,
        success: bool,
        *,
        source: str = "",
    ) -> dict[str, Any]:
        """Deterministically update ACE helpful/harmful counters. Fail-closed: rejects empty or LLM grading."""
        clean_src = str(source or "").strip().lower()
        if clean_src not in TRUSTED_VERIFIERS:
            with self._write_tx():
                self._audit_locked(
                    "default",
                    "blocked_llm_self_grading",
                    str(playbook_id),
                    clean_src or "unknown",
                    {"success": bool(success)},
                )
            raise UntrustedGradingError(
                f"Playbook outcome updates require deterministic_oracle or user_explicit (got {source!r})"
            )

        now_ts = time.time()
        with self._write_tx():
            row = self._conn.execute(
                "SELECT * FROM procedural_playbooks WHERE id = ?", (playbook_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown playbook id: {playbook_id}")
            ns = str(row["namespace"])
            helpful = int(row["helpful_count"]) + (1 if success else 0)
            harmful = int(row["harmful_count"]) + (0 if success else 1)
            consec_fail = 0 if success else (int(row["consecutive_failures"]) + 1)
            status = str(row["status"])
            total = helpful + harmful
            if status == "active" and (
                consec_fail >= 2 or (harmful >= 2 and total > 0 and (harmful / float(total)) > 0.35)
            ):
                status = "quarantined"
                self._fts_delete_locked(playbook_id, "playbook")
                self._audit_locked(
                    ns,
                    "quarantine_playbook",
                    playbook_id,
                    clean_src,
                    {"helpful": helpful, "harmful": harmful, "consecutive_failures": consec_fail},
                )
            self._conn.execute(
                """
                UPDATE procedural_playbooks
                SET helpful_count = ?, harmful_count = ?, consecutive_failures = ?, status = ?, updated_at = ?
                WHERE id = ?
                """,
                (helpful, harmful, consec_fail, status, now_ts, playbook_id),
            )
            self._audit_locked(
                ns,
                "record_playbook_outcome",
                playbook_id,
                clean_src,
                {
                    "success": bool(success),
                    "helpful": helpful,
                    "harmful": harmful,
                    "consecutive_failures": consec_fail,
                    "status": status,
                },
            )
            self._bump_gen(ns)
            updated = self._conn.execute(
                "SELECT * FROM procedural_playbooks WHERE id = ?", (playbook_id,)
            ).fetchone()
        return self._row_to_playbook(updated)

    def record_oracle_lesson(
        self,
        namespace: str,
        *,
        error_signature: str,
        guardrail: str,
        file_anchors: Sequence[Any] | None = None,
        scope_pattern: str = "",
        session_id: str = "",
        git_sha: str = "",
        verified_by: str = "deterministic_oracle",
        repo_root: str | Path | None = None,
        max_per_scope: int = 2,
    ) -> dict[str, Any]:
        """Deterministically capture an anti-parrot oracle-verified negative constraint/guardrail.

        Structural enforcement:
        1. Requires `verified_by in TRUSTED_VERIFIERS` (fail-closed `UntrustedPromotionError`).
        2. Strips markdown code fences & raw multi-line code dumps, capping guardrail to <=240 chars.
        3. Scrubs secrets/PII, validates anchors against `repo_root` traversal, records L1 episode.
        4. Deduplicates by normalized `(error_fingerprint, scope_pattern)` or high Jaccard (>=0.70).
        5. Enforces hard cap `max_per_scope` active playbooks per scope (retiring oldest lower-utility rule).
        """
        ns = str(namespace or "default").strip() or "default"
        clean_verified = str(verified_by or "").strip().lower()
        if clean_verified not in TRUSTED_VERIFIERS:
            with self._write_tx():
                self._audit_locked(
                    ns,
                    "blocked_untrusted_oracle_lesson",
                    "",
                    clean_verified or "untrusted",
                    {"error_signature": str(error_signature or "")[:120]},
                )
            raise UntrustedPromotionError(
                f"record_oracle_lesson requires verified_by in {sorted(TRUSTED_VERIFIERS)} (got {verified_by!r})"
            )

        scrubbed_err, _ = scrub_secrets(str(error_signature or ""))
        scrubbed_guard, _ = scrub_secrets(str(guardrail or ""))
        err_clean = _strip_code_fences_and_dumps(scrubbed_err)[:80].strip(" :.-")
        guard_clean = _strip_code_fences_and_dumps(scrubbed_guard).strip()
        if not guard_clean:
            raise ValueError("Oracle lesson guardrail must contain a non-code constraint summary")

        if err_clean and err_clean.lower() not in guard_clean.lower():
            rule_text = f"Avoid {err_clean}: {guard_clean}"
        else:
            rule_text = guard_clean
        if len(rule_text) > MAX_ORACLE_GUARDRAIL_CHARS:
            rule_text = rule_text[: MAX_ORACLE_GUARDRAIL_CHARS - 3].rstrip() + "..."

        norm_anchors = _normalize_anchors_input(file_anchors, repo_root=repo_root)
        eff_scope = str(scope_pattern or "").strip()[:160]
        if not eff_scope:
            eff_scope = str(norm_anchors[0]["path"]) if norm_anchors else "*"

        norm_err_key = re.sub(r"0x[0-9a-fA-F]{6,16}", "0xADDR", err_clean.lower())
        norm_err_key = " ".join(norm_err_key.split()) or " ".join(guard_clean.lower().split())[:64]
        err_fp = hashlib.sha256(f"{norm_err_key}|{eff_scope.lower()}".encode("utf-8", errors="replace")).hexdigest()[:16]
        fp_rel = f"lesson_fp:{err_fp}"

        trust_lv = "user_explicit" if clean_verified == "user_explicit" else "verified_oracle"
        ep_content = f"[oracle_lesson fp={err_fp} scope={eff_scope}] {rule_text}"
        ep = self.store_episode(
            ns,
            ep_content,
            kind="oracle_lesson",
            session_id=str(session_id or ""),
            git_sha=str(git_sha or ""),
            file_anchors=norm_anchors,
            trust_level=trust_lv,
            verified_by=clean_verified,
            repo_root=repo_root,
        )

        # Deduplicate against active playbooks in same scope by exact error_fingerprint or Jaccard >= 0.70
        new_toks = _token_set_for_jaccard(rule_text)
        with self._lock:
            existing_rows = self._conn.execute(
                """
                SELECT * FROM procedural_playbooks
                WHERE namespace = ? AND scope_pattern = ? AND status = 'active'
                ORDER BY updated_at DESC, id ASC
                """,
                (ns, eff_scope),
            ).fetchall()
            fp_edge = self._conn.execute(
                """
                SELECT e.src_id FROM memory_edges e
                JOIN procedural_playbooks p ON p.id = e.src_id
                WHERE e.namespace = ? AND e.relation = ? AND p.scope_pattern = ? AND p.status = 'active'
                LIMIT 1
                """,
                (ns, fp_rel, eff_scope),
            ).fetchone()

        if fp_edge is not None:
            match_id = str(fp_edge["src_id"])
            for r in existing_rows:
                if str(r["id"]) == match_id:
                    return {
                        "episode": ep,
                        "playbook": self._row_to_playbook(r),
                        "deduplicated": True,
                        "archived_playbook_ids": [],
                        "scope_pattern": eff_scope,
                        "error_fingerprint": err_fp,
                    }

        for r in existing_rows:
            if _jaccard_similarity(new_toks, _token_set_for_jaccard(str(r["rule_text"]))) >= 0.70:
                return {
                    "episode": ep,
                    "playbook": self._row_to_playbook(r),
                    "deduplicated": True,
                    "archived_playbook_ids": [],
                    "scope_pattern": eff_scope,
                    "error_fingerprint": err_fp,
                }

        pb = self.store_playbook(
            ns,
            eff_scope,
            rule_text,
            file_anchors=norm_anchors,
            source_episode_ids=[ep["id"]],
            git_anchor_sha=ep["git_sha"],
            verified_by=clean_verified,
            trust_level=trust_lv,
            repo_root=repo_root,
        )

        cap = max(1, int(max_per_scope))
        archived_ids: list[str] = []
        now_ts = time.time()
        with self._write_tx():
            self._add_edge_locked(ns, pb["id"], ep["id"], fp_rel, 1.0, now_ts)
            others = self._conn.execute(
                """
                SELECT id, helpful_count, harmful_count, updated_at
                FROM procedural_playbooks
                WHERE namespace = ? AND scope_pattern = ? AND status = 'active' AND id != ?
                """,
                (ns, eff_scope, pb["id"]),
            ).fetchall()
            excess = (len(others) + 1) - cap
            if excess > 0:
                ranked_others = sorted(
                    others,
                    key=lambda r: (
                        (int(r["helpful_count"]) + 1.0) / float(int(r["helpful_count"]) + int(r["harmful_count"]) + 2.0),
                        float(r["updated_at"]),
                        str(r["id"]),
                    ),
                )
                for victim in ranked_others[:excess]:
                    vid = str(victim["id"])
                    self._conn.execute(
                        "UPDATE procedural_playbooks SET status = 'retired', updated_at = ? WHERE id = ?",
                        (now_ts, vid),
                    )
                    self._fts_delete_locked(vid, "playbook")
                    self._audit_locked(
                        ns,
                        "retire_playbook_scope_cap",
                        vid,
                        clean_verified,
                        {"scope_pattern": eff_scope, "max_per_scope": cap, "replaced_by": pb["id"]},
                    )
                    archived_ids.append(vid)
                self._bump_gen(ns)

        return {
            "episode": ep,
            "playbook": pb,
            "deduplicated": False,
            "archived_playbook_ids": archived_ids,
            "scope_pattern": eff_scope,
            "error_fingerprint": err_fp,
        }

    def list_playbooks(
        self,
        namespace: str,
        *,
        status: str | None = "active",
        limit: int = 50,
    ) -> list[dict[str, Any]]:
        ns = str(namespace or "default").strip() or "default"
        with self._lock:
            if status:
                rows = self._conn.execute(
                    """
                    SELECT * FROM procedural_playbooks
                    WHERE namespace = ? AND status = ?
                    ORDER BY updated_at DESC, id ASC
                    LIMIT ?
                    """,
                    (ns, status, int(limit)),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    """
                    SELECT * FROM procedural_playbooks
                    WHERE namespace = ?
                    ORDER BY updated_at DESC, id ASC
                    LIMIT ?
                    """,
                    (ns, int(limit)),
                ).fetchall()
        return [self._row_to_playbook(r) for r in rows]

    # ------------------------------------------------------------------
    # Edges
    # ------------------------------------------------------------------

    def _add_edge_locked(
        self,
        namespace: str,
        src_id: str,
        dst_id: str,
        relation: str,
        weight: float,
        created_at: float,
    ) -> str:
        eid = f"edge_{secrets.token_hex(8)}"
        self._conn.execute(
            """
            INSERT INTO memory_edges(id, namespace, src_id, dst_id, relation, weight, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (eid, namespace, src_id, dst_id, relation, float(weight), float(created_at)),
        )
        return eid

    def add_edge(
        self,
        namespace: str,
        src_id: str,
        dst_id: str,
        relation: str,
        *,
        weight: float = 1.0,
    ) -> dict[str, Any]:
        ns = str(namespace or "default").strip() or "default"
        now_ts = time.time()
        with self._write_tx():
            eid = self._add_edge_locked(ns, src_id, dst_id, relation, weight, now_ts)
        return {
            "id": eid,
            "namespace": ns,
            "src_id": src_id,
            "dst_id": dst_id,
            "relation": relation,
            "weight": float(weight),
            "created_at": now_ts,
        }

    # ------------------------------------------------------------------
    # Hybrid Recall (FTS5 BM25 + ByteEngramIndex + <2ms Freshness Gate)
    # ------------------------------------------------------------------

    def _get_or_build_engram_locked(
        self,
        namespace: str,
        now_ts: float,
    ) -> tuple[list[tuple[str, str]], ByteEngramIndex]:
        gen = self._write_gen.get(namespace, 0)
        cached = self._engram_cache.get(namespace)
        if cached is not None and cached[0] == gen:
            return cached[1], cached[2]

        keys: list[tuple[str, str]] = []
        blocks: list[str] = []

        def _anchor_text(raw_json: str) -> str:
            if not raw_json or raw_json == "[]":
                return ""
            try:
                ancs = json.loads(raw_json)
            except Exception:
                return ""
            parts: list[str] = []
            for a in ancs:
                if isinstance(a, dict):
                    if a.get("path"):
                        parts.append(str(a["path"]))
                    if a.get("symbol"):
                        parts.append(str(a["symbol"]))
                elif isinstance(a, str):
                    parts.append(a)
            return " ".join(parts)

        for r in self._conn.execute(
            """
            SELECT id, category, claim, file_anchors_json FROM semantic_facts
            WHERE namespace = ? AND (valid_to IS NULL OR valid_to > ?) AND superseded_by IS NULL
            ORDER BY id ASC
            """,
            (namespace, now_ts),
        ).fetchall():
            keys.append(("fact", str(r["id"])))
            at = _anchor_text(r["file_anchors_json"])
            blocks.append(f"{r['category']} {r['claim']} {at}" if at else f"{r['category']} {r['claim']}")

        for r in self._conn.execute(
            """
            SELECT id, scope_pattern, rule_text, file_anchors_json FROM procedural_playbooks
            WHERE namespace = ? AND status = 'active'
            ORDER BY id ASC
            """,
            (namespace,),
        ).fetchall():
            keys.append(("playbook", str(r["id"])))
            at = _anchor_text(r["file_anchors_json"])
            blocks.append(f"{r['scope_pattern']} {r['rule_text']} {at}" if at else f"{r['scope_pattern']} {r['rule_text']}")

        for r in self._conn.execute(
            """
            SELECT id, kind, content_verbatim, file_anchors_json FROM raw_episodes
            WHERE namespace = ? AND (expires_at IS NULL OR expires_at > ?)
            ORDER BY id ASC
            """,
            (namespace, now_ts),
        ).fetchall():
            keys.append(("episode", str(r["id"])))
            at = _anchor_text(r["file_anchors_json"])
            blocks.append(f"{r['kind']} {r['content_verbatim']} {at}" if at else f"{r['kind']} {r['content_verbatim']}")

        index = ByteEngramIndex(blocks, window_bytes=12, stride_bytes=4)
        self._engram_cache[namespace] = (gen, keys, index)
        self._bilingual_cache[namespace] = (gen, keys, BilingualConceptIndex(blocks))
        return keys, index

    def _get_or_build_bilingual_locked(
        self,
        namespace: str,
        now_ts: float,
    ) -> tuple[list[tuple[str, str]], BilingualConceptIndex]:
        gen = self._write_gen.get(namespace, 0)
        cached = self._bilingual_cache.get(namespace)
        if cached is not None and cached[0] == gen:
            return cached[1], cached[2]
        self._get_or_build_engram_locked(namespace, now_ts)
        cached = self._bilingual_cache[namespace]
        return cached[1], cached[2]

    def recall(
        self,
        query: str,
        namespace: str,
        *,
        limit: int = 8,
        min_score: float = 0.15,
        repo_root: str | Path | None = None,
        include_episodes: bool = True,
        include_facts: bool = True,
        include_playbooks: bool = True,
        include_stale: bool = False,
        auto_inject: bool = False,
        update_hits: bool = False,
        min_trust_level: str | int | None = None,
        kinds: Sequence[str] | None = None,
        now: float | None = None,
        session_id: str = "",
        turn_index: int | None = None,
        cooldown_turns: int = DEFAULT_COOLDOWN_TURNS,
        max_pairwise_jaccard: float = DEFAULT_MAX_PAIRWISE_JACCARD,
        enable_bilingual: bool = True,
        query_embedding: Sequence[float] | bytes | None = None,
    ) -> list[dict[str, Any]]:
        """Hybrid recall (FTS5 BM25 + ByteEngramIndex + ES<->EN Concept RRF + optional dense cosine)
        with `<2 ms` read-time freshness gate and Anti-Parrot Engine.

        Anti-feedback-loop & Anti-Parrot guarantees:
        - `hit_count` is NEVER used in ranking scores.
        - `min_score` filtering happens BEFORE any `update_hits` write; `update_hits` defaults `False`.
        - When `auto_inject=True`: enforces `min_score >= 0.28`, `limit <= 3`, excludes stale & rank-0 items,
          and applies per-session injection cooldown (`cooldown_turns=3`).
        - MMR-style diversity dedup drops near-duplicate results (`Jaccard >= max_pairwise_jaccard`).
        """
        q = str(query or "").strip()
        if not q or limit <= 0:
            return []
        ns = str(namespace or "default").strip() or "default"
        now_ts = float(now) if now is not None else time.time()
        allowed_types: set[str] = set()
        if include_facts:
            allowed_types.add("fact")
        if include_playbooks:
            allowed_types.add("playbook")
        if include_episodes:
            allowed_types.add("episode")
        if not allowed_types:
            return []

        eff_min_score = max(float(min_score), AUTO_INJECT_MIN_SCORE) if auto_inject else float(min_score)
        eff_limit = min(int(limit), AUTO_INJECT_MAX_LIMIT) if auto_inject else int(limit)
        min_rank = trust_rank(min_trust_level) if min_trust_level is not None else (1 if auto_inject else 0)
        kind_filter = {str(k).strip().lower() for k in kinds} if kinds else None
        query_symbols = _extract_code_symbols(q)
        fts_expr = _build_fts_match_query(q)
        q_info_tokens = _token_set_for_jaccard(q)

        q_emb_blob: bytes | None = None
        if query_embedding is not None:
            q_emb_blob = (
                bytes(query_embedding)
                if isinstance(query_embedding, (bytes, bytearray))
                else quantize_embedding_int8(query_embedding)
            )

        fts_scores: dict[tuple[str, str], float] = {}
        engram_scores: dict[tuple[str, str], float] = {}
        bilingual_scores: dict[tuple[str, str], float] = {}
        bilingual_concepts_map: dict[tuple[str, str], list[str]] = {}
        dense_scores: dict[tuple[str, str], float] = {}

        with self._lock:
            # 1. FTS5 BM25 candidate pass
            if fts_expr:
                try:
                    fts_rows = self._conn.execute(
                        """
                        SELECT item_id, item_type, bm25(memory_fts) AS rank
                        FROM memory_fts
                        WHERE namespace = ? AND memory_fts MATCH ?
                        ORDER BY rank ASC
                        LIMIT 64
                        """,
                        (ns, fts_expr),
                    ).fetchall()
                    for r in fts_rows:
                        itype = str(r["item_type"])
                        if itype not in allowed_types:
                            continue
                        raw_bm25 = float(r["rank"])
                        fts_scores[(itype, str(r["item_id"]))] = max(0.0, -raw_bm25)
                except sqlite3.OperationalError:
                    pass

            # 2. ByteEngramIndex exact code-symbol / substring candidate pass
            ekeys, eindex = self._get_or_build_engram_locked(ns, now_ts)
            if ekeys:
                raw_escores = eindex.score_blocks(q)
                top_e = heapq.nlargest(
                    64,
                    ((s, idx) for idx, s in enumerate(raw_escores) if s > 0.0),
                )
                for sc, idx in top_e:
                    itype, iid = ekeys[idx]
                    if itype in allowed_types:
                        engram_scores[(itype, iid)] = float(sc)

            # 3. Bilingual ES<->EN technical concept pass (zero hits on unrelated prose!)
            if enable_bilingual and ekeys:
                bkeys, bindex = self._get_or_build_bilingual_locked(ns, now_ts)
                for bid, bsc, matched_cs in bindex.score_top_k(q, top_k=64):
                    itype, iid = bkeys[bid]
                    if itype in allowed_types:
                        bilingual_scores[(itype, iid)] = float(bsc)
                        bilingual_concepts_map[(itype, iid)] = matched_cs

            # 4. Optional dense int8 cosine pass (strict floor >= DENSE_COSINE_FLOOR = 0.58)
            if q_emb_blob:
                emb_queries: list[tuple[str, str, list[Any]]] = []
                if "fact" in allowed_types:
                    emb_queries.append(
                        (
                            "fact",
                            "SELECT id, embedding_blob FROM semantic_facts WHERE namespace = ? AND embedding_blob IS NOT NULL AND (valid_to IS NULL OR valid_to > ?) AND superseded_by IS NULL",
                            [ns, now_ts],
                        )
                    )
                if "playbook" in allowed_types:
                    emb_queries.append(
                        (
                            "playbook",
                            "SELECT id, embedding_blob FROM procedural_playbooks WHERE namespace = ? AND embedding_blob IS NOT NULL AND status = 'active'",
                            [ns],
                        )
                    )
                if "episode" in allowed_types:
                    emb_queries.append(
                        (
                            "episode",
                            "SELECT id, embedding_blob FROM raw_episodes WHERE namespace = ? AND embedding_blob IS NOT NULL AND (expires_at IS NULL OR expires_at > ?)",
                            [ns, now_ts],
                        )
                    )
                for itype, sql_q, sql_params in emb_queries:
                    for erow in self._conn.execute(sql_q, sql_params).fetchall():
                        cos = cosine_similarity_int8(q_emb_blob, bytes(erow["embedding_blob"]))
                        if cos >= DENSE_COSINE_FLOOR:
                            dense_scores[(itype, str(erow["id"]))] = float(cos)

            cand_keys = (
                set(fts_scores.keys())
                | set(engram_scores.keys())
                | set(bilingual_scores.keys())
                | set(dense_scores.keys())
            )
            if not cand_keys:
                return []

            # Session turn & cooldown snapshot
            sess_clean = str(session_id or "").strip()
            sess_key = (ns, sess_clean)
            eff_turn = 0
            sess_hist: dict[str, int] = {}
            if sess_clean:
                if turn_index is not None:
                    eff_turn = int(turn_index)
                    self._session_turn_counter[sess_key] = max(
                        eff_turn, self._session_turn_counter.get(sess_key, eff_turn)
                    )
                else:
                    eff_turn = self._session_turn_counter.get(sess_key, 0) + 1
                    self._session_turn_counter[sess_key] = eff_turn
                sess_hist = dict(self._session_inject_history.get(sess_key, {}))

            facts_by_id: dict[str, sqlite3.Row] = {}
            pbs_by_id: dict[str, sqlite3.Row] = {}
            eps_by_id: dict[str, sqlite3.Row] = {}

            f_ids = [iid for itype, iid in cand_keys if itype == "fact"]
            p_ids = [iid for itype, iid in cand_keys if itype == "playbook"]
            e_ids = [iid for itype, iid in cand_keys if itype == "episode"]

            if f_ids:
                ph = ",".join("?" for _ in f_ids)
                for r in self._conn.execute(
                    f"""
                    SELECT * FROM semantic_facts
                    WHERE namespace = ? AND id IN ({ph})
                      AND (valid_to IS NULL OR valid_to > ?)
                      AND superseded_by IS NULL
                    """,
                    [ns, *f_ids, now_ts],
                ).fetchall():
                    facts_by_id[str(r["id"])] = r

            if p_ids:
                ph = ",".join("?" for _ in p_ids)
                for r in self._conn.execute(
                    f"""
                    SELECT * FROM procedural_playbooks
                    WHERE namespace = ? AND id IN ({ph}) AND status = 'active'
                    """,
                    [ns, *p_ids],
                ).fetchall():
                    pbs_by_id[str(r["id"])] = r

            if e_ids:
                ph = ",".join("?" for _ in e_ids)
                for r in self._conn.execute(
                    f"""
                    SELECT * FROM raw_episodes
                    WHERE namespace = ? AND id IN ({ph})
                      AND (expires_at IS NULL OR expires_at > ?)
                    """,
                    [ns, *e_ids, now_ts],
                ).fetchall():
                    eps_by_id[str(r["id"])] = r

        # 3. Compute Reciprocal Rank Fusion over active rankers + score candidates (ZERO hit_count influence!)
        rrf_lists: list[list[tuple[tuple[str, str], float]]] = []
        if fts_scores:
            rrf_lists.append(sorted(fts_scores.items(), key=lambda kv: (-kv[1], kv[0])))
        if engram_scores:
            rrf_lists.append(sorted(engram_scores.items(), key=lambda kv: (-kv[1], kv[0])))
        if bilingual_scores:
            rrf_lists.append(sorted(bilingual_scores.items(), key=lambda kv: (-kv[1], kv[0])))
        if dense_scores:
            rrf_lists.append(sorted(dense_scores.items(), key=lambda kv: (-kv[1], kv[0])))
        rrf_scores: dict[tuple[str, str], float] = rrf_fuse(rrf_lists, k=60) if rrf_lists else {}

        scored_items: list[dict[str, Any]] = []
        facts_to_mark_stale: list[str] = []
        facts_to_clear_stale: list[str] = []
        playbooks_to_mark_stale: list[str] = []
        playbooks_to_clear_stale: list[str] = []

        for itype, iid in cand_keys:
            if itype == "fact":
                row = facts_by_id.get(iid)
                if row is None:
                    continue
                text = str(row["claim"])
                category = str(row["category"])
                anchors = json.loads(row["file_anchors_json"] or "[]")
                git_sha = str(row["git_anchor_sha"] or "")
                src_ep_ids = json.loads(row["source_episode_ids_json"] or "[]")
                trust_lv = normalize_trust(row["trust_level"])
                ver_by = str(row["verified_by"] or "")
                persisted_stale = bool(row["stale_flag"])
                conf = float(row["confidence"])
                hit_cnt = int(row["hit_count"])
                helpful_cnt = 0
                harmful_cnt = 0
                created_ts = float(row["observed_at"])
            elif itype == "playbook":
                row = pbs_by_id.get(iid)
                if row is None:
                    continue
                text = str(row["rule_text"])
                category = str(row["scope_pattern"])
                anchors = json.loads(row["file_anchors_json"] or "[]")
                git_sha = str(row["git_anchor_sha"] or "")
                src_ep_ids = json.loads(row["source_episode_ids_json"] or "[]")
                trust_lv = normalize_trust(row["trust_level"])
                ver_by = str(row["verified_by"] or "")
                persisted_stale = bool(row["stale_flag"])
                conf = 1.0
                hit_cnt = 0
                helpful_cnt = int(row["helpful_count"])
                harmful_cnt = int(row["harmful_count"])
                created_ts = float(row["updated_at"])
            else:
                row = eps_by_id.get(iid)
                if row is None:
                    continue
                text = str(row["content_verbatim"])
                category = str(row["kind"])
                anchors = json.loads(row["file_anchors_json"] or "[]")
                git_sha = str(row["git_sha"] or "")
                src_ep_ids = []
                trust_lv = normalize_trust(row["trust_level"])
                ver_by = str(row["verified_by"] or "")
                persisted_stale = False
                conf = 1.0
                hit_cnt = 0
                helpful_cnt = 0
                harmful_cnt = 0
                created_ts = float(row["created_at"])

            if kind_filter is not None and category.lower() not in kind_filter:
                continue
            if trust_rank(trust_lv) < min_rank and ver_by.lower() not in TRUSTED_VERIFIERS:
                continue

            fts_raw = fts_scores.get((itype, iid), 0.0)
            eng_raw = engram_scores.get((itype, iid), 0.0)
            bi_raw = bilingual_scores.get((itype, iid), 0.0)
            bi_concepts = bilingual_concepts_map.get((itype, iid), [])
            dense_raw = dense_scores.get((itype, iid), 0.0)

            fts_norm = fts_raw / (fts_raw + 2.5) if fts_raw > 0.0 else 0.0
            eng_norm = eng_raw / (eng_raw + 5.0) if eng_raw > 0.0 else 0.0

            search_hay = text + " " + " ".join(str(a.get("path", "")) for a in anchors)
            matched_syms = 0
            sym_bonus = 0.0
            if query_symbols:
                matched_syms = sum(1 for s in query_symbols if s in search_hay)
                if matched_syms:
                    sym_bonus = 0.25 * (matched_syms / float(len(query_symbols)))

            lex_raw = 0.50 * fts_norm + 0.50 * eng_norm + sym_bonus
            # Unrelated-query silence gate: attenuate incidental 1-word prose hits when no symbol/concept matched
            if matched_syms == 0 and bi_raw <= 0.0 and dense_raw < DENSE_COSINE_FLOOR and len(q_info_tokens) >= 2:
                doc_low = search_hay.lower()
                doc_toks = _token_set_for_jaccard(search_hay)
                q_hits = 0
                for qt in q_info_tokens:
                    if qt in doc_toks or (len(qt) >= 4 and qt[:4] in doc_low):
                        q_hits += 1
                q_tok_cov = q_hits / float(len(q_info_tokens))
                lex_gated = lex_raw * (q_tok_cov ** 0.85) if q_tok_cov > 0.0 else 0.0
            else:
                lex_gated = lex_raw

            bi_contrib = 0.68 * bi_raw if bi_raw > 0.0 else 0.0
            dense_contrib = 0.65 * dense_raw if dense_raw >= DENSE_COSINE_FLOOR else 0.0
            primary = max(lex_gated, bi_contrib, dense_contrib)
            secondary = 0.20 * (lex_gated + bi_contrib + dense_contrib - primary)
            rrf_val = rrf_scores.get((itype, iid), 0.0)
            rrf_bonus = 0.08 * min(1.0, rrf_val * 30.0)
            base_score = primary + secondary + rrf_bonus
            if base_score <= 0.0:
                continue

            # Type-specific bounded modifiers (NEVER hit_count!)
            if itype == "episode":
                age_days = max(0.0, (now_ts - created_ts) / 86400.0)
                recency = 0.70 + 0.30 * math.exp(-age_days / 14.0)
                final_score = base_score * recency
            elif itype == "playbook":
                utility = (helpful_cnt + 1.0) / float(helpful_cnt + harmful_cnt + 2.0)
                final_score = base_score * (0.75 + 0.50 * utility)
            else:
                final_score = base_score * (0.90 + 0.10 * conf) * 1.05

            # Filter strictly by effective min_score BEFORE any hit/cooldown update!
            if final_score < eff_min_score:
                continue

            # Read-time <2ms freshness gate on every recall()
            stale = persisted_stale
            stale_reasons: list[str] = ["persisted_stale"] if persisted_stale else []
            if anchors:
                check = verify_anchors(anchors, repo_root=repo_root, git_anchor_sha=git_sha)
                if check["stale"]:
                    stale = True
                    stale_reasons = list(check["reasons"])
                    if itype == "fact" and not persisted_stale:
                        facts_to_mark_stale.append(iid)
                    elif itype == "playbook" and not persisted_stale:
                        playbooks_to_mark_stale.append(iid)
                elif check["checked"] > 0:
                    stale = False
                    stale_reasons = []
                    if itype == "fact" and persisted_stale:
                        facts_to_clear_stale.append(iid)
                    elif itype == "playbook" and persisted_stale:
                        playbooks_to_clear_stale.append(iid)

            if stale:
                if auto_inject or not include_stale:
                    continue

            # Session Injection Cooldown check (suppresses repeat auto-injections for `cooldown_turns`)
            in_cooldown = False
            if sess_clean and cooldown_turns > 0:
                last_t = sess_hist.get(iid)
                if last_t is not None and 0 <= (eff_turn - last_t) <= int(cooldown_turns):
                    in_cooldown = True
                    if auto_inject:
                        continue

            scored_items.append(
                {
                    "id": iid,
                    "type": itype,
                    "namespace": ns,
                    "text": text,
                    "category": category,
                    "score": round(final_score, 6),
                    "fts_score": round(fts_raw, 6),
                    "engram_score": round(eng_raw, 6),
                    "bilingual_score": round(bi_raw, 6),
                    "bilingual_concepts": bi_concepts,
                    "dense_score": round(dense_raw, 6),
                    "recently_shown": in_cooldown,
                    "trust_level": trust_lv,
                    "verified_by": ver_by,
                    "stale": stale,
                    "stale_reasons": stale_reasons,
                    "warning": STALE_WARNING_TAG if stale else "",
                    "file_anchors": anchors,
                    "git_anchor_sha": git_sha,
                    "source_episode_ids": src_ep_ids,
                    "hit_count": hit_cnt,
                    "helpful_count": helpful_cnt,
                    "harmful_count": harmful_cnt,
                    "confidence": conf,
                    "created_at": created_ts,
                }
            )

        scored_items.sort(key=lambda x: (-x["score"], x["id"]))

        # MMR-style greedy diversity dedup (`max_pairwise_jaccard`, default 0.60)
        j_cap = float(max_pairwise_jaccard)
        top_results: list[dict[str, Any]] = []
        selected_tok_sets: list[frozenset[str]] = []
        for item in scored_items:
            if len(top_results) >= eff_limit:
                break
            toks = _token_set_for_jaccard(item["text"])
            if 0.0 < j_cap < 1.0 and toks:
                if any(_jaccard_similarity(toks, prev) >= j_cap for prev in selected_tok_sets):
                    continue
            top_results.append(item)
            selected_tok_sets.append(toks)

        # Record injected items into per-session cooldown ring when auto_inject=True
        if auto_inject and sess_clean and top_results:
            with self._lock:
                if len(self._session_inject_history) >= 256 and sess_key not in self._session_inject_history:
                    oldest_k = next(iter(self._session_inject_history))
                    self._session_inject_history.pop(oldest_k, None)
                    self._session_turn_counter.pop(oldest_k, None)
                hist = self._session_inject_history.setdefault(sess_key, {})
                for item in top_results:
                    hist[item["id"]] = eff_turn
                if len(hist) > 128:
                    # Keep most recent 96 entries per session
                    keep = sorted(hist.items(), key=lambda kv: kv[1])[-96:]
                    self._session_inject_history[sess_key] = dict(keep)

        if (
            facts_to_mark_stale
            or facts_to_clear_stale
            or playbooks_to_mark_stale
            or playbooks_to_clear_stale
            or update_hits
        ):
            with self._write_tx():
                if facts_to_mark_stale:
                    ph = ",".join("?" for _ in facts_to_mark_stale)
                    self._conn.execute(
                        f"UPDATE semantic_facts SET stale_flag = 1 WHERE id IN ({ph})",
                        facts_to_mark_stale,
                    )
                if facts_to_clear_stale:
                    ph = ",".join("?" for _ in facts_to_clear_stale)
                    self._conn.execute(
                        f"UPDATE semantic_facts SET stale_flag = 0 WHERE id IN ({ph})",
                        facts_to_clear_stale,
                    )
                if playbooks_to_mark_stale:
                    ph = ",".join("?" for _ in playbooks_to_mark_stale)
                    self._conn.execute(
                        f"UPDATE procedural_playbooks SET stale_flag = 1 WHERE id IN ({ph})",
                        playbooks_to_mark_stale,
                    )
                if playbooks_to_clear_stale:
                    ph = ",".join("?" for _ in playbooks_to_clear_stale)
                    self._conn.execute(
                        f"UPDATE procedural_playbooks SET stale_flag = 0 WHERE id IN ({ph})",
                        playbooks_to_clear_stale,
                    )
                if update_hits:
                    hit_fact_ids = [r["id"] for r in top_results if r["type"] == "fact" and not r["stale"]]
                    if hit_fact_ids:
                        ph = ",".join("?" for _ in hit_fact_ids)
                        self._conn.execute(
                            f"UPDATE semantic_facts SET hit_count = hit_count + 1 WHERE id IN ({ph})",
                            hit_fact_ids,
                        )
                        for r in top_results:
                            if r["id"] in hit_fact_ids:
                                r["hit_count"] += 1

        return top_results

    def verify_item_anchors(
        self,
        item_id: str,
        repo_root: str | Path | None = None,
    ) -> dict[str, Any]:
        """Verify anchors of a specific fact, playbook, or episode by ID and persist `stale_flag`."""
        with self._lock:
            row = self._conn.execute(
                "SELECT id, namespace, file_anchors_json, git_anchor_sha FROM semantic_facts WHERE id = ?",
                (item_id,),
            ).fetchone()
            table = "semantic_facts"
            if row is None:
                row = self._conn.execute(
                    "SELECT id, namespace, file_anchors_json, git_anchor_sha FROM procedural_playbooks WHERE id = ?",
                    (item_id,),
                ).fetchone()
                table = "procedural_playbooks"
            if row is None:
                row = self._conn.execute(
                    "SELECT id, namespace, file_anchors_json, git_sha AS git_anchor_sha FROM raw_episodes WHERE id = ?",
                    (item_id,),
                ).fetchone()
                table = "raw_episodes"
            if row is None:
                raise KeyError(f"Unknown memory item id: {item_id}")
            anchors = json.loads(row["file_anchors_json"] or "[]")
            git_sha = str(row["git_anchor_sha"] or "")

        res = verify_anchors(anchors, repo_root=repo_root, git_anchor_sha=git_sha)
        if table in ("semantic_facts", "procedural_playbooks") and res["checked"] > 0:
            with self._write_tx():
                self._conn.execute(
                    f"UPDATE {table} SET stale_flag = ? WHERE id = ?",
                    (1 if res["stale"] else 0, item_id),
                )
        return {"item_id": item_id, "table": table, **res}

    # ------------------------------------------------------------------
    # Deterministic NREM Hygiene (0 LLM calls)
    # ------------------------------------------------------------------

    def _referenced_episode_ids_locked(self, namespace: str) -> set[str]:
        refs: set[str] = set()
        for r in self._conn.execute(
            "SELECT source_episode_ids_json FROM semantic_facts WHERE namespace = ?",
            (namespace,),
        ).fetchall():
            try:
                refs.update(str(x) for x in json.loads(r["source_episode_ids_json"] or "[]"))
            except Exception:
                pass
        for r in self._conn.execute(
            "SELECT source_episode_ids_json FROM procedural_playbooks WHERE namespace = ?",
            (namespace,),
        ).fetchall():
            try:
                refs.update(str(x) for x in json.loads(r["source_episode_ids_json"] or "[]"))
            except Exception:
                pass
        return refs

    def run_deterministic_hygiene(
        self,
        namespace: str,
        repo_root: str | Path | None = None,
        *,
        now: float | None = None,
    ) -> dict[str, Any]:
        """Deterministic NREM hygiene pass (0 LLM calls):
        1. Exact + SimHash deduplication of unreferenced L1 raw_episodes.
        2. Read-time anchor staleness sweep on active L2 semantic_facts.
        3. Expired TTL cleanup (strictly preserving referenced raw_episodes).
        4. Playbook quarantine when `harmful / (helpful + harmful) > 0.4` with `>= 3` samples.
        """
        t0 = time.perf_counter()
        ns = str(namespace or "default").strip() or "default"
        now_ts = float(now) if now is not None else time.time()

        exact_deduped = 0
        simhash_deduped = 0
        stale_marked = 0
        playbooks_stale_marked = 0
        expired_pruned = 0
        referenced_preserved = 0
        playbooks_quarantined = 0

        with self._write_tx():
            referenced_ids = self._referenced_episode_ids_locked(ns)

            eps = self._conn.execute(
                """
                SELECT id, kind, content_verbatim, content_hash, trust_level, created_at, expires_at
                FROM raw_episodes
                WHERE namespace = ?
                ORDER BY created_at ASC, id ASC
                """,
                (ns,),
            ).fetchall()

            seen_hashes: dict[str, str] = {}
            simhash_buckets: dict[str, list[tuple[int, int, str]]] = {}
            to_delete_eps: list[str] = []

            for ep in eps:
                eid = str(ep["id"])
                chash = str(ep["content_hash"])
                kind = str(ep["kind"])
                text = str(ep["content_verbatim"])

                if chash in seen_hashes:
                    if eid not in referenced_ids:
                        to_delete_eps.append(eid)
                        exact_deduped += 1
                    else:
                        referenced_preserved += 1
                    continue
                seen_hashes[chash] = eid

                if len(text) >= 40:
                    sh = _simhash64(text)
                    bucket = simhash_buckets.setdefault(kind, [])
                    is_near_dup = False
                    for prev_sh, prev_len, _prev_id in bucket:
                        ratio = min(len(text), prev_len) / float(max(len(text), prev_len))
                        if ratio >= 0.75 and _hamming64(sh, prev_sh) <= 3:
                            is_near_dup = True
                            break
                    if is_near_dup:
                        if eid not in referenced_ids:
                            to_delete_eps.append(eid)
                            simhash_deduped += 1
                        else:
                            referenced_preserved += 1
                        continue
                    bucket.append((sh, len(text), eid))

            for ep in eps:
                eid = str(ep["id"])
                exp_at = ep["expires_at"]
                if exp_at is not None and float(exp_at) <= now_ts:
                    if eid in referenced_ids:
                        referenced_preserved += 1
                    elif eid not in to_delete_eps:
                        to_delete_eps.append(eid)
                        expired_pruned += 1

            for eid in to_delete_eps:
                self._conn.execute("DELETE FROM raw_episodes WHERE id = ?", (eid,))
                self._fts_delete_locked(eid, "episode")

            if repo_root is not None:
                facts = self._conn.execute(
                    """
                    SELECT id, file_anchors_json, git_anchor_sha, stale_flag
                    FROM semantic_facts
                    WHERE namespace = ? AND (valid_to IS NULL OR valid_to > ?) AND superseded_by IS NULL
                    """,
                    (ns, now_ts),
                ).fetchall()
                for f in facts:
                    anchors = json.loads(f["file_anchors_json"] or "[]")
                    if not anchors:
                        continue
                    chk = verify_anchors(anchors, repo_root=repo_root, git_anchor_sha=str(f["git_anchor_sha"] or ""))
                    if chk["stale"]:
                        if int(f["stale_flag"]) != 1:
                            self._conn.execute(
                                "UPDATE semantic_facts SET stale_flag = 1 WHERE id = ?",
                                (str(f["id"]),),
                            )
                            stale_marked += 1
                    elif chk["checked"] > 0 and int(f["stale_flag"]) == 1:
                        self._conn.execute(
                            "UPDATE semantic_facts SET stale_flag = 0 WHERE id = ?",
                            (str(f["id"]),),
                        )

                pb_anc_rows = self._conn.execute(
                    """
                    SELECT id, file_anchors_json, git_anchor_sha, stale_flag
                    FROM procedural_playbooks
                    WHERE namespace = ? AND status = 'active'
                    """,
                    (ns,),
                ).fetchall()
                for pbr in pb_anc_rows:
                    anchors = json.loads(pbr["file_anchors_json"] or "[]")
                    if not anchors:
                        continue
                    chk = verify_anchors(anchors, repo_root=repo_root, git_anchor_sha=str(pbr["git_anchor_sha"] or ""))
                    if chk["stale"]:
                        if int(pbr["stale_flag"]) != 1:
                            self._conn.execute(
                                "UPDATE procedural_playbooks SET stale_flag = 1 WHERE id = ?",
                                (str(pbr["id"]),),
                            )
                            stale_marked += 1
                            playbooks_stale_marked += 1
                    elif chk["checked"] > 0 and int(pbr["stale_flag"]) == 1:
                        self._conn.execute(
                            "UPDATE procedural_playbooks SET stale_flag = 0 WHERE id = ?",
                            (str(pbr["id"]),),
                        )

            pbs = self._conn.execute(
                """
                SELECT id, helpful_count, harmful_count, consecutive_failures
                FROM procedural_playbooks
                WHERE namespace = ? AND status = 'active'
                """,
                (ns,),
            ).fetchall()
            for pb in pbs:
                helpful = int(pb["helpful_count"])
                harmful = int(pb["harmful_count"])
                consec_fail = int(pb["consecutive_failures"])
                total = helpful + harmful
                if consec_fail >= 2 or (harmful >= 2 and total > 0 and (harmful / float(total)) > 0.35):
                    pid = str(pb["id"])
                    self._conn.execute(
                        "UPDATE procedural_playbooks SET status = 'quarantined', updated_at = ? WHERE id = ?",
                        (now_ts, pid),
                    )
                    self._fts_delete_locked(pid, "playbook")
                    self._audit_locked(
                        ns,
                        "hygiene_quarantine_playbook",
                        pid,
                        "hygiene",
                        {"helpful": helpful, "harmful": harmful},
                    )
                    playbooks_quarantined += 1

            self._audit_locked(
                ns,
                "deterministic_hygiene",
                "",
                "hygiene",
                {
                    "exact_deduped": exact_deduped,
                    "simhash_deduped": simhash_deduped,
                    "stale_marked": stale_marked,
                    "playbooks_stale_marked": playbooks_stale_marked,
                    "expired_pruned": expired_pruned,
                    "referenced_preserved": referenced_preserved,
                    "playbooks_quarantined": playbooks_quarantined,
                },
            )
            if to_delete_eps or playbooks_quarantined or stale_marked:
                self._bump_gen(ns)

        return {
            "namespace": ns,
            "exact_deduped": exact_deduped,
            "simhash_deduped": simhash_deduped,
            "stale_marked": stale_marked,
            "playbooks_stale_marked": playbooks_stale_marked,
            "expired_pruned": expired_pruned,
            "referenced_preserved": referenced_preserved,
            "playbooks_quarantined": playbooks_quarantined,
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 4),
        }

    # ------------------------------------------------------------------
    # Turn-0 Frozen Snapshot Helper (Deterministic, Sorted, Timestamp-Free)
    # ------------------------------------------------------------------

    def build_turn0_snapshot(
        self,
        namespace: str,
        repo_root: str | Path | None = None,
        max_chars: int = 3200,
    ) -> dict[str, Any]:
        """Build a deterministic, sorted, timestamp-free, UUID-free Turn-0 snapshot + sha256.

        Safe to commit into Zone-3 static prefix (zero volatile patterns, zero stale facts).
        """
        ns = str(namespace or "default").strip() or "default"
        budget = max(0, int(max_chars))
        now_ts = time.time()

        with self._lock:
            pb_rows = self._conn.execute(
                """
                SELECT id, scope_pattern, rule_text, file_anchors_json, git_anchor_sha, trust_level, verified_by, stale_flag
                FROM procedural_playbooks
                WHERE namespace = ? AND status = 'active'
                ORDER BY scope_pattern ASC, rule_text ASC, id ASC
                """,
                (ns,),
            ).fetchall()
            fact_rows = self._conn.execute(
                """
                SELECT id, category, claim, file_anchors_json, git_anchor_sha, trust_level, verified_by, stale_flag
                FROM semantic_facts
                WHERE namespace = ? AND (valid_to IS NULL OR valid_to > ?) AND superseded_by IS NULL
                ORDER BY category ASC, claim ASC, id ASC
                """,
                (ns, now_ts),
            ).fetchall()

        pb_lines: list[str] = []
        for r in pb_rows:
            if not can_promote_to_l2(r["trust_level"], r["verified_by"]):
                continue
            pb_anchors = json.loads(r["file_anchors_json"] or "[]")
            if pb_anchors and repo_root is not None:
                chk = verify_anchors(pb_anchors, repo_root=repo_root, git_anchor_sha=str(r["git_anchor_sha"] or ""))
                if chk["stale"]:
                    continue
            elif int(r["stale_flag"]) == 1:
                continue
            scope = " ".join(str(r["scope_pattern"] or "*").split())
            rule = _escape_recalled_tags(" ".join(str(r["rule_text"] or "").split()))
            if rule:
                pb_lines.append(f"- [{scope}] {rule}")

        fact_lines: list[str] = []
        for r in fact_rows:
            if not can_promote_to_l2(r["trust_level"], r["verified_by"]):
                continue
            anchors = json.loads(r["file_anchors_json"] or "[]")
            if anchors and repo_root is not None:
                chk = verify_anchors(anchors, repo_root=repo_root, git_anchor_sha=str(r["git_anchor_sha"] or ""))
                if chk["stale"]:
                    continue
            elif int(r["stale_flag"]) == 1:
                continue
            cat = " ".join(str(r["category"] or "general").split())
            claim = _escape_recalled_tags(" ".join(str(r["claim"] or "").split()))
            if claim:
                fact_lines.append(f"- ({cat}) {claim}")

        pb_lines = sorted(dict.fromkeys(pb_lines))
        fact_lines = sorted(dict.fromkeys(fact_lines))

        if (not pb_lines and not fact_lines) or budget == 0:
            empty_sha = hashlib.sha256(b"").hexdigest()
            return {
                "namespace": ns,
                "text": "",
                "sha256": empty_sha,
                "fact_count": 0,
                "playbook_count": 0,
            }

        sections: list[str] = []
        if pb_lines:
            sections.append("[playbooks]\n" + "\n".join(pb_lines))
        if fact_lines:
            sections.append("[facts]\n" + "\n".join(fact_lines))

        open_tag = '<recalled_memory scope="turn0_snapshot" stale="false">'
        close_tag = "</recalled_memory>"
        full = f"{open_tag}\n" + "\n".join(sections) + f"\n{close_tag}"

        if len(full) > budget:
            min_wrap = len(open_tag) + len(close_tag) + 2
            if budget < min_wrap:
                full = full[:budget]
            else:
                lines = ("\n".join(sections)).splitlines()
                out_lines = [open_tag]
                used = len(open_tag)
                tail = 1 + len(close_tag)
                for ln in lines:
                    if used + 1 + len(ln) + tail <= budget:
                        out_lines.append(ln)
                        used += 1 + len(ln)
                    else:
                        break
                out_lines.append(close_tag)
                full = "\n".join(out_lines)

        digest = hashlib.sha256(full.encode("utf-8", errors="replace")).hexdigest()
        return {
            "namespace": ns,
            "text": full,
            "sha256": digest,
            "fact_count": len(fact_lines),
            "playbook_count": len(pb_lines),
        }

    # ------------------------------------------------------------------
    # Forget & Stats
    # ------------------------------------------------------------------

    def forget(
        self,
        namespace: str,
        *,
        item_id: str | None = None,
        query: str | None = None,
        item_type: str | None = None,
        actor: str = "user_explicit",
    ) -> dict[str, Any]:
        """Forget (delete/invalidate) memory entries by ID or lexical query inside a namespace."""
        ns = str(namespace or "default").strip() or "default"
        removed_ids: list[str] = []

        if item_id:
            target = str(item_id).strip()
            with self._write_tx():
                for tbl, itype in (
                    ("semantic_facts", "fact"),
                    ("procedural_playbooks", "playbook"),
                    ("raw_episodes", "episode"),
                ):
                    if item_type and item_type != itype:
                        continue
                    cur = self._conn.execute(
                        f"DELETE FROM {tbl} WHERE namespace = ? AND id = ?",
                        (ns, target),
                    )
                    if cur.rowcount > 0:
                        self._fts_delete_locked(target, itype)
                        removed_ids.append(target)
                self._audit_locked(ns, "forget", target, actor, {"removed": removed_ids})
                if removed_ids:
                    self._bump_gen(ns)
            return {"namespace": ns, "removed_count": len(removed_ids), "removed_ids": removed_ids}

        if query:
            matches = self.recall(
                query,
                ns,
                limit=25,
                min_score=0.10,
                include_stale=True,
                include_episodes=(item_type in (None, "episode")),
                include_facts=(item_type in (None, "fact")),
                include_playbooks=(item_type in (None, "playbook")),
            )
            with self._write_tx():
                for m in matches:
                    mid = m["id"]
                    mtype = m["type"]
                    tbl = {
                        "fact": "semantic_facts",
                        "playbook": "procedural_playbooks",
                        "episode": "raw_episodes",
                    }[mtype]
                    cur = self._conn.execute(
                        f"DELETE FROM {tbl} WHERE namespace = ? AND id = ?",
                        (ns, mid),
                    )
                    if cur.rowcount > 0:
                        self._fts_delete_locked(mid, mtype)
                        removed_ids.append(mid)
                self._audit_locked(ns, "forget_query", "", actor, {"query": query[:160], "removed": removed_ids})
                if removed_ids:
                    self._bump_gen(ns)
        return {"namespace": ns, "removed_count": len(removed_ids), "removed_ids": removed_ids}

    def stats(self, namespace: str | None = None) -> dict[str, Any]:
        """Return structured counts and DB size telemetry."""
        now_ts = time.time()
        with self._lock:
            if namespace:
                ns = str(namespace).strip() or "default"
                ep_total = self._conn.execute(
                    "SELECT COUNT(*) FROM raw_episodes WHERE namespace = ?", (ns,)
                ).fetchone()[0]
                ep_uncons = self._conn.execute(
                    "SELECT COUNT(*) FROM raw_episodes WHERE namespace = ? AND consolidated = 0", (ns,)
                ).fetchone()[0]
                facts_active = self._conn.execute(
                    "SELECT COUNT(*) FROM semantic_facts WHERE namespace = ? AND (valid_to IS NULL OR valid_to > ?) AND superseded_by IS NULL",
                    (ns, now_ts),
                ).fetchone()[0]
                facts_stale = self._conn.execute(
                    "SELECT COUNT(*) FROM semantic_facts WHERE namespace = ? AND stale_flag = 1 AND (valid_to IS NULL OR valid_to > ?) AND superseded_by IS NULL",
                    (ns, now_ts),
                ).fetchone()[0]
                facts_total = self._conn.execute(
                    "SELECT COUNT(*) FROM semantic_facts WHERE namespace = ?", (ns,)
                ).fetchone()[0]
                pb_active = self._conn.execute(
                    "SELECT COUNT(*) FROM procedural_playbooks WHERE namespace = ? AND status = 'active'", (ns,)
                ).fetchone()[0]
                pb_quar = self._conn.execute(
                    "SELECT COUNT(*) FROM procedural_playbooks WHERE namespace = ? AND status = 'quarantined'", (ns,)
                ).fetchone()[0]
                pb_stale = self._conn.execute(
                    "SELECT COUNT(*) FROM procedural_playbooks WHERE namespace = ? AND status = 'active' AND stale_flag = 1", (ns,)
                ).fetchone()[0]
                edges = self._conn.execute(
                    "SELECT COUNT(*) FROM memory_edges WHERE namespace = ?", (ns,)
                ).fetchone()[0]
            else:
                ns = "*"
                ep_total = self._conn.execute("SELECT COUNT(*) FROM raw_episodes").fetchone()[0]
                ep_uncons = self._conn.execute("SELECT COUNT(*) FROM raw_episodes WHERE consolidated = 0").fetchone()[0]
                facts_active = self._conn.execute(
                    "SELECT COUNT(*) FROM semantic_facts WHERE (valid_to IS NULL OR valid_to > ?) AND superseded_by IS NULL",
                    (now_ts,),
                ).fetchone()[0]
                facts_stale = self._conn.execute(
                    "SELECT COUNT(*) FROM semantic_facts WHERE stale_flag = 1 AND (valid_to IS NULL OR valid_to > ?) AND superseded_by IS NULL",
                    (now_ts,),
                ).fetchone()[0]
                facts_total = self._conn.execute("SELECT COUNT(*) FROM semantic_facts").fetchone()[0]
                pb_active = self._conn.execute("SELECT COUNT(*) FROM procedural_playbooks WHERE status = 'active'").fetchone()[0]
                pb_quar = self._conn.execute("SELECT COUNT(*) FROM procedural_playbooks WHERE status = 'quarantined'").fetchone()[0]
                pb_stale = self._conn.execute("SELECT COUNT(*) FROM procedural_playbooks WHERE status = 'active' AND stale_flag = 1").fetchone()[0]
                edges = self._conn.execute("SELECT COUNT(*) FROM memory_edges").fetchone()[0]

        db_bytes = 0
        for p in (self.db_path, Path(f"{self.db_path}-wal"), Path(f"{self.db_path}-shm")):
            try:
                if p.exists():
                    db_bytes += p.stat().st_size
            except OSError:
                pass

        return {
            "namespace": ns,
            "mode": get_memory_mode(),
            "db_path": str(self.db_path),
            "db_bytes": db_bytes,
            "episodes_total": int(ep_total),
            "episodes_unconsolidated": int(ep_uncons),
            "facts_total": int(facts_total),
            "facts_active": int(facts_active),
            "facts_stale": int(facts_stale),
            "playbooks_active": int(pb_active),
            "playbooks_stale": int(pb_stale),
            "playbooks_quarantined": int(pb_quar),
            "edges_total": int(edges),
        }

    # ------------------------------------------------------------------
    # Row Deserializers
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_episode(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(r["id"]),
            "namespace": str(r["namespace"]),
            "session_id": str(r["session_id"]),
            "swarm_id": str(r["swarm_id"]),
            "kind": str(r["kind"]),
            "content_verbatim": str(r["content_verbatim"]),
            "content_hash": str(r["content_hash"]),
            "git_sha": str(r["git_sha"]),
            "file_anchors": json.loads(r["file_anchors_json"] or "[]"),
            "trust_level": str(r["trust_level"]),
            "verified_by": str(r["verified_by"]),
            "consolidated": int(r["consolidated"]),
            "created_at": float(r["created_at"]),
            "expires_at": float(r["expires_at"]) if r["expires_at"] is not None else None,
        }

    @staticmethod
    def _row_to_fact(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(r["id"]),
            "namespace": str(r["namespace"]),
            "category": str(r["category"]),
            "claim": str(r["claim"]),
            "valid_from": float(r["valid_from"]),
            "valid_to": float(r["valid_to"]) if r["valid_to"] is not None else None,
            "observed_at": float(r["observed_at"]),
            "superseded_by": str(r["superseded_by"]) if r["superseded_by"] is not None else None,
            "git_anchor_sha": str(r["git_anchor_sha"]),
            "file_anchors": json.loads(r["file_anchors_json"] or "[]"),
            "source_episode_ids": json.loads(r["source_episode_ids_json"] or "[]"),
            "trust_level": str(r["trust_level"]),
            "verified_by": str(r["verified_by"]),
            "stale_flag": int(r["stale_flag"]),
            "confidence": float(r["confidence"]),
            "hit_count": int(r["hit_count"]),
        }

    @staticmethod
    def _row_to_playbook(r: sqlite3.Row) -> dict[str, Any]:
        return {
            "id": str(r["id"]),
            "namespace": str(r["namespace"]),
            "scope_pattern": str(r["scope_pattern"]),
            "rule_text": str(r["rule_text"]),
            "helpful_count": int(r["helpful_count"]),
            "harmful_count": int(r["harmful_count"]),
            "consecutive_failures": int(r["consecutive_failures"]) if "consecutive_failures" in r.keys() else 0,
            "source_episode_ids": json.loads(r["source_episode_ids_json"] or "[]"),
            "git_anchor_sha": str(r["git_anchor_sha"]),
            "file_anchors": json.loads(r["file_anchors_json"] or "[]"),
            "verified_by": str(r["verified_by"]),
            "trust_level": str(r["trust_level"]),
            "stale_flag": int(r["stale_flag"]),
            "status": str(r["status"]),
            "updated_at": float(r["updated_at"]),
        }


__all__ = [
    "ANTI_PARROT_HEADER",
    "AUTO_INJECT_MAX_LIMIT",
    "AUTO_INJECT_MIN_SCORE",
    "CODE_FACT_CATEGORIES",
    "DEFAULT_COOLDOWN_TURNS",
    "DEFAULT_MAX_PAIRWISE_JACCARD",
    "MAX_ORACLE_GUARDRAIL_CHARS",
    "MAX_SUPERSEDED_CLAIM_CHARS",
    "INELIGIBLE_PROMOTION_KINDS",
    "LocalMemoryAuth",
    "MemoryStore",
    "STALE_WARNING_TAG",
    "TRUSTED_VERIFIERS",
    "TRUST_ORDER",
    "UNANCHORED_CODE_TTL_SEC",
    "UntrustedGradingError",
    "UntrustedPromotionError",
    "VALID_MEMORY_MODES",
    "can_promote_to_l2",
    "capture_file_anchor",
    "default_memory_db_path",
    "format_recalled_context",
    "get_app_support_dir",
    "get_git_head_sha",
    "get_memory_mode",
    "min_trust",
    "normalize_trust",
    "scrub_secrets",
    "trust_rank",
    "verify_anchors",
    "workspace_sha16",
]
