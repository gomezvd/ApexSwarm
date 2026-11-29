#!/usr/bin/env python3
"""Single-Source-of-Truth (SSOT) drift verifier and sync tool for ApexSwarm.

Treats ApexSwarm/ as the Single Source of Truth for all shared runtime files
and compares SHA256 hashes against:
  1. Parent repository root (default: ApexSwarm/.., e.g. next-lm_v1.0/)
  2. Bundled macOS app runtime (ApexSwarm Control.app/Contents/Resources/ApexRuntime/)
     whenever present (strictly checking the embedded runtime subset).

Usage examples:
    python3 ApexSwarm/scripts/sync_and_verify.py --check
    python3 ApexSwarm/scripts/sync_and_verify.py --check --json
    python3 ApexSwarm/scripts/sync_and_verify.py --sync-to-root /path/to/root --dry-run
    python3 ApexSwarm/scripts/sync_and_verify.py --sync-to-root /path/to/root
"""

from __future__ import annotations

import argparse
import fnmatch
import hashlib
import json
import shutil
import sys
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

EXCLUDED_REL_PATHS: frozenset[str] = frozenset({
    "inkling_lab/server.py",
})

TRACKED_PATTERNS: tuple[str, ...] = (
    "inkling_lab/*.py",
    "inkling_lab/web_ui.html",
    "scripts/apex_*.py",
    "scripts/swarm_code_utils.py",
    "scripts/mflux_server.py",
    "scripts/start_apexswarm_stack.sh",
    "scripts/bootstrap_apexswarm.sh",
    "scripts/launch_*_apexswarm.sh",
    "scripts/build_windows_zip.sh",
    "macos/ApexSwarmControlApp/build_app.sh",
    "windows/*.ps1",
    "windows/*.bat",
    "windows/*.iss",
)

# Exact runtime subset embedded by macos/ApexSwarmControlApp/build_app.sh into ApexRuntime/.
# Non-app files (e.g. windows/*, build scripts, offline eval/bench scripts) are excluded so
# they are reported as N/A rather than falsely flagged as app_missing.
APP_RUNTIME_PATTERNS: tuple[str, ...] = (
    "inkling_lab/*.py",
    "inkling_lab/web_ui.html",
    "scripts/apex_swarm.py",
    "scripts/apex_review.py",
    "scripts/apex_sandbox.py",
    "scripts/apex_utils.py",
    "scripts/swarm_code_utils.py",
    "scripts/apex_component_swarm.py",
    "scripts/apex_brute_fuzzer.py",
    "scripts/apex_verify_guards.py",
    "scripts/bootstrap_apexswarm.sh",
    "scripts/start_apexswarm_stack.sh",
    "scripts/launch_*_apexswarm.sh",
)

APP_RUNTIME_CANDIDATES: tuple[str, ...] = (
    "output/apps/ApexSwarm Control.app/Contents/Resources/ApexRuntime",
    "ApexSwarm Control.app/Contents/Resources/ApexRuntime",
)


@dataclass(frozen=True)
class FileDriftRecord:
    rel_path: str
    ssot_sha256: str
    root_status: str  # "OK" | "DRIFT" | "MISSING"
    root_sha256: str | None
    app_status: str  # "OK" | "DRIFT" | "MISSING" | "N/A" | "ABSENT"
    app_sha256: str | None
    has_drift: bool


@dataclass(frozen=True)
class VerificationReport:
    ssot_dir: str
    root_dir: str
    app_runtime_dir: str | None
    app_runtime_present: bool
    total_files: int
    ok_count: int
    root_drift_count: int
    root_missing_count: int
    app_drift_count: int
    app_missing_count: int
    has_drift: bool
    records: list[FileDriftRecord]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ssot_dir": self.ssot_dir,
            "root_dir": self.root_dir,
            "app_runtime_dir": self.app_runtime_dir,
            "app_runtime_present": self.app_runtime_present,
            "total_files": self.total_files,
            "ok_count": self.ok_count,
            "root_drift_count": self.root_drift_count,
            "root_missing_count": self.root_missing_count,
            "app_drift_count": self.app_drift_count,
            "app_missing_count": self.app_missing_count,
            "has_drift": self.has_drift,
            "records": [asdict(r) for r in self.records],
        }


def sha256_file(path: Path) -> str:
    """Compute hex SHA256 digest of a file using chunked reads."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _match_rel_pattern(rel_path: str, pattern: str) -> bool:
    """Match a POSIX relative path against a glob pattern segment-by-segment."""
    rel_parts = rel_path.split("/")
    pat_parts = pattern.split("/")
    if len(rel_parts) != len(pat_parts):
        return False
    return all(fnmatch.fnmatchcase(r, p) for r, p in zip(rel_parts, pat_parts))


def is_app_runtime_file(
    rel_path: str,
    app_patterns: Sequence[str] = APP_RUNTIME_PATTERNS,
    excluded: frozenset[str] = EXCLUDED_REL_PATHS,
) -> bool:
    """Return True iff rel_path belongs to the runtime subset embedded by build_app.sh."""
    if rel_path in excluded:
        return False
    return any(_match_rel_pattern(rel_path, pat) for pat in app_patterns)


def discover_tracked_files(
    ssot_dir: Path,
    patterns: Sequence[str] = TRACKED_PATTERNS,
    excluded: frozenset[str] = EXCLUDED_REL_PATHS,
) -> list[str]:
    """Return sorted relative POSIX paths matching tracked patterns under ssot_dir."""
    found: set[str] = set()
    for pattern in patterns:
        for candidate in ssot_dir.glob(pattern):
            if candidate.is_file():
                rel = candidate.relative_to(ssot_dir).as_posix()
                if rel not in excluded:
                    found.add(rel)
    return sorted(found)


def resolve_app_runtime_dir(
    ssot_dir: Path,
    root_dir: Path,
    explicit: Path | None = None,
) -> Path | None:
    """Locate bundled ApexSwarm Control.app ApexRuntime directory if present."""
    if explicit is not None:
        return explicit.resolve()
    for base in (root_dir, ssot_dir):
        for rel in APP_RUNTIME_CANDIDATES:
            cand = base / rel
            if cand.is_dir():
                return cand.resolve()
    return None


def verify_drift(
    ssot_dir: Path,
    root_dir: Path,
    app_runtime_dir: Path | None = None,
    patterns: Sequence[str] = TRACKED_PATTERNS,
    app_patterns: Sequence[str] = APP_RUNTIME_PATTERNS,
) -> VerificationReport:
    """Compare SHA256 hashes of tracked files across SSOT, root, and optional .app runtime."""
    ssot = ssot_dir.resolve()
    root = root_dir.resolve()
    app_dir = resolve_app_runtime_dir(ssot, root, explicit=app_runtime_dir)
    app_present = app_dir is not None and app_dir.is_dir()

    tracked = discover_tracked_files(ssot, patterns=patterns)
    records: list[FileDriftRecord] = []
    ok_count = 0
    root_drift_count = 0
    root_missing_count = 0
    app_drift_count = 0
    app_missing_count = 0

    for rel in tracked:
        src = ssot / rel
        ssot_hash = sha256_file(src)

        root_file = root / rel
        if not root_file.is_file():
            root_status = "MISSING"
            root_hash: str | None = None
            root_missing_count += 1
        else:
            root_hash = sha256_file(root_file)
            if root_hash == ssot_hash:
                root_status = "OK"
            else:
                root_status = "DRIFT"
                root_drift_count += 1

        if not app_present or app_dir is None:
            app_status = "ABSENT"
            app_hash: str | None = None
        elif not is_app_runtime_file(rel, app_patterns=app_patterns):
            app_status = "N/A"
            app_hash = None
        else:
            app_file = app_dir / rel
            if not app_file.is_file():
                app_status = "MISSING"
                app_hash = None
                app_missing_count += 1
            else:
                app_hash = sha256_file(app_file)
                if app_hash == ssot_hash:
                    app_status = "OK"
                else:
                    app_status = "DRIFT"
                    app_drift_count += 1

        file_has_drift = (root_status != "OK") or (app_status in ("DRIFT", "MISSING"))
        if not file_has_drift:
            ok_count += 1

        records.append(
            FileDriftRecord(
                rel_path=rel,
                ssot_sha256=ssot_hash,
                root_status=root_status,
                root_sha256=root_hash,
                app_status=app_status,
                app_sha256=app_hash,
                has_drift=file_has_drift,
            )
        )

    has_drift = (
        root_drift_count + root_missing_count + app_drift_count + app_missing_count
    ) > 0
    return VerificationReport(
        ssot_dir=str(ssot),
        root_dir=str(root),
        app_runtime_dir=str(app_dir) if app_dir is not None else None,
        app_runtime_present=app_present,
        total_files=len(records),
        ok_count=ok_count,
        root_drift_count=root_drift_count,
        root_missing_count=root_missing_count,
        app_drift_count=app_drift_count,
        app_missing_count=app_missing_count,
        has_drift=has_drift,
        records=records,
    )


def sync_to_root(
    ssot_dir: Path,
    target_root: Path,
    *,
    dry_run: bool = False,
    patterns: Sequence[str] = TRACKED_PATTERNS,
) -> dict[str, Any]:
    """Copy changed or missing tracked files from ssot_dir into target_root."""
    ssot = ssot_dir.resolve()
    dst_root = target_root.resolve()
    if ssot == dst_root:
        raise ValueError(f"Refusing to sync SSOT onto itself: {ssot}")

    tracked = discover_tracked_files(ssot, patterns=patterns)
    copied: list[str] = []
    created: list[str] = []
    unchanged: list[str] = []

    for rel in tracked:
        src = ssot / rel
        dst = dst_root / rel
        src_hash = sha256_file(src)
        if dst.is_file() and sha256_file(dst) == src_hash:
            unchanged.append(rel)
            continue

        is_new = not dst.is_file()
        if not dry_run:
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        if is_new:
            created.append(rel)
        else:
            copied.append(rel)

    return {
        "ssot_dir": str(ssot),
        "target_root": str(dst_root),
        "dry_run": dry_run,
        "total_files": len(tracked),
        "updated_count": len(copied),
        "created_count": len(created),
        "unchanged_count": len(unchanged),
        "updated": copied,
        "created": created,
        "unchanged": unchanged,
    }


def format_drift_table(report: VerificationReport) -> str:
    """Format a clean human-readable drift table."""
    path_w = max([len("FILE"), *(len(r.rel_path) for r in report.records)], default=4)
    app_display = report.app_runtime_dir if report.app_runtime_dir else "(not present)"
    app_suffix = "" if report.app_runtime_present else " [absent]"
    hdr_file = "FILE"
    hdr_sha = "SSOT SHA256"
    hdr_root = "ROOT"
    hdr_app = "APP"
    sep_file = "-" * path_w
    sep_sha = "-" * 12
    sep_root = "-" * 7
    sep_app = "-" * 7
    lines: list[str] = [
        f"SSOT:        {report.ssot_dir}",
        f"Root:        {report.root_dir}",
        f"AppRuntime:  {app_display}{app_suffix}",
        "",
        f"{hdr_file:<{path_w}}  {hdr_sha:<12}  {hdr_root:<7}  {hdr_app:<7}",
        f"{sep_file}  {sep_sha}  {sep_root}  {sep_app}",
    ]
    for rec in report.records:
        app_col = "-" if rec.app_status in ("N/A", "ABSENT") else rec.app_status
        lines.append(
            f"{rec.rel_path:<{path_w}}  {rec.ssot_sha256[:12]:<12}  {rec.root_status:<7}  {app_col:<7}"
        )
    lines.append("")
    status_label = "DRIFT DETECTED" if report.has_drift else "ALL IN SYNC"
    lines.append(
        f"Summary: {status_label} "
        f"(total={report.total_files}, ok={report.ok_count}, "
        f"root_drift={report.root_drift_count}, root_missing={report.root_missing_count}, "
        f"app_drift={report.app_drift_count}, app_missing={report.app_missing_count})"
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    default_ssot = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(
        description="Verify SHA256 drift across ApexSwarm SSOT, parent root, and .app runtime, or sync SSOT -> root."
    )
    parser.add_argument(
        "--ssot",
        type=Path,
        default=default_ssot,
        help=f"Single-Source-of-Truth ApexSwarm directory (default: {default_ssot})",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Parent/target root directory to compare against (default: <ssot>/..)",
    )
    parser.add_argument(
        "--app-runtime",
        type=Path,
        default=None,
        help="Optional path to ApexSwarm Control.app/Contents/Resources/ApexRuntime",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Compare SHA256 hashes and exit non-zero (1) if any drift is found.",
    )
    parser.add_argument(
        "--sync-to-root",
        type=Path,
        default=None,
        metavar="ROOT_DIR",
        help="Copy changed/missing tracked files from SSOT into ROOT_DIR.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="With --sync-to-root, show planned copies without writing files.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit machine-readable JSON output.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    ssot_dir: Path = args.ssot.resolve()
    if not ssot_dir.is_dir():
        print(f"[sync_and_verify] SSOT directory not found: {ssot_dir}", file=sys.stderr)
        return 2

    do_sync = args.sync_to_root is not None
    do_check = args.check or not do_sync

    sync_result: dict[str, Any] | None = None
    if do_sync:
        target_root = args.sync_to_root.resolve()
        sync_result = sync_to_root(ssot_dir, target_root, dry_run=args.dry_run)
        if not do_check:
            if args.as_json:
                print(json.dumps(sync_result, indent=2))
            else:
                mode = "DRY-RUN" if args.dry_run else "SYNC"
                src_s = sync_result["ssot_dir"]
                dst_s = sync_result["target_root"]
                upd_n = sync_result["updated_count"]
                cre_n = sync_result["created_count"]
                unc_n = sync_result["unchanged_count"]
                print(
                    f"[{mode}] {src_s} -> {dst_s}: "
                    f"updated={upd_n}, created={cre_n}, unchanged={unc_n}"
                )
                for rel in sync_result["created"]:
                    print(f"  + {rel}")
                for rel in sync_result["updated"]:
                    print(f"  ~ {rel}")
            return 0

    root_dir = (
        args.root.resolve()
        if args.root is not None
        else (args.sync_to_root.resolve() if do_sync else ssot_dir.parent)
    )
    report = verify_drift(ssot_dir, root_dir, app_runtime_dir=args.app_runtime)

    if args.as_json:
        payload: dict[str, Any] = report.to_dict()
        if sync_result is not None:
            payload["sync"] = sync_result
        print(json.dumps(payload, indent=2))
    else:
        if sync_result is not None:
            mode = "DRY-RUN" if args.dry_run else "SYNC"
            upd_n = sync_result["updated_count"]
            cre_n = sync_result["created_count"]
            unc_n = sync_result["unchanged_count"]
            print(f"[{mode}] updated={upd_n}, created={cre_n}, unchanged={unc_n}\n")
        print(format_drift_table(report))

    return 1 if report.has_drift else 0


if __name__ == "__main__":
    raise SystemExit(main())
