"""Bounded cross-platform worker for generated programs and catalog harnesses.

- macOS (`darwin`): Apple Seatbelt (`sandbox-exec`) + `resource.setrlimit` + RSS guard.
- Windows (`win32`): isolated temp directory, minimal env, Python network/subprocess
  import guard (`-I -B -S`), `CREATE_NO_WINDOW`, and hard wall-clock timeout.
- Linux (`linux`): isolated temp directory, Python resource limits (CPU/FSIZE/CORE/AS/NPROC),
  Python network/subprocess import guard (`-I -B -S`), and hard wall-clock timeout.
"""

import json
import math
import os
import signal
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path


_BLOCKED_NET_HOOK = (
    "import builtins, os, runpy, sys\n"
    "_BLOCKED = {'socket', '_socket', 'ssl', '_ssl', 'urllib', 'urllib.request', 'http', 'http.client', "
    "'ftplib', 'smtplib', 'poplib', 'imaplib', 'telnetlib', 'subprocess', 'webbrowser', 'ctypes', '_ctypes'}\n"
    "_orig_import = builtins.__import__\n"
    "def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):\n"
    "    root = (name or '').split('.')[0]\n"
    "    if name in _BLOCKED or root in _BLOCKED:\n"
    "        raise ImportError(f'Sandbox blocked module: {name}')\n"
    "    return _orig_import(name, globals, locals, fromlist, level)\n"
    "builtins.__import__ = _safe_import\n"
    "target = sys.argv[1]\n"
    "sys.argv = [target]\n"
    "runpy.run_path(target, run_name='__main__')\n"
)


def _is_python_binary(binary: Path, python: Path) -> bool:
    if binary == python:
        return True
    name = binary.name.lower()
    return name in ("python", "python3", "python.exe", "python3.exe") or name.startswith("python3.")


def _is_node_binary(binary: Path) -> bool:
    return binary.name.lower() in ("node", "node.exe")


def supports_os_isolation():
    return sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file()


@lru_cache(maxsize=4)
def _node_libraries(binary: Path) -> tuple[Path, ...]:
    """Allow only the actual non-system dylibs used by this Node installation."""
    libraries: set[Path] = set()
    pending = [binary]
    while pending:
        image = pending.pop()
        try:
            listing = subprocess.run(
                ["/usr/bin/otool", "-L", str(image)], capture_output=True, text=True, timeout=2
            )
        except (OSError, subprocess.TimeoutExpired):
            break
        for line in listing.stdout.splitlines()[1:]:
            path = line.strip().split(" (compatibility version", 1)[0]
            if not path.startswith("/") or path.startswith(("/System/Library/", "/usr/lib/")):
                continue
            dependency = Path(path).resolve()
            if dependency != binary and dependency not in libraries and dependency.is_file():
                libraries.add(dependency)
                pending.append(dependency)
    return tuple(sorted(libraries))


def _terminate_worker(proc):
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except (ProcessLookupError, OSError):
        pass
    try:
        proc.wait(timeout=1.0)
    except Exception:
        pass


class _SandboxScope:
    """Tracks live sandbox child processes inside a request/task scope for guaranteed cleanup."""

    def __init__(self):
        self._lock = threading.Lock()
        self._procs: set = set()
        self._cancelled = False

    def register(self, proc) -> bool:
        with self._lock:
            if self._cancelled:
                _terminate_worker(proc)
                return False
            self._procs.add(proc)
            return True

    def unregister(self, proc) -> None:
        with self._lock:
            self._procs.discard(proc)

    def cancel(self) -> int:
        with self._lock:
            self._cancelled = True
            live = list(self._procs)
            self._procs.clear()
        killed = 0
        for p in live:
            if p.poll() is None:
                _terminate_worker(p)
                killed += 1
        return killed


_CURRENT_SCOPE: ContextVar[_SandboxScope | None] = ContextVar("apex_sandbox_scope", default=None)


@contextmanager
def sandbox_scope():
    """Context manager that kills any lingering sandbox process groups on exit or cancellation."""
    scope = _SandboxScope()
    token = _CURRENT_SCOPE.set(scope)
    try:
        yield scope
    finally:
        scope.cancel()
        _CURRENT_SCOPE.reset(token)


def _run_portable(command, *, binary: Path, source: Path, python: Path, is_python: bool, timeout, input_text=None):
    """Cross-platform bounded runner for Windows (`win32`) and Linux."""
    cpu = max(1, math.ceil(timeout))
    if is_python:
        if sys.platform != "win32":
            setup = (
                "import resource\n"
                f"resource.setrlimit(resource.RLIMIT_CPU, ({cpu}, {cpu + 1}))\n"
                "resource.setrlimit(resource.RLIMIT_FSIZE, (65536, 65536))\n"
                "resource.setrlimit(resource.RLIMIT_CORE, (0, 0))\n"
            )
            if sys.platform.startswith("linux"):
                setup += (
                    "for kind, cap in ((resource.RLIMIT_AS, 536870912), (resource.RLIMIT_NPROC, 64)):\n"
                    "    soft, hard = resource.getrlimit(kind)\n"
                    "    bound = min(x for x in (soft, hard, cap) if x != resource.RLIM_INFINITY)\n"
                    "    resource.setrlimit(kind, (bound, bound))\n"
                )
            setup += _BLOCKED_NET_HOOK
        else:
            setup = _BLOCKED_NET_HOOK
        argv = [str(binary), "-I", "-B", "-S", "-c", setup, str(source)]
    else:
        argv = [str(binary), "--jitless", "--max-old-space-size=128", str(source)]

    env = {"LC_ALL": "C"}
    if sys.platform == "win32":
        for keep in ("SYSTEMROOT", "WINDIR", "COMSPEC"):
            if os.environ.get(keep):
                env[keep] = os.environ[keep]
        env["PYTHONUTF8"] = "1"
        env["PYTHONIOENCODING"] = "utf-8"
        env["NO_PROXY"] = "*"
    else:
        env["PATH"] = "/usr/bin:/bin"

    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    with tempfile.TemporaryDirectory(prefix="apex_sbx_") as workdir:
        with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr, tempfile.TemporaryFile() as stdin_f:
            if input_text is not None:
                stdin_f.write(input_text.encode("utf-8"))
                stdin_f.seek(0)
                stdin_arg = stdin_f
            else:
                stdin_arg = subprocess.DEVNULL
            with subprocess.Popen(
                argv,
                cwd=workdir,
                env=env,
                stdin=stdin_arg,
                stdout=stdout,
                stderr=stderr,
                creationflags=creationflags,
                start_new_session=os.name == "posix",
            ) as proc:
                try:
                    proc.wait(timeout=timeout + 1)
                except subprocess.TimeoutExpired:
                    _terminate_worker(proc)
                    raise subprocess.TimeoutExpired(command, timeout)
            stdout.seek(0)
            stderr.seek(0)
            return subprocess.CompletedProcess(
                command,
                proc.returncode,
                stdout.read(65536).decode(errors="replace"),
                stderr.read(65536).decode(errors="replace"),
            )


def run(command, *, timeout, input_text=None, require_isolation=False, **unused):
    """subprocess.run-compatible adapter for a Python or Node source file."""
    binary = Path(command[0]).resolve()
    source = Path(command[-1]).resolve()
    python = Path(sys.executable).resolve()
    is_python = _is_python_binary(binary, python)
    if not is_python and not _is_node_binary(binary):
        raise ValueError(f"Unsupported interpreter: {binary}")

    if not supports_os_isolation():
        if require_isolation:
            raise RuntimeError("OS isolation is unavailable for this worker")
        return _run_portable(
            command,
            binary=binary,
            source=source,
            python=python,
            is_python=is_python,
            timeout=timeout,
            input_text=input_text,
        )

    def quote(path):
        return json.dumps(str(path))

    base = Path(sys.base_prefix).resolve()
    version = f"{sys.version_info.major}.{sys.version_info.minor}"
    stdlib = base / "lib" / f"python{version}"
    libraries = (
        base / "lib" / f"libpython{version}.dylib",
        *(() if is_python else _node_libraries(binary)),
    )
    library_rules = " ".join(f"(literal {quote(path)})" for path in libraries)
    profile = f"""(version 1)
    (deny default)
    (import "dyld-support.sb")
    (allow sysctl-read)
    (allow file-read-metadata)
    (allow file-map-executable (subpath "/System/Library") (subpath "/usr/lib")
      (subpath {quote(stdlib)}) {library_rules} (literal {quote(binary)}) (literal {quote(python)}))
    (allow file-read* (subpath "/System/Library") (subpath "/usr/lib")
      (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random")
      (subpath {quote(stdlib)}) {library_rules}
      (literal {quote(source)}) (literal {quote(binary)}) (literal {quote(python)}))
    (allow process-exec (literal {quote(binary)}) (literal {quote(python)}))
    (allow signal (target self))"""
    child = [
        str(binary),
        *(
            ["-I", "-B", "-S"]
            if is_python
            else ["--jitless", "--max-old-space-size=128"]
        ),
        str(source),
    ]
    cpu = max(1, math.ceil(timeout))
    # Set hard limits in a fresh interpreter before the generated source starts.
    setup = (
        "import os,resource,sys\n"
        f"resource.setrlimit(resource.RLIMIT_CPU, ({cpu},{cpu + 1}))\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE,(65536,65536))\n"
        "resource.setrlimit(resource.RLIMIT_CORE,(0,0))\n"
        "os.execv(sys.argv[1],sys.argv[1:])"
    )
    with tempfile.TemporaryFile() as stdout, tempfile.TemporaryFile() as stderr, tempfile.TemporaryFile() as stdin_f:
        if input_text is not None:
            stdin_f.write(input_text.encode("utf-8"))
            stdin_f.seek(0)
            stdin_arg = stdin_f
        else:
            stdin_arg = subprocess.DEVNULL
        with subprocess.Popen(
            [
                "/usr/bin/sandbox-exec",
                "-p",
                profile,
                str(python),
                "-I",
                "-B",
                "-S",
                "-c",
                setup,
                *child,
            ],
            cwd="/",
            env={"LC_ALL": "C", "PATH": "/usr/bin:/bin"},
            stdin=stdin_arg,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        ) as proc:
            scope = _CURRENT_SCOPE.get()
            if scope is not None and not scope.register(proc):
                raise subprocess.TimeoutExpired(command, 0)
            try:
                deadline = time.monotonic() + timeout + 1
                while proc.poll() is None:
                    try:
                        proc.wait(timeout=0.1)
                    except subprocess.TimeoutExpired:
                        rss = subprocess.run(
                            ["/bin/ps", "-o", "rss=", "-p", str(proc.pid)],
                            capture_output=True,
                        )
                        if (
                            time.monotonic() >= deadline
                            or int(rss.stdout.strip() or 0) > 512 * 1024
                        ):
                            _terminate_worker(proc)
                            raise subprocess.TimeoutExpired(command, timeout)
            finally:
                if scope is not None:
                    scope.unregister(proc)
        stdout.seek(0)
        stderr.seek(0)
        return subprocess.CompletedProcess(
            command,
            proc.returncode,
            stdout.read(65536).decode(errors="replace"),
            stderr.read(65536).decode(errors="replace"),
        )


def execute(source, *, node=None, timeout=4, input_text=None, require_isolation=False):
    suffix = ".cjs" if node else ".py"
    fd, tmp_name = tempfile.mkstemp(suffix=suffix, prefix="apex_exec_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as script:
            script.write(source)
            script.flush()
        binary = node or sys.executable
        try:
            return run(
                [binary, tmp_name], timeout=timeout, input_text=input_text,
                require_isolation=require_isolation,
            )
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess([binary], 124, "", "time limit exceeded")
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
