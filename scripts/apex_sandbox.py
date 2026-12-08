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


def _extract_executable_lines(source: str) -> dict[int, str]:
    """Return {1-based lineno: source_text} for executable statements inside `source`."""
    import ast as _ast

    out: dict[int, str] = {}
    raw_lines = source.splitlines()
    try:
        tree = _ast.parse(source)
    except SyntaxError:
        return out

    def _is_main_guard(node) -> bool:
        if not isinstance(node, _ast.If):
            return False
        test = node.test
        return (
            isinstance(test, _ast.Compare)
            and isinstance(test.left, _ast.Name)
            and test.left.id == "__name__"
        )

    def _walk(node):
        if _is_main_guard(node):
            return
        if isinstance(node, _ast.stmt):
            if (
                isinstance(node, _ast.Expr)
                and isinstance(node.value, _ast.Constant)
                and isinstance(node.value.value, str)
            ):
                return
            if not isinstance(node, (_ast.Import, _ast.ImportFrom, _ast.FunctionDef, _ast.AsyncFunctionDef, _ast.ClassDef)):
                ln = getattr(node, "lineno", None)
                if isinstance(ln, int) and 1 <= ln <= len(raw_lines):
                    txt = raw_lines[ln - 1].strip()
                    if txt and not txt.startswith("#"):
                        out[ln] = txt
        for child in _ast.iter_child_nodes(node):
            _walk(child)

    _walk(tree)
    return out


def execute_with_coverage(
    candidate_src: str,
    test_suites: list[str] | None = None,
    *,
    timeout: int = 5,
    input_texts: list[str] | None = None,
    require_isolation: bool = False,
) -> dict:
    """SWE-Fuzz (arXiv:2612.11350) OS-sandboxed coverage probe via stdlib `sys.settrace`."""
    exec_map = _extract_executable_lines(candidate_src)
    if not exec_map:
        return {
            "executable_lines": [],
            "covered_lines": [],
            "uncovered_lines": [],
            "coverage_ratio": 1.0,
            "passed_all": True,
        }

    suites = [s for s in (test_suites or []) if isinstance(s, str) and s.strip()]
    inputs = [x for x in (input_texts or []) if isinstance(x, str)]
    sentinel = "__APEX_COV_JSON__:"

    driver = (
        "import io, json, sys\n"
        f"_CAND_SRC = {candidate_src!r}\n"
        f"_SUITES = {suites!r}\n"
        f"_INPUTS = {inputs!r}\n"
        "_HIT = set()\n"
        "def _tracer(frame, event, arg):\n"
        "    if event == 'line' and frame.f_code.co_filename == '<candidate>':\n"
        "        _HIT.add(frame.f_lineno)\n"
        "    return _tracer\n"
        "_passed = True\n"
        "_code = compile(_CAND_SRC, '<candidate>', 'exec')\n"
        "if _INPUTS:\n"
        "    for _inp in _INPUTS:\n"
        "        _ns = {'__name__': '__main__'}\n"
        "        _old_in, _old_out = sys.stdin, sys.stdout\n"
        "        sys.stdin, sys.stdout = io.StringIO(_inp), io.StringIO()\n"
        "        sys.settrace(_tracer)\n"
        "        try:\n"
        "            exec(_code, _ns)\n"
        "        except SystemExit as _se:\n"
        "            if _se.code not in (None, 0):\n"
        "                _passed = False\n"
        "        except Exception:\n"
        "            _passed = False\n"
        "        finally:\n"
        "            sys.settrace(None)\n"
        "            sys.stdin, sys.stdout = _old_in, _old_out\n"
        "if _SUITES or not _INPUTS:\n"
        "    _ns = {'__name__': 'candidate_mod'}\n"
        "    sys.settrace(_tracer)\n"
        "    try:\n"
        "        exec(_code, _ns)\n"
        "    except Exception:\n"
        "        _passed = False\n"
        "    finally:\n"
        "        sys.settrace(None)\n"
        "    for _s in _SUITES:\n"
        "        sys.settrace(_tracer)\n"
        "        try:\n"
        "            exec(compile(_s, '<suite>', 'exec'), _ns)\n"
        "        except Exception:\n"
        "            _passed = False\n"
        "        finally:\n"
        "            sys.settrace(None)\n"
        f"print({sentinel!r} + json.dumps({{'covered': sorted(_HIT), 'passed': _passed}}))\n"
    )
    proc = execute(driver, node=None, timeout=timeout, require_isolation=require_isolation)
    covered_set: set[int] = set()
    passed_all = False
    for ln in reversed((proc.stdout or "").splitlines()):
        if ln.startswith(sentinel):
            try:
                payload = json.loads(ln[len(sentinel):])
                covered_set = {int(x) for x in payload.get("covered", []) if int(x) in exec_map}
                passed_all = bool(payload.get("passed", False))
            except Exception:
                pass
            break
    exec_sorted = sorted(exec_map.keys())
    uncovered = [(ln, exec_map[ln]) for ln in exec_sorted if ln not in covered_set]
    cov_ratio = (len(covered_set) / len(exec_sorted)) if exec_sorted else 1.0
    return {
        "executable_lines": exec_sorted,
        "covered_lines": sorted(covered_set),
        "uncovered_lines": uncovered,
        "coverage_ratio": round(cov_ratio, 4),
        "passed_all": passed_all and proc.returncode == 0,
    }
