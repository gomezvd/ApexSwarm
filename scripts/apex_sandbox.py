"""Bounded, offline cross-platform worker for generated programs and the catalog harnesses.

- macOS (`darwin`): Apple Seatbelt (`sandbox-exec`) + `resource.setrlimit` + RSS guard.
- Windows (`win32`): isolated temp directory, minimal env, Python network/subprocess
  import guard (`-I -B -S`), `CREATE_NO_WINDOW`, and hard wall-clock timeout.
- Linux (`linux`): isolated temp directory, `resource.setrlimit` (CPU/FSIZE/CORE/AS),
  Python network/subprocess import guard (`-I -B -S`), and hard wall-clock timeout.
"""

import json
import math
import os
import subprocess
import sys
import tempfile
import time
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
                + _BLOCKED_NET_HOOK
            )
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
            ) as proc:
                try:
                    proc.wait(timeout=timeout + 1)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                    raise subprocess.TimeoutExpired(command, timeout)
            stdout.seek(0)
            stderr.seek(0)
            return subprocess.CompletedProcess(
                command,
                proc.returncode,
                stdout.read(65536).decode(errors="replace"),
                stderr.read(65536).decode(errors="replace"),
            )


def run(command, *, timeout, input_text=None, **unused):
    """subprocess.run-compatible adapter for a Python or Node source file."""
    binary = Path(command[0]).resolve()
    source = Path(command[-1]).resolve()
    python = Path(sys.executable).resolve()
    is_python = _is_python_binary(binary, python)
    if not is_python and not _is_node_binary(binary):
        raise ValueError(f"Unsupported interpreter: {binary}")

    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file():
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
    stdlib = base / "lib" / f"python{sys.version_info.major}.{sys.version_info.minor}"
    profile = f"""(version 1)
    (deny default)
    (import "dyld-support.sb")
    (allow sysctl-read)
    (allow file-read-metadata)
    (allow file-map-executable (subpath "/System/Library") (subpath "/usr/lib")
      (subpath {quote(stdlib)}) (literal {quote(binary)}) (literal {quote(python)}))
    (allow file-read* (subpath "/System/Library") (subpath "/usr/lib")
      (literal "/dev/null") (literal "/dev/urandom") (literal "/dev/random")
      (subpath {quote(stdlib)}) (literal {quote(base / "lib" / "libpython3.12.dylib")})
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
        ) as proc:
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
                        proc.kill()
                        proc.wait()
                        raise subprocess.TimeoutExpired(command, timeout)
        stdout.seek(0)
        stderr.seek(0)
        return subprocess.CompletedProcess(
            command,
            proc.returncode,
            stdout.read(65536).decode(errors="replace"),
            stderr.read(65536).decode(errors="replace"),
        )


def execute(source, *, node=None, timeout=4, input_text=None):
    suffix = ".cjs" if node else ".py"
    fd, tmp_name = tempfile.mkstemp(suffix=suffix, prefix="apex_exec_")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as script:
            script.write(source)
            script.flush()
        binary = node or sys.executable
        try:
            return run([binary, tmp_name], timeout=timeout, input_text=input_text)
        except subprocess.TimeoutExpired:
            return subprocess.CompletedProcess([binary], 124, "", "time limit exceeded")
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
