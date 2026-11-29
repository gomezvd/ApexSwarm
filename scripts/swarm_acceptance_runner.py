"""Compatibility shim — canonical source lives in ``experimental/forge/swarm_acceptance_runner.py``."""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_impl = importlib.import_module("experimental.forge.swarm_acceptance_runner")
if __name__ == "__main__":
    if hasattr(_impl, "main"):
        raise SystemExit(_impl.main())
else:
    sys.modules[__name__] = _impl
