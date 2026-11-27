#!/usr/bin/env python3
"""Maintain the local-only Oh My Pi (omp) provider and config for IALocal Control."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

try:
    import yaml  # type: ignore
except ImportError:
    yaml = None

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ialocal_client_metadata import model_metadata  # noqa: E402


def _load_yaml_or_json(path: Path) -> dict:
    if not path.is_file():
        return {}
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return {}
    if yaml is not None:
        loaded = yaml.safe_load(raw)
        return loaded if isinstance(loaded, dict) else {}
    try:
        loaded = json.loads(raw)
        return loaded if isinstance(loaded, dict) else {}
    except json.JSONDecodeError:
        return {}


def _dump_yaml_or_json(data: dict) -> str:
    if yaml is not None:
        return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)
    return json.dumps(data, indent=2, ensure_ascii=False) + "\n"


def configure(
    base_url: str,
    model_id: str,
    api_key: str,
    provider: str,
    config_dir: str,
) -> dict[str, str]:
    metadata = model_metadata(base_url, model_id)
    cfg_root = Path(config_dir).expanduser()
    cfg_root.mkdir(parents=True, exist_ok=True)

    models_yml = cfg_root / "models.yml"
    legacy_json = cfg_root / "models.json"
    data = _load_yaml_or_json(models_yml)
    if not data and legacy_json.is_file():
        data = _load_yaml_or_json(legacy_json)

    providers = data.setdefault("providers", {})
    if not isinstance(providers, dict):
        providers = {}
        data["providers"] = providers

    entry = providers.get(provider)
    if not isinstance(entry, dict):
        entry = {}
        providers[provider] = entry

    entry["baseUrl"] = base_url
    entry["api"] = "openai-completions"
    entry["apiKey"] = api_key or "local"
    entry["compat"] = {
        "supportsDeveloperRole": False,
        "supportsReasoningEffort": True,
        "maxTokensField": "max_tokens",
    }

    models = entry.setdefault("models", [])
    if not isinstance(models, list):
        models = []
        entry["models"] = models

    model_entry = next((m for m in models if isinstance(m, dict) and m.get("id") == model_id), None)
    if model_entry is None:
        model_entry = {"id": model_id}
        models.append(model_entry)
    model_entry.update(
        {
            "name": model_id,
            "contextWindow": int(metadata["context"]),
            "maxTokens": int(metadata["output"]),
            "input": ["text", "image"] if metadata["vision"] else ["text"],
            "reasoning": True,
            "cost": {"input": 0, "output": 0, "cacheRead": 0, "cacheWrite": 0},
        }
    )

    models_yml.write_text(_dump_yaml_or_json(data), encoding="utf-8")
    os.chmod(models_yml, 0o600)
    if legacy_json.is_file():
        legacy_json.unlink(missing_ok=True)

    effort = str(metadata["effort"])
    cli_thinking = "off" if effort in {"none", "off"} else ("medium" if effort == "on" else effort)
    default_thinking = "minimal" if cli_thinking == "off" else cli_thinking
    reserve_tokens = (
        int(metadata["reserve"])
        if model_id == "clover-35b-a3b"
        else min(max(1024, int(metadata["context"]) // 2), int(metadata["output"]) + 1024)
    )

    result = {
        "models_path": str(models_yml),
        "cli_thinking": cli_thinking,
        "default_thinking": default_thinking,
        "reserve_tokens": str(reserve_tokens),
        "context": str(metadata["context"]),
        "kapitsa": "1" if metadata.get("kapitsa") else "0",
    }
    return result


if __name__ == "__main__":
    info = configure(*sys.argv[1:6])
    if "--shell" in sys.argv:
        print(info["default_thinking"], info["cli_thinking"], info["reserve_tokens"], info["kapitsa"], sep="\t")
    else:
        print(f"[omp] provider '{sys.argv[4]}' -> {sys.argv[1]} ({sys.argv[2]} · thinking={info['cli_thinking']})")
