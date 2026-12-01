"""Configuration loading utilities supporting YAML (via PyYAML if installed) or JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict


def load_config(path: str | Path) -> Dict[str, Any]:
    """Load a JSON or YAML configuration file without requiring PyYAML for JSON-formatted YAML."""
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    try:
        import yaml  # type: ignore

        data = yaml.safe_load(text)
        return data if isinstance(data, dict) else {}
    except ImportError:
        return json.loads(text)
