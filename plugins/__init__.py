"""SWARM-X Drop-In Custom Policy Plugin SDK.

Any Python file dropped into `plugins/` that defines:
  - POLICY_NAME: str       (unique slug, e.g. "spiral_perimeter")
  - POLICY_LABEL: str      (UI display name, e.g. "Spiral Perimeter (Plugin)")
  - POLICY_DESCRIPTION: str
  - select_targets(context: dict) -> dict[int, tuple[float, float]]

is automatically discovered and selectable from the Dashboard Policy dropdown
and benchmark suite with zero changes to core SWARM-X code.
"""

from __future__ import annotations

import importlib.util
import os
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PLUGINS_DIR = Path(__file__).resolve().parent

_LOADED_PLUGINS: Dict[str, Dict[str, Any]] = {}


def discover_plugins(force_reload: bool = False) -> List[Dict[str, Any]]:
    """Scan plugins/*.py and return metadata for all valid custom swarm policies."""
    if _LOADED_PLUGINS and not force_reload:
        return [
            {
                "id": f"plugin:{slug}",
                "slug": slug,
                "label": info["label"],
                "description": info["description"],
                "file": info["file"],
            }
            for slug, info in _LOADED_PLUGINS.items()
        ]

    _LOADED_PLUGINS.clear()
    if not PLUGINS_DIR.exists():
        return []

    for py_path in sorted(PLUGINS_DIR.glob("*.py")):
        if py_path.name.startswith("_"):
            continue
        try:
            spec = importlib.util.spec_from_file_location(f"swarmx_plugin_{py_path.stem}", str(py_path))
            if spec is None or spec.loader is None:
                continue
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            slug = str(getattr(mod, "POLICY_NAME", py_path.stem)).strip().lower()
            label = str(getattr(mod, "POLICY_LABEL", f"{py_path.stem} (Plugin)")).strip()
            desc = str(getattr(mod, "POLICY_DESCRIPTION", "Custom drop-in swarm policy")).strip()
            fn = getattr(mod, "select_targets", None)
            if callable(fn) and slug:
                _LOADED_PLUGINS[slug] = {
                    "slug": slug,
                    "label": label,
                    "description": desc,
                    "file": py_path.name,
                    "fn": fn,
                }
        except Exception:
            traceback.print_exc()

    return [
        {
            "id": f"plugin:{slug}",
            "slug": slug,
            "label": info["label"],
            "description": info["description"],
            "file": info["file"],
        }
        for slug, info in _LOADED_PLUGINS.items()
    ]


def run_plugin_policy(
    policy_id: str,
    context: Dict[str, Any],
) -> Optional[Dict[int, Tuple[float, float]]]:
    """Execute a loaded plugin's select_targets(context) safely."""
    if not _LOADED_PLUGINS:
        discover_plugins()
    slug = policy_id.replace("plugin:", "").strip().lower()
    entry = _LOADED_PLUGINS.get(slug)
    if not entry:
        return None
    try:
        res = entry["fn"](context)
        if isinstance(res, dict):
            cleaned: Dict[int, Tuple[float, float]] = {}
            for k, v in res.items():
                if isinstance(v, (list, tuple)) and len(v) >= 2:
                    cleaned[int(k)] = (float(v[0]), float(v[1]))
            return cleaned
    except Exception:
        traceback.print_exc()
    return None
