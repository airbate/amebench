"""Task discovery and YAML loading."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path
from typing import Any

import yaml


def task_names() -> list[str]:
    """Return all bundled task names in stable order."""
    return sorted(path.stem for path in files(__package__).iterdir() if path.suffix == ".yaml")


def load_task(name: str) -> dict[str, Any]:
    """Load and minimally validate one bundled task."""
    if name not in task_names():
        raise ValueError(f"unknown task {name!r}; choose from: {', '.join(task_names())}")
    resource = files(__package__).joinpath(f"{name}.yaml")
    with resource.open("r", encoding="utf-8") as handle:
        task = yaml.safe_load(handle)
    if task.get("name") != name:
        raise ValueError(f"task filename and name field differ for {name!r}")
    if len(task.get("hidden_tests", [])) < 4:
        raise ValueError(f"task {name!r} needs at least four hidden tests")
    if not task.get("inputs") or not task.get("outputs"):
        raise ValueError(f"task {name!r} needs input and output specs")
    return task


def task_path(name: str) -> Path:
    """Return a filesystem path for a bundled YAML (for diagnostics only)."""
    return Path(str(files(__package__).joinpath(f"{name}.yaml")))
