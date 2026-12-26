"""RISC-V benchmark runners."""

from __future__ import annotations

from .base import BenchmarkFailed, Runner, RunnerError, RunnerUnavailable
from .qemu import QemuUserRunner

RUNNERS = {"qemu": QemuUserRunner}


def get_runner(name: str) -> Runner:
    """Construct a runner by its stable CLI name."""
    try:
        return RUNNERS[name]()
    except KeyError as error:
        raise ValueError(f"unknown runner {name!r}; choose from: {', '.join(sorted(RUNNERS))}") from error


__all__ = [
    "BenchmarkFailed",
    "QemuUserRunner",
    "Runner",
    "RunnerError",
    "RunnerUnavailable",
    "get_runner",
]
