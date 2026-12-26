"""Runner interface and honest failure types."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class RunnerError(RuntimeError):
    """Base class for expected runner failures."""


class RunnerUnavailable(RunnerError):
    """Raised when the requested emulator or toolchain is unavailable."""


class BenchmarkFailed(RunnerError):
    """Raised when compilation, execution, or output validation fails."""


class Runner(ABC):
    """Common interface for RISC-V execution backends."""

    name: str

    @abstractmethod
    def available(self) -> bool:
        """Return whether all required local tools are installed."""

    @abstractmethod
    def bench(
        self,
        implementation: str | Path,
        task_name: str,
        *,
        baseline: str | Path | None = None,
        case: int = 0,
        iterations: int = 10,
        repeats: int = 5,
        timeout: float = 120.0,
    ) -> dict[str, Any]:
        """Compile, execute, validate, and measure one implementation."""
