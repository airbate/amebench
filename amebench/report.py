"""Aggregate real check/bench JSON results into an honest leaderboard."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

CHECK_NAMES = ("hidden_inputs", "output_identity", "determinism", "precision_lock")
DISCLAIMER = "QEMU/NEMU are not cycle-accurate; cycles and instret are for relative comparison only."


class ReportError(ValueError):
    """Raised for malformed or unsupported result files."""


def _read_json(path: Path, *, allow_non_result: bool = False) -> list[dict[str, Any]]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ReportError(f"cannot read result file {path}: {error}") from error
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict) and isinstance(payload.get("results"), list):
        records = payload["results"]
    elif isinstance(payload, dict):
        records = [payload]
    else:
        raise ReportError(f"result file {path} must contain an object or a list of objects")
    for record in records:
        if not isinstance(record, dict) or not isinstance(record.get("task"), str):
            if allow_non_result:
                return []
            raise ReportError(f"result file {path} contains a record without a task")
        is_check = "verdict" in record and isinstance(record.get("checks"), dict)
        is_bench = "runner" in record and "cycles" in record and "instret" in record
        if not (is_check or is_bench):
            if allow_non_result:
                return []
            raise ReportError(f"result file {path} contains an unrecognized record")
    return list(records)


def load_results(paths: Iterable[str | Path] | None = None) -> list[dict[str, Any]]:
    """Load check and bench records from JSON files or directories."""
    supplied = paths is not None
    candidates = [Path(path) for path in (paths if paths is not None else [Path("results")])]
    files: list[Path] = []
    directory_files: set[Path] = set()
    for path in candidates:
        if path.is_dir():
            discovered = sorted(item for item in path.rglob("*.json") if item.is_file())
            files.extend(discovered)
            directory_files.update(discovered)
        elif path.is_file():
            files.append(path)
        elif supplied:
            raise ReportError(f"result path not found: {path}")
    records: list[dict[str, Any]] = []
    for path in sorted(set(files)):
        records.extend(_read_json(path, allow_non_result=path in directory_files))
    return records


def _source(record: Mapping[str, Any]) -> str:
    source = record.get("source")
    if isinstance(source, str) and source:
        return source
    if isinstance(source, Mapping):
        agent = source.get("agent")
        model = source.get("model")
        label = "/".join(str(value) for value in (agent, model) if value)
        if label:
            return label
    return str(record.get("kernel") or "unknown")


def _row(check: Mapping[str, Any] | None, bench: Mapping[str, Any] | None) -> dict[str, Any]:
    base = check or bench
    assert base is not None
    checks = {name: check["checks"].get(name, "not_run") if check else "not_run" for name in CHECK_NAMES}
    return {
        "source": _source(bench or base),
        "kernel": (bench or base).get("kernel"),
        "task": base["task"],
        "verdict": check["verdict"] if check else "not_run",
        "checks": checks,
        "runner": bench.get("runner") if bench else None,
        "cycles": bench.get("cycles") if bench else None,
        "instret": bench.get("instret") if bench else None,
        "speedup_vs_baseline": bench.get("speedup_vs_baseline") if bench else None,
        "notes": bench.get("notes", "") if bench else "Correctness checks only; RISC-V benchmark not run.",
    }


def build_leaderboard(records: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Join checks and benchmarks by task and kernel without inventing values."""
    checks = [record for record in records if "verdict" in record and "checks" in record]
    benches = [record for record in records if "runner" in record and "cycles" in record]
    rows: list[dict[str, Any]] = []
    used: set[int] = set()
    for check in checks:
        matches = [
            (index, bench)
            for index, bench in enumerate(benches)
            if bench.get("task") == check.get("task") and bench.get("kernel") == check.get("kernel")
        ]
        if not matches:
            rows.append(_row(check, None))
        for index, bench in matches:
            rows.append(_row(check, bench))
            used.add(index)
    rows.extend(_row(None, bench) for index, bench in enumerate(benches) if index not in used)
    return sorted(rows, key=lambda row: (row["task"], row["source"], row["runner"] or ""))


def _cell(value: Any) -> str:
    if value is None or value == "":
        return "—"
    if isinstance(value, float):
        return f"{value:.6g}"
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_markdown(rows: Iterable[Mapping[str, Any]]) -> str:
    """Render rows; an em dash always means not measured/not run."""
    lines = [
        "# amebench leaderboard (pilot)",
        "",
        "Pilot and repeated-matrix results only; this is not an authoritative ranking. Only loaded check/bench result records are shown; no performance values are inferred.",
        "The W8 correctness matrix covers four models; Step is not covered. QEMU performance values are absent unless actually measured.",
        "M3 performance-protocol (`m3_perf_v1`) pilot results are kept separate in `leaderboard/m3_perf_pilot.md` / `leaderboard/m3_perf_pilot.json` and are not merged into these M1/M3 correctness rows.",
        "",
        f"> {DISCLAIMER} Board-level performance is not claimed. `—` means not measured or not run.",
        "",
        "| Kernel source | Task | Verdict | Hidden | Identity | Determinism | Precision | Runner | Cycles | Instret | Speedup | Notes |",
        "|---|---|---|---|---|---|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        values = [
            row["source"],
            row["task"],
            row["verdict"],
            *(row["checks"][name] for name in CHECK_NAMES),
            row["runner"],
            row["cycles"],
            row["instret"],
            row["speedup_vs_baseline"],
            row["notes"],
        ]
        lines.append("| " + " | ".join(_cell(value) for value in values) + " |")
    return "\n".join(lines) + "\n"


def write_reports(
    rows: list[dict[str, Any]],
    output: str | Path = "leaderboard",
    *,
    markdown: bool = True,
    json_output: bool = True,
) -> dict[str, Path]:
    """Write selected report formats and return their paths."""
    if not markdown and not json_output:
        raise ReportError("at least one report format must be selected")
    directory = Path(output)
    directory.mkdir(parents=True, exist_ok=True)
    written: dict[str, Path] = {}
    if markdown:
        path = directory / "README.md"
        path.write_text(render_markdown(rows), encoding="utf-8")
        written["markdown"] = path
    if json_output:
        path = directory / "results.json"
        payload = {"schema_version": 1, "label": "pilot", "disclaimer": DISCLAIMER, "rows": rows}
        path.write_text(json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
        written["json"] = path
    return written
