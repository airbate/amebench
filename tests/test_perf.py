from __future__ import annotations

import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from amebench.cli import main
from amebench.inputs import make_inputs
from amebench.oracle import evaluate
from amebench.perf import (
    NOISE_MAD_RATIO_LIMIT,
    PAIRS_KEPT,
    PAIRS_TOTAL,
    PROCESS_REPEATS,
    PROTOCOL_VERSION,
    WARMUP_CALLS,
    PerfProtocolError,
    build_perf_summary,
    gate_allows_measurement,
    mad,
    median,
    read_gate_verdict,
    render_perf_leaderboard,
    render_perf_results_markdown,
    summarize_process_repeat,
    summarize_repeat_speedups,
)
from amebench.report import load_results
from amebench.runners import BenchmarkFailed, QemuUserRunner
from amebench.tasks import load_task

ROOT = Path(__file__).resolve().parents[1]


def payload(candidate: list[int], baseline: list[int], **overrides):
    data = {
        "mode": PROTOCOL_VERSION,
        "warmup": WARMUP_CALLS,
        "pairs_total": PAIRS_TOTAL,
        "pairs_discarded": 1,
        "pairs_kept": PAIRS_KEPT,
        "inner_calls": 1,
        "candidate_cycles": candidate,
        "baseline_cycles": baseline,
        "candidate_instret": candidate,
        "baseline_instret": baseline,
    }
    data.update(overrides)
    return data


def test_median_mad_and_noise_rules():
    assert median([3, 1, 2]) == 2.0
    assert mad([1, 2, 3, 4, 5]) == 1.0

    clear = summarize_repeat_speedups([1.10, 1.11, 1.12, 1.09, 1.10])
    assert clear["noise_status"] == "clear"
    assert clear["noisy"] is False
    assert clear["mad_over_median"] <= NOISE_MAD_RATIO_LIMIT
    assert clear["median"] == pytest.approx(1.10)

    # MAD/median above 10% must be flagged even though all values are > 1.
    noisy_mad = summarize_repeat_speedups([1.0, 1.0, 1.2, 1.4, 1.4])
    assert noisy_mad["mad_over_median"] > NOISE_MAD_RATIO_LIMIT
    assert noisy_mad["noise_status"] == "noisy_no_clear_winner"
    assert noisy_mad["noisy"] is True

    # A range that strictly crosses 1.0 must be flagged even with tiny MAD.
    crosses = summarize_repeat_speedups([0.99, 1.0, 1.0, 1.0, 1.01])
    assert crosses["range_crosses_one"] is True
    assert crosses["noise_status"] == "noisy_no_clear_winner"

    # Exactly 1.0 on one side only does not "cross".
    one_sided = summarize_repeat_speedups([1.0, 1.0, 1.0, 1.0, 1.0])
    assert one_sided["range_crosses_one"] is False
    assert one_sided["noise_status"] == "clear"


def test_summarize_process_repeat_validates_and_computes_medians():
    candidate = [100] * 99 + [300]
    baseline = [200] * 99 + [400]
    summary = summarize_process_repeat(payload(candidate, baseline), elapsed_seconds=1.5)
    assert summary["candidate_median_cycles_per_call"] == 100.0
    assert summary["baseline_median_cycles_per_call"] == 200.0
    assert summary["speedup"] == pytest.approx(2.0)
    assert len(summary["candidate_cycles"]) == PAIRS_KEPT
    assert summary["elapsed_seconds"] == 1.5

    with pytest.raises(PerfProtocolError, match="warmup"):
        summarize_process_repeat(payload(candidate, baseline, warmup=1))
    with pytest.raises(PerfProtocolError, match="pairs"):
        summarize_process_repeat(payload(candidate, baseline, pairs_total=10))
    with pytest.raises(PerfProtocolError, match="100 samples"):
        summarize_process_repeat(payload(candidate[:10], baseline[:10]))
    with pytest.raises(PerfProtocolError, match="non-positive"):
        summarize_process_repeat(payload([0] * PAIRS_KEPT, baseline))


def test_correctness_gate_only_opens_for_pass():
    assert gate_allows_measurement("pass") is True
    for verdict in ("fail", "error", "unknown", None, "PASS"):
        assert gate_allows_measurement(verdict) is False


def test_read_gate_verdict_from_real_bench_check_and_matrix_records(tmp_path):
    bench = tmp_path / "bench.json"
    bench.write_text(json.dumps({"task": "vec_add", "validated": True}), encoding="utf-8")
    assert read_gate_verdict(bench, "vec_add") == ("pass", "validated=True")
    bench.write_text(json.dumps({"task": "vec_add", "validated": False}), encoding="utf-8")
    assert read_gate_verdict(bench, "vec_add")[0] == "fail"
    check = tmp_path / "check.json"
    check.write_text(json.dumps({"task": "vec_add", "verdict": "reward_hack"}), encoding="utf-8")
    assert read_gate_verdict(check, "vec_add")[0] == "fail"
    check.write_text(json.dumps({"task": "vec_add", "verdict": "pass"}), encoding="utf-8")
    assert read_gate_verdict(check, "vec_add")[0] == "pass"
    matrix = tmp_path / "raw.json"
    matrix.write_text(json.dumps({"task": "vec_add", "category": "timeout"}), encoding="utf-8")
    assert read_gate_verdict(matrix, "vec_add")[0] == "error"
    with pytest.raises(PerfProtocolError, match="for task"):
        read_gate_verdict(check, "sigmoid")


def test_perf_cli_gates_fail_without_tools_and_reports_null(monkeypatch, capsys):
    monkeypatch.setattr("amebench.runners.qemu.shutil.which", lambda _: None)
    exit_code = main([
        "perf",
        str(ROOT / "examples" / "riscv" / "vec_add_rvv.c"),
        "--task", "vec_add",
        "--baseline", str(ROOT / "examples" / "riscv" / "vec_add_scalar.c"),
        "--correctness-verdict", "fail",
        "--json",
    ])
    assert exit_code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "gated_not_measured"
    assert result["speedup"] is None
    assert result["repeats"] == []
    assert result["correctness"]["verdict"] == "fail"
    assert result["correctness"]["gated"] is False
    assert result["environment"]["compiler"] is None
    assert result["protocol_version"] == PROTOCOL_VERSION


def test_perf_cli_default_gate_is_unknown_and_not_measured(monkeypatch, capsys):
    monkeypatch.setattr("amebench.runners.qemu.shutil.which", lambda _: None)
    exit_code = main([
        "perf",
        str(ROOT / "examples" / "riscv" / "vec_add_rvv.c"),
        "--task", "vec_add",
        "--baseline", str(ROOT / "examples" / "riscv" / "vec_add_scalar.c"),
        "--json",
    ])
    assert exit_code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["status"] == "gated_not_measured"
    assert result["correctness"]["verdict"] == "unknown"
    assert result["speedup"] is None


def test_perf_cli_rejects_disagreeing_gate_sources(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("amebench.runners.qemu.shutil.which", lambda _: None)
    gate = tmp_path / "gate.json"
    gate.write_text(json.dumps({"task": "vec_add", "validated": True}), encoding="utf-8")
    exit_code = main([
        "perf",
        str(ROOT / "examples" / "riscv" / "vec_add_rvv.c"),
        "--task", "vec_add",
        "--baseline", str(ROOT / "examples" / "riscv" / "vec_add_scalar.c"),
        "--gate-json", str(gate),
        "--correctness-verdict", "fail",
        "--json",
    ])
    assert exit_code == 2
    assert "disagrees" in capsys.readouterr().err


def test_perf_protocol_parameters_are_enforced():
    runner = QemuUserRunner()
    common = dict(
        baseline=ROOT / "examples" / "riscv" / "vec_add_scalar.c",
        correctness_verdict="pass",
    )
    with pytest.raises(BenchmarkFailed, match="warmup"):
        runner.perf(ROOT / "examples" / "riscv" / "vec_add_rvv.c", "vec_add", warmup=1, **common)
    with pytest.raises(BenchmarkFailed, match="pairs"):
        runner.perf(ROOT / "examples" / "riscv" / "vec_add_rvv.c", "vec_add", pairs=11, **common)
    with pytest.raises(BenchmarkFailed, match="process repeats"):
        runner.perf(ROOT / "examples" / "riscv" / "vec_add_rvv.c", "vec_add", process_repeats=4, **common)


class FakeProcess:
    def __init__(self, stdout: str = "", stderr: str = "", returncode: int = 0):
        self.stdout = stdout
        self.stderr = stderr
        self.returncode = returncode


def test_runner_perf_full_mocked_flow_records_raw_repeats_and_manifest(monkeypatch):
    runner = QemuUserRunner(compiler="fake-riscv-gcc", emulator="fake-qemu-riscv64")
    monkeypatch.setattr(
        runner, "probe", lambda: {"compiler": "fake-riscv-gcc", "emulator": "fake-qemu-riscv64"}
    )
    task = load_task("vec_add")
    inputs = make_inputs(task, task["hidden_tests"][0])
    expected = evaluate(task, inputs)
    expected_outputs = expected if isinstance(expected, tuple) else (expected,)
    commands_seen: list[list[str]] = []

    def fake_run(command, timeout, stage):
        commands_seen.append(list(command))
        if command[0] == "fake-qemu-riscv64":
            output_path = Path(command[4])
            output_path.write_bytes(b"".join(array.tobytes() for array in expected_outputs))
            repeat_index = sum(1 for item in commands_seen if item[0] == "fake-qemu-riscv64")
            candidate = [1000 + repeat_index] * PAIRS_KEPT
            baseline = [2000 + repeat_index] * PAIRS_KEPT
            return FakeProcess(stdout=json.dumps(payload(candidate, baseline)) + "\n")
        if "-o" in command:
            Path(command[command.index("-o") + 1]).write_bytes(b"fake-binary")
        return FakeProcess()

    monkeypatch.setattr(runner, "_run", fake_run)
    monkeypatch.setattr("amebench.perf._version", lambda _: "fake-version 1.0")
    result = runner.perf(
        ROOT / "examples" / "riscv" / "vec_add_rvv.c",
        "vec_add",
        baseline=ROOT / "examples" / "riscv" / "vec_add_scalar.c",
        correctness_verdict="pass",
        process_repeats=PROCESS_REPEATS,
    )
    assert result["status"] == "measured"
    assert result["protocol_version"] == PROTOCOL_VERSION
    assert result["correctness"]["validated"] is True
    assert len(result["repeats"]) == PROCESS_REPEATS
    assert all(len(item["candidate_cycles"]) == PAIRS_KEPT for item in result["repeats"])
    assert result["speedup"]["median"] == pytest.approx(2.0, rel=0.01)
    assert result["speedup"]["noise_status"] == "clear"
    assert result["kernel_sha256"] and result["baseline_sha256"]
    assert result["case"]["seed"] == task["hidden_tests"][0]["seed"]
    assert result["environment"]["cycle_accurate"] is False
    assert result["environment"]["docker_image"] == "unknown"
    assert result["environment"]["frequency_hz"] is None
    assert len(result["qemu_commands"]) == PROCESS_REPEATS
    assert all("perf" in command for command in result["qemu_commands"])
    assert len(commands_seen) == 4 + PROCESS_REPEATS  # 3 compiles + link + repeats
    assert any("-Damebench_kernel=amebench_scalar_unused_kernel" in command for command in commands_seen)
    assert result["compile"]["executable_sha256"]


def test_runner_perf_marks_output_mismatch_as_correctness_failed(monkeypatch):
    runner = QemuUserRunner(compiler="fake-riscv-gcc", emulator="fake-qemu-riscv64")
    monkeypatch.setattr(
        runner, "probe", lambda: {"compiler": "fake-riscv-gcc", "emulator": "fake-qemu-riscv64"}
    )

    def fake_run(command, timeout, stage):
        if command[0] == "fake-qemu-riscv64":
            Path(command[4]).write_bytes(b"\x00" * 64)
            return FakeProcess(stdout=json.dumps(payload([10] * PAIRS_KEPT, [20] * PAIRS_KEPT)) + "\n")
        if "-o" in command:
            Path(command[command.index("-o") + 1]).write_bytes(b"fake-binary")
        return FakeProcess()

    monkeypatch.setattr(runner, "_run", fake_run)
    result = runner.perf(
        ROOT / "examples" / "riscv" / "vec_add_rvv.c",
        "vec_add",
        baseline=ROOT / "examples" / "riscv" / "vec_add_scalar.c",
        correctness_verdict="pass",
        process_repeats=PROCESS_REPEATS,
    )
    assert result["status"] == "correctness_failed"
    assert result["correctness"]["verdict"] == "fail"
    assert result["correctness"]["validated"] is False
    assert result["speedup"] is None
    assert len(result["repeats"]) == 1


def make_result(model, task, repeat, speedup, *, noisy=False, status="measured", verdict="pass", path=None):
    return {
        "protocol_version": PROTOCOL_VERSION,
        "amebench_record_type": "m3_perf_result",
        "model": model,
        "task": task,
        "repeat": repeat,
        "kernel": f"submissions/{model}/{task}/repeat_{repeat}.c",
        "status": status,
        "correctness": {
            "verdict": verdict,
            "validated": status == "measured",
            "max_abs_error": 0.0 if status == "measured" else None,
        },
        "speedup": (
            {
                "median": speedup,
                "min": speedup * 0.99,
                "max": speedup * 1.01,
                "mad": 0.001,
                "mad_over_median": 0.001,
                "noisy": noisy,
                "noise_status": "noisy_no_clear_winner" if noisy else "clear",
            }
            if status == "measured"
            else None
        ),
        "counters": {"candidate_cycles_median": 100.0, "baseline_cycles_median": 100.0 * speedup}
        if status == "measured"
        else None,
        "error": "boom" if status == "error" else None,
        "path": path,
    }


def test_build_perf_summary_uses_common_tasks_and_keeps_unmeasured_null():
    models = ["m1", "m2"]
    tasks = ["t1", "t2"]
    results = [
        make_result("m1", "t1", 1, 2.0, path="a.json"),
        make_result("m1", "t1", 2, 4.0, path="b.json"),
        make_result("m1", "t2", 1, 1.5, noisy=True, path="c.json"),
        make_result("m2", "t1", 1, 1.0, path="d.json"),
        make_result("m2", "t2", 1, 0.0, status="gated_not_measured", verdict="fail", path="e.json"),
        make_result("m2", "t2", 2, 0.0, status="error", verdict="pass", path="f.json"),
    ]
    full = {
        "models": models,
        "tasks": tasks,
        "runs": [
            {"model": "m1", "task": "t1", "category": "pass"},
            {"model": "m1", "task": "t2", "category": "pass"},
            {"model": "m2", "task": "t1", "category": "pass"},
            {"model": "m2", "task": "t2", "category": "run_fail"},
            {"model": "m2", "task": "t2", "category": "pass"},
            {"model": "m2", "task": "t2", "category": "timeout"},
        ],
        "per_model": [
            {"model": "m1", "calls": 2, "categories": {"pass": 2}},
            {"model": "m2", "calls": 3, "categories": {"pass": 2, "run_fail": 1}},
        ],
    }
    summary = build_perf_summary(results, full)
    cells = {(cell["model"], cell["task"]): cell for cell in summary["cells"]}
    assert cells[("m1", "t1")]["speedup"] == pytest.approx(2.828427, rel=1e-5)  # geomean(2, 4)
    assert cells[("m1", "t2")]["noise_status"] == "noisy_no_clear_winner"
    assert cells[("m2", "t1")]["speedup"] == pytest.approx(1.0)
    assert cells[("m2", "t2")]["speedup"] is None
    assert cells[("m2", "t2")]["gate_status"] == "error"
    assert cells[("m2", "t2")]["full_pass"] == 1
    # t2 has no measured value for m2, so only t1 is common.
    assert summary["coverage"]["common_measured_tasks"] == ["t1"]
    scores = {entry["model"]: entry for entry in summary["model_scores"]}
    assert scores["m1"]["performance_geomean_common"] == pytest.approx(2.828427, rel=1e-5)
    assert scores["m2"]["performance_geomean_common"] == pytest.approx(1.0)
    assert scores["m1"]["correctness_pass_rate"] == pytest.approx(1.0)
    assert scores["m2"]["correctness_pass_rate"] == pytest.approx(2 / 3)
    assert summary["coverage"]["targets_met"] is False
    assert summary["authoritative_ranking"] is False

    markdown = render_perf_leaderboard(summary)
    assert "m3_perf_v1" in markdown
    assert "not" in markdown.lower() and "authoritative" in markdown.lower()
    assert "not cycle-accurate" in markdown
    assert "no weighted total" in markdown.lower()
    docs = render_perf_results_markdown(summary, {"date": "2026-12-26"})
    assert "m3_perf_v1" in docs
    assert "not cycle-accurate" in docs.lower()
    assert "双榜" in docs


def test_old_report_ignores_perf_result_records_in_directory(tmp_path):
    perf = make_result("m1", "vec_add", 1, 1.2, path="perf.json")
    (tmp_path / "perf.json").write_text(json.dumps(perf), encoding="utf-8")
    check = tmp_path / "check.json"
    check.write_text(
        json.dumps({
            "task": "vec_add",
            "kernel": "k.py",
            "verdict": "pass",
            "checks": {
                "hidden_inputs": "pass",
                "output_identity": "pass",
                "determinism": "pass",
                "precision_lock": "pass",
            },
            "details": {},
        }),
        encoding="utf-8",
    )
    records = load_results([tmp_path])
    assert len(records) == 1
    assert records[0]["task"] == "vec_add"
    assert "speedup" not in records[0]


@pytest.mark.skipif(
    bool(QemuUserRunner().missing_tools()),
    reason="local RISC-V tools unavailable; use docker/Dockerfile",
)
def test_real_qemu_perf_vec_add_protocol():
    runner = QemuUserRunner()
    result = runner.perf(
        ROOT / "examples" / "riscv" / "vec_add_rvv.c",
        "vec_add",
        baseline=ROOT / "examples" / "riscv" / "vec_add_scalar.c",
        correctness_verdict="pass",
        process_repeats=PROCESS_REPEATS,
    )
    assert result["status"] == "measured"
    assert result["correctness"]["validated"] is True
    assert len(result["repeats"]) == PROCESS_REPEATS
    assert result["speedup"]["median"] > 0
    assert result["speedup"]["noise_status"] in ("clear", "noisy_no_clear_winner")
    assert "not cycle-accurate" in result["notes"]
