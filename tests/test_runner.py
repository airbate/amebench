from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from amebench.oracle import evaluate
from amebench.tasks import load_task

from amebench.cli import main
from amebench.runners import BenchmarkFailed, QemuUserRunner, RunnerUnavailable

ROOT = Path(__file__).resolve().parents[1]
RUNNER = QemuUserRunner()
MISSING = RUNNER.missing_tools()


def test_missing_tool_error_is_explicit_and_has_docker_hint(monkeypatch):
    monkeypatch.setattr("amebench.runners.qemu.shutil.which", lambda _: None)
    runner = QemuUserRunner()
    with pytest.raises(RunnerUnavailable) as caught:
        runner.bench(ROOT / "examples" / "riscv" / "vec_add_rvv.c", "vec_add")
    message = str(caught.value)
    assert "No benchmark was executed" in message
    assert "docker/Dockerfile" in message
    assert "cycles" in message


def test_bench_cli_returns_error_instead_of_fake_json(monkeypatch, capsys):
    monkeypatch.setattr("amebench.runners.qemu.shutil.which", lambda _: None)
    exit_code = main(
        ["bench", "examples/riscv/vec_add_rvv.c", "--task", "vec_add", "--runner", "qemu", "--json"]
    )
    captured = capsys.readouterr()
    assert exit_code == 2
    assert captured.out == ""
    assert "missing required tool" in captured.err
    assert "Dockerfile" in captured.err


@pytest.mark.skipif(
    bool(MISSING),
    reason=f"local RISC-V tools unavailable: {', '.join(MISSING)}; use docker/Dockerfile",
)
def test_real_qemu_rvv_vec_add():
    result = RUNNER.bench(
        ROOT / "examples" / "riscv" / "vec_add_rvv.c",
        "vec_add",
        baseline=ROOT / "examples" / "riscv" / "vec_add_scalar.c",
        iterations=2,
        repeats=2,
    )
    assert result["validated"] is True
    assert result["cycles"] > 0
    assert result["instret"] > 0
    assert result["speedup_vs_baseline"] > 0
    assert "not cycle-accurate" in result["notes"]


def test_multi_output_binary_roundtrip_and_exact_int8(tmp_path):
    task = load_task("rmsnorm_quantize_int8")
    normalized = np.array([[0.0, 2.0], [1.0, -1.0]], dtype=np.float32)
    quantized = np.array([[0, 2], [1, -1]], dtype=np.int8)
    scales = np.array([1.0, 0.5], dtype=np.float32)
    expected = (normalized, quantized, scales)
    inputs = {
        "x": np.ones((2, 2), dtype=np.float32),
        "weight": np.ones(2, dtype=np.float32),
    }
    input_path = tmp_path / "input.bin"
    output_path = tmp_path / "output.bin"
    RUNNER._write_input(input_path, task, inputs, expected)
    assert input_path.read_bytes()[8:12] == (2).to_bytes(4, "little")
    assert input_path.read_bytes()[12:16] == (3).to_bytes(4, "little")
    output_path.write_bytes(b"".join(array.tobytes() for array in expected))
    assert RUNNER._validate_output(output_path, expected, task) == 0.0
    output_path.write_bytes(output_path.read_bytes() + b"extra")
    with pytest.raises(BenchmarkFailed, match="trailing bytes"):
        RUNNER._validate_output(output_path, expected, task)


def test_proxy_case_uses_declared_shapes_and_oracle():
    task = load_task("rmsnorm_quantize_int8")
    case = task["real_model_workload"]["qemu_proxy_case"]
    assert case["shapes"]["x"] == [4, 130]
    from amebench.inputs import make_inputs

    inputs = make_inputs(task, case)
    expected = evaluate(task, inputs)
    assert inputs["x"].shape == (4, 130)
    assert [array.shape for array in expected] == [(4, 130), (4, 130), (4,)]


M3_TASKS = [
    "fused_swiglu_mlp",
    "qk_rmsnorm_rope",
    "rmsnorm_quantize_int8",
    "fp8_blockwise_dequant_gemm",
    "moe_noaux_router",
    "moe_dispatch_grouped_swiglu",
    "flash_attention_causal_gqa_online",
    "paged_gqa_decode",
    "mla_decode_cached",
    "gemm_bf16_real_shape",
]


@pytest.mark.skipif(
    bool(MISSING),
    reason=f"local RISC-V tools unavailable: {', '.join(MISSING)}; use docker/Dockerfile",
)
@pytest.mark.parametrize("task_name", M3_TASKS)
def test_real_qemu_m3_scalar_proxy(task_name):
    result = RUNNER.bench(
        ROOT / "examples" / "riscv" / f"{task_name}_scalar.c",
        task_name,
        proxy=True,
        iterations=1,
        repeats=1,
    )
    assert result["validated"] is True
    assert result["workload"] == "qemu_proxy"
    assert result["case"] is None
    assert result["cycles"] > 0
    assert result["instret"] > 0
