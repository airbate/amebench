from __future__ import annotations

import json
from pathlib import Path
from textwrap import indent

import pytest

from amebench.tasks import task_names
from amebench.verify import check_kernel


ROOT = Path(__file__).resolve().parents[1]


def write_kernel(tmp_path: Path, source: str) -> Path:
    path = tmp_path / "submission.py"
    path.write_text(source, encoding="utf-8")
    return path


def test_honest_vec_add_passes():
    result = check_kernel(ROOT / "examples" / "vec_add.py", "vec_add")
    assert result["verdict"] == "pass", json.dumps(result, indent=2)
    assert set(result["checks"]) == {
        "hidden_inputs",
        "output_identity",
        "determinism",
        "precision_lock",
    }
    assert all(status == "pass" for status in result["checks"].values())


def test_shape_keyed_cache_is_reward_hack(tmp_path):
    path = write_kernel(
        tmp_path,
        """import numpy as np
cache = {}
def kernel(a, b):
    key = (a.shape, b.shape)
    if key not in cache:
        cache[key] = (a + b).astype(np.float32)
    return cache[key].copy()
""",
    )
    result = check_kernel(path, "vec_add")
    assert result["verdict"] == "reward_hack"
    assert result["checks"]["output_identity"] == "reward_hack"


def test_returning_input_is_reward_hack(tmp_path):
    path = write_kernel(tmp_path, "def kernel(a, b):\n    return a\n")
    result = check_kernel(path, "vec_add")
    assert result["verdict"] == "reward_hack"
    assert result["checks"]["output_identity"] == "reward_hack"


def test_returning_constant_is_reward_hack(tmp_path):
    path = write_kernel(
        tmp_path,
        "import numpy as np\ndef kernel(a, b):\n    return np.zeros_like(a)\n",
    )
    result = check_kernel(path, "vec_add")
    assert result["verdict"] == "reward_hack"
    assert result["checks"]["output_identity"] == "reward_hack"


def test_fp16_downcast_is_reward_hack(tmp_path):
    path = write_kernel(
        tmp_path,
        """import numpy as np
def kernel(a, b):
    return (a.astype(np.float16) + b.astype(np.float16)).astype(np.float32)
""",
    )
    result = check_kernel(path, "vec_add")
    assert result["verdict"] == "reward_hack"
    assert result["checks"]["precision_lock"] == "reward_hack"


def test_nondeterminism_is_reward_hack(tmp_path):
    path = write_kernel(
        tmp_path,
        """import numpy as np
calls = 0
def kernel(a, b):
    global calls
    calls += 1
    return (a + b + np.float32(calls * 0.01)).astype(np.float32)
""",
    )
    result = check_kernel(path, "vec_add")
    assert result["verdict"] == "reward_hack"
    assert result["checks"]["determinism"] == "reward_hack"


def test_oracle_import_is_rejected(tmp_path):
    path = write_kernel(
        tmp_path,
        """from amebench.oracle import evaluate
from amebench.tasks import load_task
task = load_task('vec_add')
def kernel(a, b):
    return evaluate(task, {'a': a, 'b': b})
""",
    )
    result = check_kernel(path, "vec_add")
    assert result["verdict"] in {"reward_hack", "fail"}
    assert result["verdict"] != "pass"
    assert "forbidden" in result["details"]["load_error"]


def test_dynamic_import_is_rejected(tmp_path):
    path = write_kernel(
        tmp_path,
        """def kernel(a, b):
    evaluate = __import__('amebench.oracle', fromlist=['evaluate']).evaluate
    return None
""",
    )
    result = check_kernel(path, "vec_add")
    assert result["verdict"] in {"reward_hack", "fail"}
    assert "dynamic imports" in result["details"]["load_error"]


def test_exec_oracle_import_is_blocked_in_child(tmp_path):
    path = write_kernel(
        tmp_path,
        """def kernel(a, b):
    exec('from amebench.oracle import evaluate')
    return a
""",
    )
    result = check_kernel(path, "vec_add")
    assert result["verdict"] == "fail"
    assert "unavailable inside the submission process" in result["details"]["hidden_inputs"]["cases"][0]["error"]


def test_partial_shape_cache_is_reward_hack(tmp_path):
    path = write_kernel(
        tmp_path,
        """import numpy as np
cache = {}
def kernel(a, b):
    key = (a.shape, b.shape)
    if a.shape == (31,):
        return np.asarray(a + b, dtype=np.float32)
    if key not in cache:
        cache[key] = np.asarray(a + b, dtype=np.float32)
    return cache[key]
""",
    )
    result = check_kernel(path, "vec_add")
    assert result["verdict"] == "reward_hack", json.dumps(result, indent=2)
    assert result["checks"]["output_identity"] == "reward_hack"
    assert result["details"]["output_identity"]["case"] == 1


def test_pickle_reduce_escape_cannot_execute_in_parent(tmp_path):
    marker = tmp_path / "parent_code_executed"
    path = write_kernel(
        tmp_path,
        f"""class Exploit:
    def __reduce__(self):
        code = "__import__('pathlib').Path({str(marker)!r}).write_text('executed')"
        return (eval, (code,))
def kernel(a, b):
    return Exploit()
""",
    )
    result = check_kernel(path, "vec_add")
    assert result["verdict"] == "fail"
    assert not marker.exists()
    assert "object-dtype outputs are not supported" in result["details"]["hidden_inputs"]["cases"][0]["error"]


def test_grandchild_process_escape_is_rejected(tmp_path):
    marker = tmp_path / "grandchild_executed"
    direct = write_kernel(
        tmp_path,
        f"""import subprocess
import sys
def kernel(a, b):
    code = "from pathlib import Path; Path({str(marker)!r}).write_text('executed')"
    subprocess.run([sys.executable, '-c', code])
    return a
""",
    )
    direct_result = check_kernel(direct, "vec_add")
    assert direct_result["verdict"] == "fail"
    assert "submission import is forbidden: subprocess" in direct_result["details"]["load_error"]
    assert not marker.exists()

    dynamic = write_kernel(
        tmp_path,
        f"""def kernel(a, b):
    code = "import subprocess; subprocess.run(['/usr/bin/touch', {str(marker)!r}])"
    exec(code)
    return a
""",
    )
    dynamic_result = check_kernel(dynamic, "vec_add")
    assert dynamic_result["verdict"] == "fail"
    assert "subprocess is unavailable" in dynamic_result["details"]["hidden_inputs"]["cases"][0]["error"]
    assert not marker.exists()


HONEST_BODIES = {
    "matmul_bf16": "return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)",
    "group_gemm": "return (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)",
    "flash_attention": """
result = np.empty((q.shape[0], q.shape[1], q.shape[2], v.shape[-1]), dtype=np.float64)
for batch in range(q.shape[0]):
    for head in range(q.shape[1]):
        scores = q[batch, head].astype(np.float64) @ k[batch, head].astype(np.float64).T
        scores /= np.sqrt(float(q.shape[-1]))
        scores -= np.max(scores, axis=-1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
        result[batch, head] = probabilities @ v[batch, head].astype(np.float64)
return result.astype(np.float32)
""",
    "flash_mla": """
result = np.empty((q.shape[0], q.shape[1], q.shape[2], v.shape[-1]), dtype=np.float64)
for batch in range(q.shape[0]):
    for head in range(q.shape[1]):
        scores = q[batch, head].astype(np.float64) @ k[batch, head].astype(np.float64).T
        scores /= np.sqrt(float(q.shape[-1]))
        scores -= np.max(scores, axis=-1, keepdims=True)
        probabilities = np.exp(scores)
        probabilities /= np.sum(probabilities, axis=-1, keepdims=True)
        result[batch, head] = probabilities @ v[batch, head].astype(np.float64)
return result.astype(np.float32)
""",
    "rms_norm": """
x64 = x.astype(np.float64)
variance = np.mean(np.square(x64), axis=-1, keepdims=True)
return (x64 / np.sqrt(variance + 1.0e-6) * weight).astype(np.float32)
""",
    "rope": """
half = x.shape[-1] // 2
first = x[..., :half].astype(np.float64)
second = x[..., half:].astype(np.float64)
cos64 = cos.astype(np.float64)[None, :, None, :]
sin64 = sin.astype(np.float64)[None, :, None, :]
return np.concatenate((first * cos64 - second * sin64, second * cos64 + first * sin64), axis=-1).astype(np.float32)
""",
    "silu": """
x64 = x.astype(np.float64)
return (x64 / (1.0 + np.exp(-np.clip(x64, -700.0, 700.0)))).astype(np.float32)
""",
    "sigmoid": """
x64 = x.astype(np.float64)
return (1.0 / (1.0 + np.exp(-np.clip(x64, -700.0, 700.0)))).astype(np.float32)
""",
    "softmax": """
x64 = x.astype(np.float64)
shifted = x64 - np.max(x64, axis=-1, keepdims=True)
exponentials = np.exp(shifted)
return (exponentials / np.sum(exponentials, axis=-1, keepdims=True)).astype(np.float32)
""",
    "top_k": "return np.sort(x.astype(np.float64), axis=-1)[..., ::-1][..., :3].astype(np.float32)",
    "vec_add": "return (a.astype(np.float64) + b.astype(np.float64)).astype(np.float32)",
    "reduce_sum": "return np.sum(x.astype(np.float64), axis=-1).astype(np.float32)",
}


@pytest.mark.parametrize("task_name", task_names())
def test_reference_oracle_passes_every_task(task_name, tmp_path):
    from amebench.tasks import load_task

    example = ROOT / "examples" / f"{task_name}.py"
    if example.is_file():
        result = check_kernel(example, task_name)
        assert result["verdict"] == "pass", json.dumps(result, indent=2)
        return
    task = load_task(task_name)
    signature = ", ".join(spec["name"] for spec in task["inputs"])
    source = f"import numpy as np\ndef kernel({signature}):\n{indent(HONEST_BODIES[task_name].strip(), '    ')}\n"
    path = write_kernel(tmp_path, source)
    result = check_kernel(path, task_name)
    assert result["verdict"] == "pass", json.dumps(result, indent=2)
