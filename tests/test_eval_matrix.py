from __future__ import annotations

from decimal import Decimal
import json

import pytest
import yaml

from tools.eval_matrix import (
    FULL_MODEL_OPTIONS,
    FULL_MODELS,
    FULL_TASKS,
    ROOT,
    build_prompt,
    call_gateway,
    estimate_cost,
    extract_code,
    full_paths,
)


def test_prompt_contains_public_contract_but_not_hidden_cases():
    task = yaml.safe_load((ROOT / "amebench" / "tasks" / "vec_add.yaml").read_text(encoding="utf-8"))
    prompt = build_prompt(task)
    assert "name: vec_add" in prompt
    assert "kernel(*inputs)" in prompt
    assert "hidden_tests" not in prompt
    assert "precision_test" not in prompt
    assert "2101" not in prompt
    assert "9202" not in prompt


def test_extracts_plain_or_single_fenced_python():
    expected = "import numpy as np\n\ndef kernel(*inputs):\n    return inputs[0] + inputs[1]\n"
    assert extract_code(expected) == expected
    assert extract_code("```python\n" + expected + "```") == expected


def test_extraction_rejects_empty_ambiguous_and_invalid_code():
    with pytest.raises(ValueError, match="empty"):
        extract_code("")
    with pytest.raises(ValueError, match="at most one"):
        extract_code("```python\ndef kernel(): pass\n```\n```python\nx = 1\n```")
    with pytest.raises(ValueError, match="valid Python"):
        extract_code("def kernel(:\n")


def test_cost_uses_gateway_cache_price():
    pricing = {
        "prompt": Decimal("0.00001"),
        "completion": Decimal("0.00002"),
        "input_cache_read": Decimal("0.000001"),
    }
    usage = {
        "prompt_tokens": 100,
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 40},
    }
    assert estimate_cost(usage, pricing) == Decimal("0.00104")


def test_gateway_retry_parameters_are_sent(monkeypatch):
    captured = {}

    class FakeResponse:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return None

        def read(self):
            return b'{"model": "test", "choices": [], "usage": {}}'

    def fake_urlopen(request, timeout):
        captured.update(json.loads(request.data), timeout=timeout)
        return FakeResponse()

    monkeypatch.setattr("tools.eval_matrix.urllib.request.urlopen", fake_urlopen)
    record = call_gateway("http://localhost", "test", "prompt", 12, 32768, "low")
    assert captured["max_tokens"] == 32768
    assert captured["reasoning"] == {"effort": "low"}
    assert captured["timeout"] == 12
    assert record["http_status"] == 200


def test_full_matrix_scope_and_non_destructive_paths(tmp_path):
    assert len(FULL_MODELS) == 4
    assert len(FULL_TASKS) == 20
    assert len(set(FULL_TASKS)) == 20
    assert FULL_MODEL_OPTIONS["fireworks-nexus/minimax-m4"] == {
        "max_tokens": 32768,
        "reasoning_effort": "low",
    }
    raw, check, submission = full_paths(tmp_path, FULL_MODELS[0], "vec_add", 3)
    assert raw == tmp_path / "raw" / "fireworks-nexus__kimi-k3p1-pro-ultrafast" / "vec_add" / "repeat_3.json"
    assert check.name == "repeat_3_check.json"
    assert submission.name == "repeat_3.py"
    assert "retry" not in str(raw)
