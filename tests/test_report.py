from __future__ import annotations

import json
from pathlib import Path

import pytest

from amebench.cli import main
from amebench.report import ReportError, build_leaderboard, load_results, render_markdown, write_reports
from amebench.verify import check_kernel

ROOT = Path(__file__).resolve().parents[1]


def real_w1_check() -> dict:
    """Execute the W1 checker rather than using a hand-written verdict fixture."""
    result = check_kernel(ROOT / "examples" / "vec_add.py", "vec_add")
    assert result["verdict"] == "pass"
    return result


def test_report_uses_real_w1_check_without_inventing_cycles(tmp_path):
    check = real_w1_check()
    result_path = tmp_path / "check.json"
    result_path.write_text(json.dumps(check), encoding="utf-8")

    rows = build_leaderboard(load_results([result_path]))
    assert len(rows) == 1
    assert rows[0]["verdict"] == "pass"
    assert set(rows[0]["checks"].values()) == {"pass"}
    assert rows[0]["cycles"] is None
    assert rows[0]["instret"] is None

    written = write_reports(rows, tmp_path / "leaderboard")
    markdown = written["markdown"].read_text(encoding="utf-8")
    payload = json.loads(written["json"].read_text(encoding="utf-8"))
    assert "vec_add" in markdown
    assert "pilot" in markdown
    assert "not cycle-accurate" in markdown
    assert "four models; Step is not covered" in markdown
    assert payload["label"] == "pilot"
    assert payload["rows"][0]["cycles"] is None


def test_check_cli_records_agent_attribution(capsys):
    exit_code = main([
        "check",
        str(ROOT / "examples" / "vec_add.py"),
        "--task",
        "vec_add",
        "--agent",
        "claude",
        "--model",
        "test-model",
        "--json",
    ])
    assert exit_code == 0
    result = json.loads(capsys.readouterr().out)
    assert result["source"] == {"agent": "claude", "model": "test-model"}
    assert build_leaderboard([result])[0]["source"] == "claude/test-model"


def test_report_cli_writes_both_formats(tmp_path):
    result_path = tmp_path / "check.json"
    result_path.write_text(json.dumps(real_w1_check()), encoding="utf-8")
    output = tmp_path / "board"
    assert main(["report", str(result_path), "--md", "--json", "--output", str(output)]) == 0
    assert (output / "README.md").is_file()
    assert (output / "results.json").is_file()


def test_empty_report_has_no_fake_rows():
    markdown = render_markdown([])
    assert markdown.count("\n|") == 2  # Header and separator only.


def test_report_rejects_unrecognized_records(tmp_path):
    path = tmp_path / "fake.json"
    path.write_text(json.dumps({"task": "vec_add", "cycles": 1}), encoding="utf-8")
    with pytest.raises(ReportError, match="unrecognized"):
        load_results([path])


def test_report_directory_ignores_matrix_raw_and_summary(tmp_path):
    check_path = tmp_path / "vec_add_check.json"
    check_path.write_text(json.dumps(real_w1_check()), encoding="utf-8")
    (tmp_path / "pilot_summary.json").write_text(json.dumps({"label": "pilot", "runs": []}), encoding="utf-8")
    raw = tmp_path / "raw"
    raw.mkdir()
    (raw / "model__vec_add.json").write_text(json.dumps({"response": {"usage": {}}}), encoding="utf-8")

    rows = build_leaderboard(load_results([tmp_path]))
    assert len(rows) == 1
    assert rows[0]["task"] == "vec_add"
