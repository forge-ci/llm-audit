"""CLI parsing and end-to-end subcommand wiring."""

from __future__ import annotations

from pathlib import Path

import pytest

from helpers import bash, write_calls
from llm_audit import corpus
from llm_audit.cli import (
    HealthOptions,
    ReportOptions,
    SummaryOptions,
    build_parser,
    main,
)
from llm_audit.corpus import KindFilter


def test_parser_preserves_exact_kind_choices() -> None:
    parser = build_parser()
    for raw, expected in (
        ("main", KindFilter.MAIN),
        ("subagent", KindFilter.SUBAGENT),
        ("nested", KindFilter.NESTED),
        ("all", KindFilter.ALL),
    ):
        ns = parser.parse_args(["report", "rows.jsonl", "--kind", raw])
        assert ReportOptions.from_namespace(ns).kind is expected

    health_ns = parser.parse_args(["health", "rows.jsonl", "--kind", "subagent", "--save"])
    health_opts = HealthOptions.from_namespace(health_ns)
    assert health_opts.kind is KindFilter.SUBAGENT
    assert health_opts.save is True

    summary_ns = parser.parse_args(["summary", "rows.jsonl"])
    assert SummaryOptions.from_namespace(summary_ns).kind is KindFilter.ALL


def test_cli_scan_report_health_summary_end_to_end(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    project = tmp_path / "-home-me-dev-demo"
    project.mkdir(parents=True)
    transcript = project / "sess1.jsonl"
    write_calls(
        transcript,
        [
            ("Bash", bash("gh run view 1"), "queued"),
            ("Bash", bash("gh run view 1"), "completed success"),
        ],
    )
    monkeypatch.setattr(corpus, "CLAUDE_PROJECTS", tmp_path)

    rows_path = tmp_path / "rows.jsonl"
    state_path = tmp_path / "state.json"

    assert main(["scan", str(project), "--out", str(rows_path), "--workers", "1"]) == 0
    assert rows_path.is_file()

    assert main(["report", str(rows_path), "--kind", "main"]) == 0
    out = capsys.readouterr().out
    assert "# llm-audit - 1 sessions" in out

    assert (
        main(["health", str(rows_path), "--kind", "main", "--state", str(state_path), "--save"])
        == 0
    )
    verdict_out = capsys.readouterr().out
    assert "verdict:" in verdict_out
    assert state_path.is_file()

    assert main(["summary", str(rows_path), "--kind", "all", "--state", str(state_path)]) == 0
    summary_out = capsys.readouterr().out
    assert "# Context health - executive summary" in summary_out

    assert main(["rereads", "--dirs", str(project)]) == 0
    assert main(["polls", "--dirs", str(project)]) == 0
    assert main(["when", "--dirs", str(project)]) == 0
