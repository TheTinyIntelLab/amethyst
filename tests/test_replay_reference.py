"""The archived score-array check must not suppress live DDI results."""

import numpy as np

from amethyst import acceptance, bench
from amethyst.cli import main


def test_missing_reference_array_reports_an_unrun_check(monkeypatch, tmp_path):
    monkeypatch.setattr(acceptance, "GOLDEN", tmp_path)
    row = acceptance.score_array_row("A1", "amethyst-ddi", (np.ones(1), np.zeros(20)), "example")

    assert row.verdict == "NOT RUN"
    assert row.got is None
    assert "examplepos.npy" in row.note


def test_accuracy_requires_archived_inputs_before_creating_a_run(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(bench, "IS_CHECKOUT", True)
    monkeypatch.setattr(bench, "FIXTURES", tmp_path / "fixtures")
    monkeypatch.setattr(acceptance, "GOLDEN", tmp_path / "golden")

    out = tmp_path / "run"
    assert main(["bench", "--suite", "accuracy", "--out", str(out)]) == 2
    assert not out.exists()
    message = capsys.readouterr().err
    assert "AMETHYST_REFERENCE_DATA" in message and "--suite scaling" in message
