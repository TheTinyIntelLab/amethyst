"""The archived score-array check must not suppress live DDI results."""

import numpy as np

from amethyst import acceptance


def test_missing_reference_array_reports_an_unrun_check(monkeypatch, tmp_path):
    monkeypatch.setattr(acceptance, "GOLDEN", tmp_path)
    row = acceptance.score_array_row("A1", "amethyst-ddi", (np.ones(1), np.zeros(20)), "example")

    assert row.verdict == "NOT RUN"
    assert row.got is None
    assert "examplepos.npy" in row.note
