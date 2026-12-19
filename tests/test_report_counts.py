"""Report labels say what the unique totals count, and whose verdict a merged pair takes."""

from types import SimpleNamespace

from amethyst import acceptance, bench


def rows():
    strict = acceptance.Row("D4", "example", "value", 0.5, 0.6)
    sign = acceptance.Row("D4", "example", "value: sign check", 0.5, 0.6, verdict="EXACT")
    unpaired = [acceptance.Row("X", "example", name, None, 1.0, verdict="INFO") for name in ("a", "b")]
    return [strict, sign, *unpaired]


def test_first_row_of_a_pair_sets_its_verdict():
    strict, sign, a, b = rows()

    assert acceptance.distinct([strict, sign, a, b]) == [strict, a, b]
    assert acceptance.distinct([sign, strict, a, b]) == [sign, a, b]


def test_both_reports_label_unique_counts():
    run = SimpleNamespace(acceptance_rows=rows(), offline=[])
    for text in (acceptance.report(rows()), "\n".join(bench._accuracy_summary(run, []))):
        assert f"3 {acceptance.UNIQUE_LABEL} |" in text
        assert "4 rows |" in text
        assert acceptance.COUNT_NOTE in text
        assert "distinct" not in text
