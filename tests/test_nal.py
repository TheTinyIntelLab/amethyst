import pytest

from amethyst import nal


def test_revision_adds_evidence():
    assert nal.Evidence(0, 0).truth() == nal.Truth(0.5, 0)
    revised = nal.revision(nal.Evidence(1, 2), nal.Evidence(2, 2))
    assert revised == nal.Evidence(3, 4)
    assert revised.truth() == nal.Truth(0.75, 0.8)
    assert revised.truth().expectation == pytest.approx(0.7)


def test_appendix_c_operators():
    first = nal.Truth(0.5, 0.5)
    second = nal.Truth(0.25, 0.5)
    assert nal.analogy(first, second) == nal.Truth(0.125, 0.0625)
    assert nal.deduction(first, second) == nal.Truth(0.125, 0.03125)
    assert nal.comparison(first, second) == nal.Evidence(0.03125, 0.15625)
    assert nal.induction(first, second) == nal.Evidence(0.03125, 0.0625)
    assert nal.abduction(first, second) == nal.Evidence(0.03125, 0.125)
    assert nal.exemplification(first, second) == nal.Evidence(0.03125, 0.03125)
