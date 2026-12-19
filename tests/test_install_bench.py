"""`amethyst bench --suite install` runs a real smoke test, and a suite asked for by name may not silently not run.

The tests that run the smoke test need the package installed, as `pip install -e .` or from a wheel.
"""

import json

import pytest

from amethyst import bench, install_smoke
from amethyst.cli import main


def _run(tmp_path, *args):
    out = tmp_path / "run"
    code = main(["bench", *args, "--out", str(out)])
    return code, json.loads((out / "results.json").read_text(encoding="utf-8")), (out / "summary.md").read_text(encoding="utf-8")


def _unavailable(log):
    raise install_smoke.Unavailable("nothing to test")


def _probe(monkeypatch, **changes):
    """Run the real probe, then edit what it reports."""
    real = install_smoke._execute

    def edited(args, cwd):
        code, out, err = real(args, cwd)
        if install_smoke.PROBE in args:
            out = json.dumps({**json.loads(out.strip().splitlines()[-1]), **changes})
        return code, out, err

    monkeypatch.setattr(install_smoke, "_execute", edited)


def test_install_suite_runs_the_installed_package(monkeypatch, tmp_path):
    shadow = tmp_path / "shadow" / "amethyst"
    shadow.mkdir(parents=True)
    (shadow / "__init__.py").write_text("raise ImportError('PYTHONPATH reached the smoke test')\n", encoding="utf-8")
    monkeypatch.setenv("PYTHONPATH", str(shadow.parent))

    code, results, summary = _run(tmp_path, "--suite", "install")

    assert code == 0, summary
    assert [s["step"] for s in results["install"]][-4:] == ["amethyst --version", "amethyst presets", "amethyst rank",
                                                           "amethyst explain"]
    assert len(results["install"]) == 6
    assert {r["verdict"] for r in results["rows"]} == {"PASS"}
    assert "Installed-package smoke test" in summary


def test_named_suite_that_cannot_run_exits_2(monkeypatch, tmp_path):
    monkeypatch.setattr(install_smoke, "run", _unavailable)

    code, results, summary = _run(tmp_path, "--suite", "install")

    assert code == 2
    assert [(r["suite"], r["verdict"]) for r in results["rows"]] == [("install", "NOT RUN")]
    assert "NOT RUN: nothing to test" in summary


@pytest.mark.parametrize("tier, verdicts", [("data", ["NOT RUN"]), ("offline", [])])
def test_all_may_skip_the_install_suite(monkeypatch, tmp_path, tier, verdicts):
    monkeypatch.setattr(bench, "SUITES", ("scaling", "install"))
    monkeypatch.setattr(bench.Run, "scaling", lambda self: None)
    monkeypatch.setattr(install_smoke, "run", _unavailable)

    code, results, _ = _run(tmp_path, "--suite", "all", "--tier", tier)

    assert code == 0
    assert [r["verdict"] for r in results["rows"]] == verdicts


@pytest.mark.parametrize("suite", ["install", "all"])
def test_failed_step_fails_the_run(monkeypatch, tmp_path, suite):
    monkeypatch.setattr(bench, "SUITES", ("install",))
    _probe(monkeypatch, script=str(tmp_path / "no-such-amethyst"), optional=["torch"])

    code, results, _ = _run(tmp_path, "--suite", suite, "--tier", "data")

    assert code == 1
    assert [s["status"] for s in results["install"]] == ["PASS", "FAIL", "FAIL", "FAIL", "FAIL", "FAIL"]


@pytest.mark.parametrize("changes, message", [({"installed": False}, "not installed"),
                                              ({"package": __file__}, "installed package is")])
def test_only_the_installed_running_copy_is_tested(monkeypatch, changes, message):
    _probe(monkeypatch, **changes)

    with pytest.raises(install_smoke.Unavailable, match=message):
        install_smoke.run(lambda line: None)
