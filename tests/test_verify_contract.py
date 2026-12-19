"""Exit codes and isolation of the verification commands, on synthetic stages and a synthetic checkout.

Nothing here reads a dataset or an archived array.
"""

import json
from hashlib import sha256
from types import SimpleNamespace

import numpy as np
import pytest

from amethyst import acceptance, bench, verify
from amethyst.cli import main


def _fail_row():
    """A strict FAIL whose (id, metric) carries a historical amended label."""
    item, metric = "A15", "RA MRR"
    row = acceptance.judge(acceptance.Row(item, "synthetic", metric, 0.5, 0.5001, 1e-6))
    assert row.verdict == "FAIL" and acceptance.amended(row) == "REF_ISA"
    return row


@pytest.fixture
def checkout(monkeypatch, tmp_path):
    """A root with one locked file, two one-row stages (`good` passes; `missing` lacks its input) and no golden arrays."""
    root = tmp_path / "checkout"
    (root / "preregistrations").mkdir(parents=True)
    lock = root / "preregistrations" / "example.locked.md"
    lock.write_bytes(b"synthetic\n")
    (root / "preregistrations" / "example.locked.md.sha256").write_text(sha256(b"synthetic\n").hexdigest(), encoding="ascii")

    expected = {item: {"value": {"value": 1.0, "tol": 0.0, "source": "synthetic"}} for item in ("G", "M")}
    expected.update({item: {"Hits@20": {"value": 1.0, "tol": 0.0, "source": "synthetic"}} for item in ("A4", "A4b")})
    (tmp_path / "expected.json").write_text(json.dumps(expected), encoding="utf-8")

    def missing(ctx):
        raise FileNotFoundError("synthetic input")

    stages = {"good": (("G",), lambda ctx: [ctx.row("G", "value", "synthetic", 1.0)]), "missing": (("M",), missing)}
    monkeypatch.setattr(acceptance, "EXPECTED_PATH", tmp_path / "expected.json")
    monkeypatch.setattr(acceptance, "STAGES", stages)
    monkeypatch.setattr(acceptance, "ORDER", list(stages))
    monkeypatch.setattr(acceptance, "GOLDEN", tmp_path / "golden")
    return root


def _args(**changes):
    return SimpleNamespace(**{"offline": False, "rerun": False, "stages": None, "data": None, "no_timing": True, **changes})


def _verify(root, **changes):
    args = _args(**changes)
    if not args.rerun:
        args.no_timing = False
    return verify.verify(args, root)


def test_exit_code_order():
    passed = acceptance.Row("G", "synthetic", "value", 1.0, 1.0, 0.0, "EXACT")
    skipped = acceptance.Row("M", "synthetic", "value", 1.0)

    assert acceptance.exit_code([passed]) == 0
    assert acceptance.exit_code([passed, skipped]) == 2
    assert acceptance.exit_code([]) == 2
    assert acceptance.exit_code([skipped, _fail_row()]) == 1


@pytest.mark.parametrize("stages, code", [(["good"], 0), (["missing"], 2), (["good", "missing"], 2), (None, 2)])
def test_rerun_judges_only_what_was_requested(checkout, stages, code):
    assert _verify(checkout, rerun=True, stages=stages) == code


def test_rerun_fails_on_a_strict_failure_with_an_amended_label(checkout, monkeypatch):
    monkeypatch.setitem(acceptance.STAGES, "good", (("G",), lambda ctx: [_fail_row()]))

    assert _verify(checkout, rerun=True, stages=["good"]) == 1
    report = (checkout / "docs" / "verification" / "acceptance_report.md").read_text(encoding="utf-8")
    assert "REF_ISA (historical)" in report and acceptance.AMENDED_NOTE in report


def test_rerun_never_reads_an_earlier_run(checkout):
    stale = checkout / "results" / "acceptance_runs" / "stages"  # where earlier versions accumulated stages
    acceptance.save_stage(stale, "missing", [_fail_row()], [], 0.0)

    assert _verify(checkout, rerun=True, stages=["good"]) == 0
    assert _verify(checkout, rerun=True, stages=["good"]) == 0

    runs = [path for path in stale.parent.iterdir() if path != stale]
    assert len(runs) == 2
    for run in runs:
        assert sorted(path.name for path in (run / "stages").iterdir()) == ["good.json"]
        assert json.loads((run / "run.json").read_text(encoding="utf-8"))["stages"] == ["good"]
        summary = (run / "summary.md").read_text(encoding="utf-8")
        assert "stage not run" in summary and "REF_ISA (historical)" not in summary


def test_replay_refuses_an_existing_directory(tmp_path):
    with pytest.raises(ValueError, match="already exists"):
        verify.replay(["golden"], tmp_path)


def test_missing_golden_arrays_are_not_run(checkout, capsys):
    assert _verify(checkout, offline=True) == 2
    out = capsys.readouterr().out
    assert "NOT RUN A4 Hits@20: missing archived reference array" in out and "NOT RUN A4b" in out


def test_default_mode_reports_absent_legacy_records(checkout, monkeypatch, capsys):
    assert _verify(checkout) == 2  # the golden arrays are still missing, and the records are still looked for
    assert "NOT RUN [legacy]" in capsys.readouterr().out

    passed = acceptance.Row("A4", "synthetic", "Hits@20", 1.0, 1.0, 0.0, "EXACT")
    monkeypatch.setattr(acceptance, "run_golden", lambda ctx: [passed])
    assert _verify(checkout) == 0  # absent optional records do not change the exit code
    assert _verify(checkout, offline=True) == 0
    assert "legacy" not in capsys.readouterr().out.split("Preregistration")[-1]


def test_default_mode_runs_present_legacy_records(checkout, monkeypatch):
    (checkout / "results").mkdir()
    (checkout / verify.RECIPE).write_text("{}", encoding="utf-8")
    monkeypatch.setattr(verify, "recorded", lambda root: {"example": None})
    monkeypatch.setattr(verify, "PROCEDURES", {"example": (lambda _: {"check": {"passed": False}}, "results")})

    assert _verify(checkout) == 1
    assert _verify(checkout, offline=True) == 2


def test_present_golden_arrays_are_compared(checkout, tmp_path):
    (tmp_path / "golden").mkdir()
    for stem in ("t21u_ddi_NEW_jac8k20_test", "t28u_ddi_cosmix_a65_q10_k20_test"):
        np.save(tmp_path / "golden" / f"{stem}pos.npy", np.ones(3))
        np.save(tmp_path / "golden" / f"{stem}neg.npy", np.zeros(20))

    assert _verify(checkout, offline=True) == 0


def test_digest_mismatch_stops_every_mode(checkout):
    (checkout / "preregistrations" / "example.locked.md").write_bytes(b"changed\n")

    for changes in ({}, {"offline": True}, {"rerun": True, "stages": ["good"]}):
        assert _verify(checkout, **changes) == 1
    assert not (checkout / "results").exists()


@pytest.mark.parametrize("argv, message", [
    (["--stages", "golden"], "apply to --rerun only"),
    (["--offline", "--no-timing"], "apply to --rerun only"),
    (["--rerun", "--stages", "no-such-stage"], "unknown stage(s): no-such-stage"),
])
def test_arguments_that_would_be_ignored_are_errors(argv, message, capsys, checkout, monkeypatch):
    monkeypatch.setattr("amethyst.cli.IS_CHECKOUT", True)
    monkeypatch.setattr("amethyst.cli.ROOT", checkout)

    with pytest.raises(SystemExit) as error:
        main(["verify", *argv])

    assert error.value.code == 2
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("argv", [[], ["--offline"]])
def test_an_installation_without_the_checkout_says_what_to_do(monkeypatch, tmp_path, capsys, argv):
    monkeypatch.setattr("amethyst.cli.ROOT", tmp_path / "_data")

    with pytest.raises(SystemExit) as error:
        main(["verify", *argv])

    assert error.value.code == 2
    assert "source checkout" in capsys.readouterr().err


@pytest.mark.parametrize("verdict, amended, code", [("FAIL", "REF_ISA", 1), ("FAIL", "HW_NOISE", 1), ("FAIL", "FAIL", 1),
                                                    ("EXACT", "EXACT", 0)])
def test_bench_fails_on_any_strict_failure(monkeypatch, tmp_path, verdict, amended, code):
    def scaling(run):
        run.add("accuracy", "synthetic", "row", "value", 0.6, expected=0.5, verdict=verdict, amended=amended)

    monkeypatch.setattr(bench.Run, "scaling", scaling)

    assert main(["bench", "--suite", "scaling", "--out", str(tmp_path / "run")]) == code
