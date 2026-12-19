"""`amethyst verify`: offline checks, legacy record checks, and the live acceptance rerun.

Every mode checks the preregistration digests first and stops with exit 1 on a mismatch.

(no mode)   the --offline checks, then the legacy v0.1 reproduction records (scope "legacy", not headline) when
            results/study_recipe.json is present. These records are optional: without that file they are reported NOT RUN
            and do not change the exit code.
--offline   preregistration digests + the A4/A4b golden arrays (no dataset, no extras)
--rerun     run the requested acceptance stages (--stages, default all) through the public API into a new
            results/acceptance_runs/<UTC time>/ directory, so nothing saved by an earlier run is read. The report is also
            copied to docs/verification/acceptance_report.md. The archived golden arrays are needed only by the rows that
            compare with them.

Exit 1: a strict FAIL (an amended label does not change it). Exit 2: a requested check did not run, or the command could
not start. Exit 0: everything requested ran and none failed.
"""

import json
import platform
import sys
from datetime import datetime, timezone
from hashlib import sha256

from amethyst.legacy_acceptance import (
    collab_checks,
    ddi_checks,
    edit_checks,
    faers_checks,
    prevalence_checks,
    tdc_checks,
)
from amethyst.prereg import verify_preregistrations

PROCEDURES = {
    "ddi": (ddi_checks, "results"),
    "tdc": (tdc_checks, "tasks"),
    "edit": (edit_checks, "results"),
    "faers": (faers_checks, "results"),
    "prevalence": (prevalence_checks, "results"),
    "collab": (collab_checks, "results"),
}
RECIPE = "results/study_recipe.json"  # private: the index of the legacy records
CHECKOUT_ONLY = ("this command reads the preregistrations and reference files of the source checkout, which this "
                 "installation does not include. Clone the repository, run `python -m pip install -e .` in it, and run "
                 "the command again.")


def preregistration_checks(root):
    """{locked file: digest matches}. A ValueError says what to do where there are no files to check, as in a wheel."""
    if not (root / "preregistrations").is_dir():
        raise ValueError(CHECKOUT_ONLY)
    return verify_preregistrations(root)


def recorded(root):
    recipe = json.loads((root / RECIPE).read_text(encoding="utf-8"))
    data = {}
    for name, (_, key) in PROCEDURES.items():
        entry = recipe["records"][name]
        path = root / entry["path"]
        contents = path.read_bytes()
        if sha256(contents).hexdigest() != entry["sha256"]:
            raise ValueError(f"reproduction record checksum mismatch: {path}")
        data[name] = json.loads(contents)[key]
    return data


def environment():
    env = {"python": platform.python_version()}
    for name in ("numpy", "scipy", "ogb", "torch"):
        try:
            module = __import__(name)
            env[name] = module.__version__
        except ImportError:
            env[name] = "not installed"
    return env


def offline():
    from amethyst import acceptance

    rows = acceptance.run_golden(acceptance.Context(log=lambda *_: None, timing=False))
    for row in rows:
        detail = row.note if row.got is None else f"got {row.got!r} expected {row.expected!r} (|diff| {row.diff:.1e})"
        print(f"{row.verdict} {row.id} {row.metric}: {detail}", flush=True)
    return acceptance.exit_code(rows)


def legacy(root):
    if not (root / RECIPE).is_file():
        print(f"NOT RUN [legacy] v0.1 reproduction records: {RECIPE} is not present (optional; no effect on the exit code)",
              flush=True)
        return 0
    print("Legacy v0.1 reproduction records (scope=legacy, not part of the headline acceptance table):", flush=True)
    code = 0
    for name, values in recorded(root).items():
        check, _ = PROCEDURES[name]
        for label, result in check(values).items():
            status = result.get("status") or ("PASS" if result["passed"] else "FAIL")
            details = {key: value for key, value in result.items() if key not in ("passed", "status")}
            print(f"{status} [legacy] {label} {json.dumps(details)}", flush=True)
            if result["passed"] is False:
                code = 1
    return code


def replay(stages, out, data=None, timing=True, log=print):
    """Run `stages` into the new directory `out`: run.json, stages/<stage>.json and summary.md. Returns (the rows of the
    requested stages, the report). The report lists every other stage as not run."""
    from amethyst import acceptance, datasets

    if out.exists():
        raise ValueError(f"output already exists: {out}")
    stages = list(dict.fromkeys(stages))
    out.mkdir(parents=True)
    env = environment()
    request = {
        "stages": stages,
        "timing": timing,
        "environment": env,
        "data_directory": str(datasets.data_dir(data).resolve()),
        "reference_directory": str(acceptance.GOLDEN.parent.resolve()),
        "expected_sha256": sha256(acceptance.EXPECTED_PATH.read_bytes()).hexdigest(),
    }
    (out / "run.json").write_text(json.dumps(request, indent=2) + "\n", encoding="utf-8", newline="\n")
    selected, _ = acceptance.run(stages, data=data, timing=timing, out_dir=out / "stages", log=log)
    rows, efficiency, runs = acceptance.collect(out / "stages")
    text = acceptance.report(rows, efficiency, env, runs=runs)
    (out / "summary.md").write_text(text, encoding="utf-8", newline="\n")
    return selected, text


def rerun(root, args):
    from amethyst import acceptance

    out = root / "results" / "acceptance_runs" / f"{datetime.now(timezone.utc):%Y%m%dT%H%M%S%fZ}"
    selected, text = replay(args.stages or acceptance.ORDER, out, data=args.data, timing=not args.no_timing,
                            log=lambda *a: print(*a, file=sys.stderr, flush=True))
    report = root / "docs" / "verification" / "acceptance_report.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text, encoding="utf-8", newline="\n")
    print(text, flush=True)
    counts = {verdict: count for verdict, count in acceptance.totals(selected).items() if count}
    print(f"{out / 'summary.md'}: requested stages {counts}", file=sys.stderr, flush=True)
    return acceptance.exit_code(selected)


def verify(args, root):
    if not args.rerun and (args.stages or args.data or args.no_timing):
        raise ValueError("--stages, --data and --no-timing apply to --rerun only")
    if args.stages:
        from amethyst import acceptance

        unknown = [stage for stage in args.stages if stage not in acceptance.ORDER]
        if unknown:
            raise ValueError(f"unknown stage(s): {', '.join(unknown)}; choose from {', '.join(acceptance.ORDER)}")
    locks = preregistration_checks(root)
    bad = [path for path, passed in locks.items() if not passed]
    print(f"Preregistration checksums: {len(locks) - len(bad)}/{len(locks)} passed", flush=True)
    if bad:
        print("Checksum mismatches: " + ", ".join(bad))
        return 1
    if args.rerun:
        return rerun(root, args)
    code = offline()
    if args.offline:
        return code
    codes = (code, legacy(root))  # a missing golden array does not stop the unrelated records
    return 1 if 1 in codes else max(codes)
