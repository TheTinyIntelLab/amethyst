"""`amethyst verify`: offline checks, legacy record checks, and the live acceptance rerun.

--offline   preregistration digests + A4/A4b golden arrays (no data, no extras)
(default)   --offline plus the legacy v0.1 reproduction records (scope "legacy", not headline)
--rerun     recompute the ENGINEERING_SPEC §4 acceptance table through the public API, write docs/verification/acceptance_report.md,
            print it, exit 1 on any FAIL
"""

import json
import platform
import sys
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


def recorded(root):
    recipe = json.loads((root / "results" / "study_recipe.json").read_text(encoding="utf-8"))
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


def offline(root, args):
    from amethyst import acceptance

    locks = verify_preregistrations(root)
    bad = [path for path, passed in locks.items() if not passed]
    print(f"Preregistration checksums: {len(locks) - len(bad)}/{len(locks)} passed", flush=True)
    if bad:
        print("Checksum mismatches: " + ", ".join(bad))
        return 1
    rows = acceptance.run_golden(acceptance.Context(log=lambda *_: None, timing=False))
    for row in rows:
        print(f"{row.verdict} {row.id} {row.metric}: got {row.got!r} expected {row.expected!r} (|diff| {row.diff:.1e})",
              flush=True)
    return acceptance.exit_code(rows)


def legacy(root):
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


def rerun(root, args):
    from amethyst import acceptance

    out = root / "results" / "acceptance_runs" / "stages"
    acceptance.run(args.stages, data=args.data, timing=not args.no_timing, out_dir=out,
                   log=lambda *a: print(*a, file=sys.stderr, flush=True))
    rows, efficiency, runs = acceptance.collect(out)
    text = acceptance.report(rows, efficiency, environment(), runs=runs)
    report = root / "docs" / "verification" / "acceptance_report.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(text, encoding="utf-8")
    print(text, flush=True)
    return acceptance.exit_code(rows)


def verify(args, root):
    code = offline(root, args)
    if code or args.offline:
        return code
    if args.rerun:
        return rerun(root, args)
    return legacy(root)
