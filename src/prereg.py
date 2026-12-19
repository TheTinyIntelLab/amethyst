"""Verify the research preregistrations against their sha256 sidecars.

Every ``preregistrations/<name>.locked.md`` must match its sidecar (``<name>.locked.md.sha256`` or the older
``<name>.sha256``); a missing sidecar is a failure. The first token of the sidecar is the expected digest.
``preregistrations/agent_authored/`` holds files written by the coding agent; they are not research locks
and are not checked here (see the README in that folder).
"""

from hashlib import sha256


def sidecar_for(record):
    for candidate in (record.with_name(record.name + ".sha256"),
                      record.with_name(record.name.removesuffix(".locked.md") + ".sha256")):
        if candidate.is_file():
            return candidate
    return None


def verify_preregistrations(root):
    folder = root / "preregistrations"
    checked = {}
    for record in sorted(folder.glob("*.locked.md")):
        sidecar = sidecar_for(record)
        if sidecar is None:
            checked[record.name] = False
            continue
        tokens = sidecar.read_text(encoding="ascii").split()
        if not tokens:
            raise ValueError(f"empty checksum sidecar: {sidecar}")
        checked[record.name] = sha256(record.read_bytes()).hexdigest() == tokens[0]
    if not checked:
        raise FileNotFoundError(f"no preregistrations under {folder}")
    return checked
