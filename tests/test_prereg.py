from pathlib import Path

from amethyst.prereg import verify_preregistrations


def test_reproduction_scripts_and_archived_locks_match_digests():
    root = Path(__file__).resolve().parents[1]
    checks = verify_preregistrations(root)
    assert all(checks.values()), [name for name, ok in checks.items() if not ok]


def test_a_lock_without_its_checksum_fails(tmp_path):
    folder = tmp_path / "preregistrations"
    folder.mkdir()
    (folder / "x.locked.md").write_text("x")
    assert verify_preregistrations(tmp_path) == {"x.locked.md": False}
