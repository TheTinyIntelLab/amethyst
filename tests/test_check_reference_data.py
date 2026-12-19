"""The reference-data checksum tool, on synthetic files only."""

import importlib.util
import json
from hashlib import sha256
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "check_reference_data.py"
spec = importlib.util.spec_from_file_location("check_reference_data", TOOL)
tool = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tool)


def test_exit_code_follows_the_files(tmp_path, capsys):
    published, data = tmp_path / "published", tmp_path / "data"
    for folder in (published, data / "fixtures", data / "golden"):
        folder.mkdir(parents=True)
    digest = sha256(b"example").hexdigest()
    (published / "fixtures.json").write_text(json.dumps({"small": {"sha256": digest}}), encoding="utf-8")
    (published / "golden.sha256").write_text(f"{digest}  scores.npy\n", encoding="utf-8")
    fixture, golden = data / "fixtures" / "small.npz", data / "golden" / "scores.npy"

    fixture.write_bytes(b"example")
    assert tool.main([str(data)], published) == 2  # the golden file is missing
    golden.write_bytes(b"changed")
    assert tool.main([str(data)], published) == 1
    assert "MISMATCH golden/scores.npy" in capsys.readouterr().out
    golden.write_bytes(b"example")
    assert tool.main([str(data)], published) == 0
    assert sorted(path.name for path in data.rglob("*")) == ["fixtures", "golden", "scores.npy", "small.npz"]


def test_published_manifests_list_the_reference_files():
    files = tool.expected()
    assert sum(name.startswith("fixtures/") for name in files) == 4
    assert sum(name.startswith("golden/") for name in files) == 6
