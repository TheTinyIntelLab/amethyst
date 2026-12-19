"""The Collab default replay: its statistics, baseline kernels and input guard, without the dataset or torch."""

import hashlib
import importlib.util
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

import amethyst as am
from amethyst import baselines

TOOL = Path(__file__).resolve().parents[1] / "tools" / "replay_collab_default.py"
if not TOOL.is_file():
    pytest.skip("the replay tool is only in a source checkout", allow_module_level=True)
spec = importlib.util.spec_from_file_location("replay_collab_default", TOOL)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)


def test_bootstrap_matches_resampling_the_scores_themselves():
    data = np.random.default_rng(1)
    pos, neg = data.integers(0, 6, 30).astype(float), data.integers(0, 6, 80).astype(float)  # many ties
    k, reps, seed = 5, 25, 7
    joint, fixed = replay.bootstrap({"default": (pos, neg)}, k, reps, seed)

    rng, negative_rng = (np.random.default_rng(s) for s in np.random.SeedSequence(seed).spawn(2))
    order = np.argsort(-neg, kind="stable")  # 40k >= len(neg), so every negative is tracked
    tracked = np.unique(order)
    probability = np.r_[np.full(len(tracked), 1 / len(neg)), 0.0]
    for i in range(reps):
        picked = rng.integers(0, len(pos), len(pos))
        counts = negative_rng.multinomial(len(neg), probability)[:-1]
        sample = np.repeat(neg, counts)
        assert joint["default"][i] == replay.hits(pos[picked], sample, k).mean()
        assert fixed["default"][i] == replay.hits(pos, neg, k)[picked].mean()


def test_compare_applies_holm_and_the_verdict_rule():
    better, noise = np.full(1500, 0.9), np.r_[np.full(750, 0.79), np.full(750, 0.81)]
    draws = {"default": better, "AA": noise, "CN": better - 0.3}
    out = replay.compare({"default": 0.9, "AA": 0.8, "CN": 0.6}, draws, positives=1000, delta=0.01)
    assert out["CN"]["verdict"] == "WIN" and out["CN"]["p_holm"] == 2 * out["CN"]["p"]
    assert out["AA"]["p_holm"] >= out["CN"]["p_holm"]
    lost = replay.compare({"default": 0.6, "AA": 0.9}, {"default": better - 0.3, "AA": better}, positives=1000, delta=0.01)
    assert lost["AA"]["verdict"] == "LOSS"


def test_baseline_pairs_match_the_package_kernels():
    data = np.random.default_rng(2)
    edges = data.integers(0, 40, (150, 2))
    graph = am.Graph.from_edges(edges[edges[:, 0] != edges[:, 1]], num_nodes=40)
    pairs = data.integers(0, 40, (300, 2))
    matrix = graph.matrix()
    for name in ("AA", "RA", "CN"):
        expected = baselines.score_pairs(graph, name, pairs)
        assert np.array_equal(replay.baseline_pairs(matrix, name, pairs, block=7), expected)

    dense = matrix.toarray()
    degree = dense.sum(1)
    heads, tails = pairs.T
    common = np.where(heads == tails, 0, (dense[heads] * dense[tails]).sum(1))
    jaccard = common / np.maximum(degree[heads] + degree[tails] - common, 1)
    assert np.allclose(replay.baseline_pairs(matrix, "Jaccard", pairs), jaccard)
    assert np.array_equal(replay.baseline_pairs(matrix, "degree", pairs), degree[heads] * degree[tails])


def test_changed_split_file_is_refused_before_loading(tmp_path, capsys):
    archive = tmp_path / "collab.zip"
    with ZipFile(archive, "w") as z:
        for split in ("train", "valid", "test"):
            z.writestr(f"collab/split/time/{split}.pt", b"not the recorded file")
    out = tmp_path / "run.json"
    with pytest.raises(SystemExit) as stopped:
        replay.main(["--archive", str(archive), "--out", str(out)])
    assert stopped.value.code == 2 and not out.exists()
    message = capsys.readouterr().err
    assert "differs from the recorded SHA-256" in message and "scripts/fetch_benchmarks.py collab" in message


@pytest.mark.parametrize("truncated, reason", [(False, "expected one test split file, found 0"), (True, "not a zip file")])
def test_incomplete_or_truncated_archive_names_the_fetch_command(monkeypatch, tmp_path, capsys, truncated, reason):
    archive = tmp_path / "collab.zip"
    if truncated:
        archive.write_bytes(b"PK\x03\x04 cut off")
    else:  # an older cache with intact train and validation files only
        with ZipFile(archive, "w") as z:
            for split in ("train", "valid"):
                z.writestr(f"collab/split/time/{split}.pt", split)
    digests = {split: hashlib.sha256(split.encode()).hexdigest() for split in ("train", "valid", "test")}
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps({"dataset": {"member_sha256": digests}}), encoding="utf-8")
    monkeypatch.setattr(replay, "RECIPE", recipe)
    with pytest.raises(SystemExit) as stopped:
        replay.main(["--archive", str(archive), "--out", str(tmp_path / "run.json")])
    assert stopped.value.code == 2 and not (tmp_path / "run.json").exists()
    message = capsys.readouterr().err
    assert reason in message and "scripts/fetch_benchmarks.py collab" in message


def test_recorded_values_are_compared_one_by_one():
    expected = json.loads(replay.RECIPE.read_text(encoding="utf-8"))["expected"]
    assert expected["hits50"]["default"] == 0.6202162792203587
    assert replay.differences(expected, expected) == []
    changed = json.loads(json.dumps(expected))
    changed["joint_ci95"]["default"][0] += 1e-9
    del changed["default_minus"]["AA"]["verdict"]
    paths = [path for path, _, _ in replay.differences(expected, changed)]
    assert paths == ["joint_ci95.default[0]", "default_minus.AA.verdict"]
