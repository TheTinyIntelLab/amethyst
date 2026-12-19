"""Use the CLI to rank unseen links from a toy CSV, then explain the first result."""

import json
import math
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    with TemporaryDirectory(prefix="amethyst-tutorial-") as directory:
        edges = Path(directory) / "edges.csv"
        # Headerless, two integer columns. Pass the node count to include isolated node 5.
        edges.write_text("0,1\n0,2\n1,2\n2,3\n3,4\n", encoding="utf-8")
        cli = [sys.executable, "-B", "-m", "amethyst"]
        query = ["--edges", str(edges), "--num-nodes", "6", "--head", "0", "--json"]
        rank = subprocess.run([*cli, "rank", *query, "-k", "3"], check=True, capture_output=True, text=True)
        ranked = json.loads(rank.stdout)["ranked"]
        assert {candidate for candidate, _ in ranked} == {3, 4, 5}
        assert ranked[-1] == [5, 0]
        tail, score = ranked[0]
        assert tail == 4 and score > 0

        # --top limits the number of returned terms. Two directions over six nodes give at most twelve here.
        explain = subprocess.run([*cli, "explain", *query, "--tail", str(tail), "--top", "12"], check=True, capture_output=True, text=True)
        result = json.loads(explain.stdout)
        assert result["head"] == 0 and result["tail"] == tail and result["terms"]
        assert math.isclose(result["score"], score, rel_tol=1e-6)
        assert math.isclose(result["sum_of_terms"], score, rel_tol=1e-6)
        print(f"CLI rank returned {ranked}. CLI explain reconstructed the first score from {len(result['terms'])} terms.")


if __name__ == "__main__":
    main()
