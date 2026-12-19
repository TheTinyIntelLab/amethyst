"""Convert ordered, caller-supplied split memberships into source indices."""

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path


def regenerate_indices(source: list[str], train: list[str], valid: list[str]) -> dict[str, list[int]]:
    """Consume duplicate identifiers in source order, starting with training."""
    positions: dict[str, deque[int]] = defaultdict(deque)
    for index, identifier in enumerate(source):
        positions[identifier].append(index)

    indices: dict[str, list[int]] = {}
    for name, members in (("train", train), ("valid", valid)):
        split_indices: list[int] = []
        for offset, identifier in enumerate(members):
            available = positions.get(identifier)
            if not available:
                raise ValueError(f"{name}[{offset}] has no remaining source occurrence")
            split_indices.append(available.popleft())
        indices[f"{name}_idx"] = split_indices

    if len(train) + len(valid) != len(source):
        raise ValueError("train and valid must cover every source occurrence")
    return indices


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON file with source, train, and valid arrays")
    args = parser.parse_args()

    try:
        document = json.loads(args.input.read_text(encoding="utf-8"))
        if not isinstance(document, dict) or document.keys() != {"source", "train", "valid"}:
            raise ValueError("expected a JSON object with source, train, and valid fields")
        for name, values in document.items():
            if not isinstance(values, list) or not all(isinstance(value, str) for value in values):
                raise ValueError(f"{name} must be an array of strings")
        indices = regenerate_indices(**document)
    except (OSError, ValueError) as error:
        parser.error(str(error))

    print(json.dumps(indices))


if __name__ == "__main__":
    main()
