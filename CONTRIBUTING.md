# Contributing

If a score or ranking looks wrong, share the smallest synthetic graph that reproduces it. Include the commit, Python environment, command, and the expected and observed results.

```sh
python -m pip install -e ".[dev]"
python -m pytest
```

For a benchmark change, record the split, seed and input identity with the result. Keep the original protocol and add a new record if the method changes. Before adding a dataset or fitted file, document its source and redistribution terms.
