# Contributing

If a score or ranking looks wrong, send us the smallest made-up graph that shows it. Tell us the commit, your Python environment, the command you ran, what you expected and what you got.

```sh
python -m pip install -e ".[dev]"
python -m pytest
```

For a benchmark change, record the split, seed and input identity with the result. If the method changes, leave the original protocol alone and add a new record. Before adding a dataset or fitted file, document its source and redistribution terms.
