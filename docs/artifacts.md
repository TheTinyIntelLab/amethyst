# Data and artifacts

Build graph indexes and fit predictors locally. Graph indexes depend on the edges you supply. A fitted molecular store can contain training fingerprints and labels, so give it the same access controls as the training data.

The shared tree includes benchmark runners, the original locked protocols and their checksums, dependency pins, and scalar reference results. Virtual environments, installation caches, raw runs and research fixtures stay local. Two miRTarBase-derived fixtures have no redistribution grant on record. Follow the [reproduction guide](../benchmarks/README.md) to obtain provider inputs and rerun evaluations. [OGB datasets](https://ogb.stanford.edu/docs/linkprop/), [TDC benchmarks](https://tdcommons.ai/benchmark/admet_group/overview/), [FDA adverse-event data](https://fis.fda.gov/extensions/fpd-qde-faers/fpd-qde-faers.html).

The Apache license covers Amethyst's original code. Check the terms of each external input before sharing data or fitted artifacts. [Apache 2.0](../LICENSE).

## Build a distribution

```sh
python -m pip install -e ".[dev]"
python -m build
python -m twine check --strict dist/*
```

The wheel contains the Python package and license files. Install from the checkout or unpack the source archive to work with the paper, examples, or reproducibility tools. The source archive includes the locked protocols and scalar references. Raw datasets, saved predictions and fixture arrays stay in the private archive. Set `AMETHYST_REFERENCE_DATA` only for checks that need those files.

## Check an installed package

```sh
amethyst bench --suite install --out install-check
```

This smoke test works from a checkout installed with `pip install -e .` and from an installed wheel or source archive. It needs no extra, dataset or network connection. From an empty directory and without `PYTHONPATH`, it imports the package in a fresh process, checks that the core import loads no torch, pandas, scikit-learn or RDKit, and runs the installed `amethyst` command with `--version`, `presets`, `rank` and `explain` on a five-edge graph of integer node IDs. `python benchmarks/run_benchmarks.py --suite install` runs the same test from a checkout.

The test checks the install you already have. It does not create a virtual environment, build a distribution or resolve dependencies, so it is not a clean-install test, and it does not reproduce the `install` rows of the recorded reference results.

The exit code is 0 when every step passes, 1 when a step fails, and 2 when `--suite install` cannot run: the package is not installed, or the installed copy is not the one running the benchmark. `--suite all` records that case as `NOT RUN` without failing the run, and at the default offline tier leaves the install test out.
