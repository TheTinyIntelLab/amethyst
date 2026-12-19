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
