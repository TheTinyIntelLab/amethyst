# Files and distribution

GitHub and Hugging Face use the same files, including this repository's README, source, license, citation, benchmark summary, and synthetic examples and tests. Hugging Face uses the README's metadata and text as the model card. [Hugging Face model cards](https://huggingface.co/docs/hub/model-cards).

Build graph indexes or fit predictors locally with inputs you are allowed to use. The repository ships the code for those steps. A fitted molecular store can contain training fingerprints and labels, so keep it under the same access controls as its inputs.

The shared tree includes benchmark runners, the original locked protocols and their checksums, dependency pins, and scalar reference results. Virtual environments, installation caches, raw runs and research fixtures stay local. Two miRTarBase-derived fixtures have no redistribution grant on record. Follow the [reproduction guide](../benchmarks/README.md) to obtain provider inputs and rerun evaluations. [OGB datasets](https://ogb.stanford.edu/docs/linkprop/), [TDC benchmarks](https://tdcommons.ai/benchmark/admet_group/overview/), [FDA adverse-event data](https://fis.fda.gov/extensions/fpd-qde-faers/fpd-qde-faers.html).

Every file in the shared tree fits ordinary Git. [GitHub file limits](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github).
