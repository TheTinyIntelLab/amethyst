# Research reference environment

The research environment was recorded on 2026-12-19 IST. The machine was an x86-64 Debian GNU/Linux 13 (trixie) guest with Linux 6.12.115+, glibc 2.41, and eight Intel Xeon Sapphire Rapids-class cores with one thread per core and AVX-512 enabled. It ran CPython 3.13.5 built with GCC 14.2.0.

| General-purpose package | Recorded version |
| --- | --- |
| torch | `2.15.0+cpu` |
| numpy | `2.5.5` |
| scipy | `1.18.1` |
| scikit-learn | `1.9.1` |
| pandas | `3.1.1` |
| pyarrow | `26.0.1` |
| requests | `2.34.2` |
| threadpoolctl | `3.8.0` |

The PyTorch build used oneMKL 2024.2, oneDNN 3.13.3, and GNU OpenMP. NumPy and SciPy used separate OpenBLAS builds (`0.3.34.237.2` and `0.3.31.dev`, respectively) that selected the SkylakeX kernel at runtime. scikit-learn used GNU OpenMP. CPU dispatch and thread counts affect floating-point reduction order, so matching the package versions alone cannot establish bit-for-bit equivalence across machines.

This record covers the general-purpose packages and numerical runtime from the historical handoff. The [split-index helper](../tools/regenerate_split_indices.py) works with the Python standard library alone.
