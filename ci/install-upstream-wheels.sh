#!/usr/bin/env bash
set -euo pipefail

# Only names that ci/dev.yml installs as conda packages: `conda uninstall`
# aborts entirely (removing nothing) if any listed package is missing.
conda uninstall -y --force \
    numpy \
    pandas \
    dask-core \
    cftime \
    bottleneck \
    scipy \
    xarray

# to limit the runtime of Upstream CI
python -m pip install \
    -i https://pypi.anaconda.org/scientific-python-nightly-wheels/simple \
    --no-deps \
    --pre \
    --upgrade \
    numpy \
    scipy \
    matplotlib \
    pandas
# xhistogram stays on the conda-forge release: its git main does not build on
# Python >= 3.12 (setup.py uses configparser.SafeConfigParser).
python -m pip install \
    --no-deps \
    --upgrade \
    git+https://github.com/dask/dask \
    git+https://github.com/Unidata/cftime \
    git+https://github.com/pydata/xarray \
    git+https://github.com/pydata/bottleneck
