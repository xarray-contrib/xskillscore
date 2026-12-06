from __future__ import annotations

from typing import List, TypeVar, Union

import xarray as xr

XArray = Union[xr.Dataset, xr.DataArray]
# Metrics return the type of their inputs: DataArray for DataArrays, Dataset for
# Datasets, and Dataset | DataArray for mixed inputs.
XArrayT = TypeVar("XArrayT", bound=XArray)
# XArray = xr.Dataset | xr.DataArray
# raises error during build:
# TypeError: unsupported operand type(s) for |: 'ABCMeta' and 'type'
Dim = Union[List[str], str]
# Dim = List[str] | str
