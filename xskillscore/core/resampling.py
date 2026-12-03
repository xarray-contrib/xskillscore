from __future__ import annotations

from math import prod
from typing import List, Optional

import dask.array as da
import numpy as np
import xarray as xr
from dask import config
from dask.utils import parse_bytes

from .types import XArray

CONCAT_KWARGS = {"coords": "minimal", "compat": "override"}


def _gen_idx(
    forecast: XArray,
    dim: str,
    iterations: int,
    select_dim_items: int,
    replace: bool,
    new_dim: xr.DataArray,
) -> XArray:
    """Generate indices to select from. Replace decides whether resampling is with or
    without replacement.

    Args: (selected)
        select_dim_items(int) : number of new items in dim to select
        new_dim (xr.DataArray) : new dimension of above
    """
    if replace:
        idx = np.random.randint(0, forecast[dim].size, (iterations, select_dim_items))
    elif not replace:
        # create 2d np.arange
        idx = np.linspace(
            (np.arange(select_dim_items)),
            (np.arange(select_dim_items)),
            iterations,
            dtype="int",
        )
        # shuffle each line
        for ndx in np.arange(iterations):
            np.random.shuffle(idx[ndx])
    idx_da = xr.DataArray(
        idx,
        dims=("iteration", dim),
        coords=({"iteration": range(iterations), dim: new_dim}),
    )
    return idx_da


def resample_iterations(
    forecast: XArray,
    iterations: int,
    dim: str = "member",
    dim_max: Optional[int] = None,
    replace: bool = True,
) -> XArray:
    """Resample over ``dim`` by index ``iterations`` times.

    .. note::
        This gives the same result as
        :py:func:`~xskillscore.resampling.resample_iterations_idx` but slower.
        With Dask, this function adds tasks for each iteration.
        :py:func:`~xskillscore.resampling.resample_iterations_idx` groups iterations
        in the same output chunk.

    Parameters
    ----------
    forecast : xr.DataArray, xr.Dataset
        Forecast.
    iterations : int
        Number of resampling iterations.
    dim : str
        Dimension name to resample over. Defaults to ``'member'``.
    dim_max : int
        Number of items to select in `dim`.
    replace : bool
        Resampling with or without replacement. Defaults to ``True``.

    Returns
    -------
    forecast_smp : xr.DataArray, xr.Dataset
        data resampled along dimension ``dim`` with additional ``dim='iteration'``.

    Examples
    --------
    >>> a = xr.DataArray(np.random.rand(1000, 3, 3), dims=["time", "x", "y"])
    >>> xs.resample_iterations(a, 500, "time")  # doctest: +SKIP
    <xarray.DataArray (time: 1000, x: 3, y: 3, iteration: 500)>

    See also
    --------
    :py:func:`~xskillscore.resampling.resample_iterations_idx`

    References
    ----------
    * Mason, S. J., & Mimmack, G. M. (1992). The use of bootstrap confidence intervals
      for the correlation coefficient in climatology. Theoretical and Applied
      Climatology, 45(4), 229–233. https://doi.org/10/b6fnsv

    * Mason, S. J. (2008). Understanding forecast verification statistics.
      Meteorological Applications, 15(1), 31–40. https://doi.org/10/bgvgnz

    * Goddard, L., Kumar, A., Solomon, A., Smith, D., Boer, G., Gonzalez, P.,
      Kharin, V., Merryfield, W., Deser, C., Mason, S. J., Kirtman, B. P., Msadek, R.,
      Sutton, R., Hawkins, E., Fricker, T., Hegerl, G., Ferro, C. a. T.,
      Stephenson, D. B., Meehl, G. A., … Delworth, T. (2013). A verification framework
      for interannual-to-decadal predictions experiments. Climate Dynamics, 40(1–2),
      245–272. https://doi.org/10/f4jjvf
    """
    if dim_max is not None and dim_max <= forecast[dim].size:
        # select only dim_max items
        select_dim_items = dim_max
        new_dim = forecast[dim].isel({dim: slice(None, dim_max)})
    else:
        select_dim_items = forecast[dim].size
        new_dim = forecast[dim]

    # generate random indices to select from
    idx_da = _gen_idx(forecast, dim, iterations, select_dim_items, replace, new_dim)
    # select those indices in a loop
    forecast_smp_list: List[XArray] = []
    for i in np.arange(iterations):
        idx = idx_da.sel(iteration=i).data
        forecast_smp_list.append(forecast.isel({dim: idx}).assign_coords({dim: new_dim}))
    forecast_smp = xr.concat(forecast_smp_list, dim="iteration", **CONCAT_KWARGS)
    forecast_smp["iteration"] = np.arange(iterations)
    if dim not in forecast.coords:
        del forecast_smp.coords[dim]
    return forecast_smp.transpose(..., "iteration")


def resample_iterations_idx(
    forecast: XArray,
    iterations: int,
    dim: str = "member",
    dim_max: Optional[int] = None,
    replace: bool = True,
) -> XArray:
    """Resample over ``dim`` by index ``iterations`` times.

    .. note::
        This is a much faster way to bootstrap/resample each iteration
        individually and applying the function to it. This will create a
        DataArray with dimension ``iteration`` of size ``iterations``.
        With one Dask chunk along ``dim``, increasing ``iterations`` grows each
        output chunk while the task count stays constant. With multiple chunks
        along ``dim``, samples are gathered across chunks in batches. Each batch
        holds all iterations for at least one position along ``dim``. Chunk the
        other dimensions if a single position across all iterations is too large.

    Parameters
    ----------
        forecast : xr.DataArray, xr.Dataset
            Forecast.
        iterations : int
            Number of resampling iterations.
        dim : str
            Dimension name to resample over. Defaults to ``'member'``.
        replace : bool
            Resampling with or without replacement. Defaults to ``True``.
        dim_max : int
            Number of item from ``dim`` to return.

    Returns
    -------
    forecast_smp : xr.DataArray, xr.Dataset
        data resampled along dimension ``dim`` with additional ``dim='iteration'``.

    Examples
    --------
    >>> a = xr.DataArray(
    ...     np.random.rand(1000, 3, 3),
    ...     coords=[
    ...         ("time", np.arange(1000)),
    ...         ("x", np.arange(3)),
    ...         ("y", np.arange(3)),
    ...     ],
    ... )
    >>> xs.resample_iterations_idx(a, 500, "time")  # doctest: +SKIP
    <xarray.DataArray (time: 1000, x: 3, y: 3, iteration: 500)>
    >>> chunked = a.chunk({"time": 100})
    >>> xs.resample_iterations_idx(chunked, 10, "time").sizes["iteration"]
    10

    See also
    --------
    :py:func:`~xskillscore.resampling.resample_iterations`

    References
    ----------
    * Mason, S. J., & Mimmack, G. M. (1992). The use of bootstrap confidence intervals
      for the correlation coefficient in climatology. Theoretical and Applied
      Climatology, 45(4), 229–233. https://doi.org/10/b6fnsv

    * Mason, S. J. (2008). Understanding forecast verification statistics.
      Meteorological Applications, 15(1), 31–40. https://doi.org/10/bgvgnz

    * Goddard, L., Kumar, A., Solomon, A., Smith, D., Boer, G., Gonzalez, P.,
      Kharin, V., Merryfield, W., Deser, C., Mason, S. J., Kirtman, B. P., Msadek, R.,
      Sutton, R., Hawkins, E., Fricker, T., Hegerl, G., Ferro, C. a. T.,
      Stephenson, D. B., Meehl, G. A., … Delworth, T. (2013). A verification framework
      for interannual-to-decadal predictions experiments. Climate Dynamics, 40(1–2),
      245–272. https://doi.org/10/f4jjvf
    """
    if dim not in forecast.coords:
        forecast.coords[dim] = np.arange(0, forecast[dim].size)
        dim_coord_set = True
    else:
        dim_coord_set = False

    select_dim_items = forecast[dim].size
    new_dim = forecast[dim]

    def select_bootstrap_indices_ufunc(x, idx):
        """Selects multi-level indices ``idx`` from xarray object ``x`` for all
        iterations."""
        # `apply_ufunc` sometimes adds a singleton dimension on the end, so we squeeze
        # it out here. This leverages multi-level indexing from numpy, so we can
        # select a different set of, e.g., ensemble members for each iteration and
        # construct one large DataArray with ``iterations`` as a dimension.
        return np.moveaxis(x.squeeze()[idx.squeeze().transpose()], 0, -1)

    def take_across_chunks(array, indices):
        """Gather each iteration from the full sampled axis of a chunked variable."""
        flat_indices = indices.ravel()
        if isinstance(array, da.Array) and indices.size:
            # Group complete rows of bootstrap draws so reshaping preserves each batch.
            iterations_per_row = indices.shape[-1]
            row_bytes = prod(array.chunksize[:-1]) * array.itemsize * iterations_per_row
            target_bytes = parse_bytes(config.get("array.chunk-size"))
            rows = min(array.chunksize[-1], max(1, target_bytes // max(1, row_bytes)))
            flat_indices = da.from_array(flat_indices, chunks=rows * iterations_per_row)
        selected = np.take(array, flat_indices, axis=-1)
        return selected.reshape(array.shape[:-1] + indices.shape)

    # generate random indices to select from
    idx_da = _gen_idx(forecast, dim, iterations, select_dim_items, replace, new_dim)
    variables = (forecast,) if isinstance(forecast, xr.DataArray) else forecast.data_vars.values()
    split_dim = any(len(var.variable.chunksizes.get(dim, ())) > 1 for var in variables)
    # select those indices in one go
    transpose_kwargs = {"transpose_coords": False} if isinstance(forecast, xr.DataArray) else {}
    # bug fix if singleton dimension
    singleton_dims = []
    for d in forecast.dims:
        if forecast.sizes[d] == 1:
            singleton_dims.append(d)
            forecast = forecast.isel({d: [0] * 2})

    # bug fix when only one iteration
    if iterations == 1:
        forecast_smp = forecast.isel({dim: idx_da.isel(iteration=0, drop=True).values})
    elif split_dim:
        # Bootstrap indices span the entire sampled dimension, including other chunks.
        forecast_smp = xr.apply_ufunc(
            take_across_chunks,
            forecast,
            idx_da,
            input_core_dims=[[dim], [dim, "iteration"]],
            output_core_dims=[[dim, "iteration"]],
            dask="allowed",
        ).transpose(dim, ..., "iteration", **transpose_kwargs)
    else:
        forecast_smp = xr.apply_ufunc(
            select_bootstrap_indices_ufunc,
            forecast.transpose(dim, ..., **transpose_kwargs),
            idx_da,
            dask="parallelized",
            output_dtypes=[float],
        )
    # return only dim_max members
    if dim_max is not None and dim_max <= forecast[dim].size:
        forecast_smp = forecast_smp.isel({dim: slice(None, dim_max)})
    if dim_coord_set:
        del forecast_smp.coords[dim]
    for d in singleton_dims:
        forecast_smp = forecast_smp.isel({d: [0]})
    return forecast_smp
