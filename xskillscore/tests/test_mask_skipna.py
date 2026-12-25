from typing import Callable, List

import numpy as np
import pytest
import xarray as xr
from scipy import stats

from xskillscore.core.deterministic import (
    crmse,
    linslope,
    mae,
    mape,
    median_absolute_error,
    mse,
    pearson_r,
    pearson_r_p_value,
    r2,
    rmse,
    smape,
    spearman_r,
    spearman_r_p_value,
)

# Should only have masking issues when pulling in masked
# grid cells over space.
AXES = ("time", "lat", "lon", ["lat", "lon"], ["time", "lat", "lon"])

distance_metrics: List[Callable] = [crmse, mae, mape, median_absolute_error, mse, rmse, smape]
correlation_metrics: List[Callable] = [
    linslope,
    pearson_r,
    pearson_r_p_value,
    r2,
    spearman_r,
    spearman_r_p_value,
]


@pytest.mark.parametrize("metric", correlation_metrics + distance_metrics)
@pytest.mark.parametrize("dim", AXES)
def test_metrics_masked(a_fixed_nan, b_fixed_nan, dim, metric):
    """Test for all distance-based metrics whether result of skipna does not
    contain any nans when applied along dim with nans."""
    a = a_fixed_nan
    b = b_fixed_nan
    res_skipna = metric(a, b, dim, skipna=True)
    res_no_skipna = metric(a, b, dim, skipna=False)

    if "lon" in dim or "lat" in dim:  # metric is applied along axis with nans
        # res_skipna shouldnt have nans
        if metric not in [spearman_r_p_value, pearson_r_p_value]:
            assert not np.isnan(res_skipna).any()
        # res_no_skipna should have different result then skipna
        assert (res_no_skipna != res_skipna).any()
    else:  # metric is applied along axis without nans
        res_skipna_where_masked = res_skipna.isel(lon=[1, 2], lat=[1, 2])
        res_no_skipna_where_masked = res_no_skipna.isel(lon=[1, 2], lat=[1, 2])

        assert np.isnan(res_skipna_where_masked).all()
        assert np.isnan(res_no_skipna_where_masked).all()
        # res_skipna should have a few nans
        assert np.isnan(res_skipna).any()
        # res_no_skipna should have a few nans
        assert np.isnan(res_no_skipna).any()
        # # res_no_skipna should have different result then skipna
        assert (res_no_skipna != res_skipna).any()


def test_spearman_r_skipna_matches_scipy_without_bottleneck():
    """spearman_r(skipna=True) ranks the complete pairs, with or without
    bottleneck installed (issue 513)."""
    a = xr.DataArray([1.0, 2, 3, np.nan, 5, 6, 7], dims="t")
    b = xr.DataArray([2.0, 1, 4, 3, 7, 5, 6], dims="t")
    expected = stats.spearmanr([1, 2, 3, 5, 6, 7], [2, 1, 4, 7, 5, 6])
    assert float(spearman_r(a, b, dim="t", skipna=True)) == pytest.approx(
        expected.statistic
    )
    assert float(spearman_r_p_value(a, b, dim="t", skipna=True)) == pytest.approx(
        expected.pvalue
    )
    assert np.isnan(float(spearman_r(a, b, dim="t", skipna=False)))
