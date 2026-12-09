"""Property-based tests for deterministic metrics.

The properties fall into three groups:

* mathematical identities that hold for any input (non-negativity, symmetry,
  ``rmse == sqrt(mse)``, bounds and invariances of correlations),
* consistency between code paths that must give the same answer (numpy vs
  dask, transposed inputs, accessor vs function, equal weights vs no weights,
  ``skipna=True`` vs dropping NaNs first),
* agreement with reference implementations in scipy and scikit-learn.
"""

import numpy as np
import pytest

pytest.importorskip("hypothesis")

import hypothesis.extra.numpy as npst  # noqa: E402
import hypothesis.strategies as st  # noqa: E402
import xarray as xr  # noqa: E402
from hypothesis import assume, given  # noqa: E402
from scipy import stats  # noqa: E402

import xskillscore as xs  # noqa: E402

from ._strategies import (  # noqa: E402
    FINITE,
    has_spread,
    nan_masked_series,
    pairs,
    reduce_dims,
)

DISTANCES = [xs.rmse, xs.mse, xs.mae, xs.median_absolute_error]
CORRELATIONS = [xs.pearson_r, xs.spearman_r]


# --- identities --------------------------------------------------------------
@pytest.mark.parametrize("metric", DISTANCES)
@given(ab=pairs(), dim=reduce_dims)
def test_distance_nonnegative_symmetric_zero_on_identity(metric, ab, dim):
    a, b = ab
    actual = metric(a, b, dim=dim)
    assert (actual >= 0).all()
    xr.testing.assert_allclose(actual, metric(b, a, dim=dim))
    assert (metric(a, a, dim=dim) == 0).all()


@given(ab=pairs(), dim=reduce_dims)
def test_rmse_is_sqrt_mse(ab, dim):
    a, b = ab
    xr.testing.assert_allclose(xs.rmse(a, b, dim=dim), np.sqrt(xs.mse(a, b, dim=dim)))


@given(ab=pairs(), dim=reduce_dims)
def test_me_is_mean_difference(ab, dim):
    a, b = ab
    xr.testing.assert_allclose(xs.me(a, b, dim=dim), (a - b).mean(dim))


@pytest.mark.parametrize("metric", CORRELATIONS)
@given(ab=pairs(), dim=reduce_dims)
def test_correlation_bounded_and_symmetric(metric, ab, dim):
    a, b = ab
    r = metric(a, b, dim=dim)
    assert ((np.abs(r) <= 1) | r.isnull()).all()
    xr.testing.assert_allclose(r, metric(b, a, dim=dim))


@pytest.mark.parametrize("metric", CORRELATIONS)
@given(
    ab=pairs(min_time=3),
    k=st.floats(0.1, 10),
    c=st.floats(-10, 10),
    sign=st.sampled_from([-1, 1]),
)
def test_correlation_of_affine_transform_is_plus_minus_one(metric, ab, k, c, sign):
    a, _ = ab
    assume(has_spread(a))
    b = sign * k * a + c
    # the transform must not merge distinct values through rounding,
    # e.g. -3e-121 + 1 == 1, which would create ties and change the ranks
    for x in a.x.values:
        assume(len(np.unique(b.sel(x=x))) == len(np.unique(a.sel(x=x))))
    expected = xr.full_like(a.isel(time=0, drop=True), float(sign))
    xr.testing.assert_allclose(metric(a, b, dim="time"), expected)


@pytest.mark.parametrize("metric", CORRELATIONS + [xs.r2, xs.linslope])
@given(
    n=st.integers(2, 12),
    va=FINITE,
    b=npst.arrays(np.float64, 12, elements=FINITE),
    use_dask=st.booleans(),
)
def test_constant_series_is_not_correlated(metric, n, va, b, use_dask):
    """A constant series has no variance: correlation is undefined, and so is
    the slope against a constant predictor.

    Regression test: rounding noise in the mean of a constant series used to
    give r = +/-1 with p = 0 on numpy and NaN on dask.
    """
    a = xr.DataArray(np.full(n, va), dims="time")
    b = xr.DataArray(b[:n], dims="time")
    if use_dask:
        a, b = a.chunk(), b.chunk()
    if metric is xs.r2:
        # r2 normalises by the variance of the first argument (observations)
        result = float(metric(a, b, dim="time"))
        assert np.isnan(result) or result == -np.inf
    elif metric is xs.linslope:
        assert np.isnan(float(metric(a, b, dim="time")))
        # regressing a constant response on anything gives a flat line
        if has_spread(b):
            assert float(metric(b, a, dim="time")) == 0
    else:
        assert np.isnan(float(metric(a, b, dim="time")))
        assert np.isnan(float(metric(b, a, dim="time")))


@given(n=st.integers(3, 12), va=FINITE)
def test_constant_series_pearson_p_value_is_nan(n, va):
    a = xr.DataArray(np.full(n, va), dims="time")
    assert np.isnan(float(xs.pearson_r_p_value(a, a + 1.0, dim="time")))


# --- consistency between code paths -----------------------------------------------
@pytest.mark.parametrize(
    "metric", [xs.rmse, xs.mae, xs.me, xs.pearson_r, xs.spearman_r, xs.mape, xs.smape, xs.r2]
)
@given(ab=pairs(min_time=3), dim=reduce_dims)
def test_dask_transpose_and_accessor_agree(metric, ab, dim):
    a, b = ab
    expected = metric(a, b, dim=dim)
    xr.testing.assert_allclose(metric(a.chunk(), b.chunk(), dim=dim).compute(), expected)
    xr.testing.assert_allclose(metric(a.T, b, dim=dim).transpose(*expected.dims), expected)
    ds = xr.Dataset({"a": a, "b": b})
    xr.testing.assert_allclose(getattr(ds.xs, metric.__name__)("a", "b", dim=dim), expected)


@pytest.mark.parametrize("metric", [xs.rmse, xs.mse, xs.mae, xs.me, xs.pearson_r, xs.r2])
@given(ab=pairs(min_time=3), w=st.floats(0.1, 100))
def test_equal_weights_equal_unweighted(metric, ab, w):
    a, b = ab
    weights = xr.full_like(a.time, w, dtype=float)
    xr.testing.assert_allclose(metric(a, b, dim="time", weights=weights), metric(a, b, dim="time"))


@pytest.mark.parametrize(
    "metric", [xs.rmse, xs.mse, xs.mae, xs.me, xs.median_absolute_error] + CORRELATIONS
)
@given(ab=nan_masked_series())
def test_skipna_equals_dropping_nans(metric, ab):
    a, b = ab
    valid = a.notnull() & b.notnull()
    assume(int(valid.sum()) >= 3)
    a_valid, b_valid = a.where(valid, drop=True), b.where(valid, drop=True)
    if metric in CORRELATIONS:
        assume(has_spread(a_valid, b_valid))
    xr.testing.assert_allclose(
        metric(a, b, dim="time", skipna=True), metric(a_valid, b_valid, dim="time")
    )


# --- reference implementations -----------------------------------------------
@given(ab=pairs(min_time=3, max_x=1))
def test_pearson_r_and_p_value_match_scipy(ab):
    a, b = (da.isel(x=0) for da in ab)
    assume(has_spread(a, b))
    expected = stats.pearsonr(a.values, b.values)
    np.testing.assert_allclose(xs.pearson_r(a, b, dim="time"), expected[0], atol=1e-10)
    # for |r| -> 1 with few samples p is ill-conditioned: with n=3 (dof=1),
    # p ~ sqrt(1 - |r|), so a 1e-16 rounding difference in r gives 1e-8 in p
    np.testing.assert_allclose(xs.pearson_r_p_value(a, b, dim="time"), expected[1], atol=1e-6)


@given(ab=pairs(min_time=3, max_x=1))
def test_spearman_r_matches_scipy(ab):
    a, b = (da.isel(x=0) for da in ab)
    assume(len(np.unique(a)) > 1 and len(np.unique(b)) > 1)
    expected = stats.spearmanr(a.values, b.values)
    np.testing.assert_allclose(xs.spearman_r(a, b, dim="time"), expected[0], atol=1e-10)


@given(ab=pairs(min_time=2, max_x=1))
def test_r2_matches_sklearn(ab):
    metrics = pytest.importorskip("sklearn.metrics")
    a, b = (da.isel(x=0) for da in ab)
    assume(has_spread(a))
    expected = metrics.r2_score(a.values, b.values)
    np.testing.assert_allclose(xs.r2(a, b, dim="time"), expected, rtol=1e-8, atol=1e-8)
