"""Property-based tests for probabilistic and categorical metrics."""

import numpy as np
import pytest

pytest.importorskip("hypothesis")

import hypothesis.strategies as st  # noqa: E402
import xarray as xr  # noqa: E402
from hypothesis import given  # noqa: E402

import xskillscore as xs  # noqa: E402

from ._strategies import ensembles  # noqa: E402

thresholds = st.floats(-1e3, 1e3)


@given(of=ensembles())
def test_crps_ensemble_nonnegative_and_single_member_is_mae(of):
    o, f = of
    crps = xs.crps_ensemble(o, f, dim=[])
    assert (crps >= -1e-9).all()
    if f.sizes["member"] == 1:
        xr.testing.assert_allclose(crps, abs(f.isel(member=0, drop=True) - o))


@given(of=ensembles())
def test_crps_ensemble_perfect_forecast_is_zero(of):
    o, f = of
    perfect = o.expand_dims(member=f.sizes["member"]).transpose(*f.dims)
    np.testing.assert_allclose(xs.crps_ensemble(o, perfect, dim=[]), 0, atol=1e-9)


@given(of=ensembles())
def test_rank_histogram_counts_every_observation(of):
    o, f = of
    rh = xs.rank_histogram(o, f, dim="time")
    assert int(rh.sum()) == o.sizes["time"]
    assert rh.sizes["rank"] == f.sizes["member"] + 1


@given(of=ensembles(), threshold=thresholds)
def test_brier_score_bounded(of, threshold):
    o, f = of
    bs = xs.brier_score(o > threshold, (f > threshold).mean("member"), dim="time")
    assert ((bs >= 0) & (bs <= 1)).all()


@given(of=ensembles(), threshold=thresholds)
def test_threshold_brier_score_matches_brier_score(of, threshold):
    o, f = of
    tbs = xs.threshold_brier_score(o, f, threshold, dim="time").drop_vars("threshold")
    bs = xs.brier_score(o > threshold, (f > threshold).mean("member"), dim="time")
    xr.testing.assert_allclose(tbs, bs)


@given(of=ensembles())
def test_rps_nonnegative_and_zero_for_perfect_forecast(of):
    o, f = of
    edges = np.array([-100.0, 0.0, 100.0])
    assert (xs.rps(o, f, edges, dim="time") >= -1e-12).all()
    perfect = o.expand_dims(member=f.sizes["member"]).transpose(*f.dims)
    assert (xs.rps(o, perfect, edges, dim="time") == 0).all()


@given(
    of=ensembles(),
    edges=st.lists(thresholds, min_size=2, max_size=5, unique=True).map(np.sort),
)
def test_contingency_table_counts_values_inside_edges(of, edges):
    """Bins follow np.histogram: [e0, e1), ..., [e_n-1, e_n]."""
    o, f = of
    f = f.isel(member=0, drop=True)

    def inside(x):
        return (x >= edges[0]) & (x <= edges[-1])

    c = xs.Contingency(o, f, edges, edges, dim="time")
    assert int(c.table.sum()) == int((inside(o) & inside(f)).sum())
    accuracy = c.accuracy()
    assert (((accuracy >= 0) & (accuracy <= 1)) | accuracy.isnull()).all()
