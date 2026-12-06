import numpy as np
import pytest
import xarray as xr
from dask import is_dask_collection

from xskillscore.core.resampling import (
    _gen_idx,
    resample_iterations,
    resample_iterations_idx,
)

resample_iterations_funcs = [resample_iterations, resample_iterations_idx]
ITERATIONS = 2


def assert_dim_coords(a, b):
    """check dim and coord entries and order."""
    # check dim and coord size and entries
    for d in a.dims:
        assert a[d].size == b[d].size, print(a[d], "!=", b[d])
    for c in a.coords:
        assert (a[c] == b[c]).all(), print(a[c], "!=", b[c])
    # check dim and coords entries
    assert set(list(a.dims)) == set(list(b.dims)), print(a.dims, "!=", b.dims)
    assert set(list(a.coords)) == set(list(b.coords)), print(a.coords, "!=", b.coords)


def test_resampling_identical_dim(f_prob):
    """check that resampling functions have the same ordering of dims and coords."""
    da = f_prob
    r1 = resample_iterations(da, iterations=ITERATIONS)
    r2 = resample_iterations_idx(da, iterations=ITERATIONS)
    assert_dim_coords(r1, r2)


def test_resampling_roughly_identical_mean(f_prob):
    """check that resampling functions result in allclose iteration mean."""
    da = f_prob.isel(lon=0, lat=0, drop=True)
    iterations = 1000
    r1 = resample_iterations(da, iterations=iterations, replace=True)
    r2 = resample_iterations_idx(da, iterations=iterations, replace=True)
    xr.testing.assert_allclose(r1.mean("iteration"), r2.mean("iteration"), atol=0.05, rtol=0.05)


@pytest.mark.parametrize("iterations", [1, 2])
@pytest.mark.parametrize("func", resample_iterations_funcs)
def test_resampling_same_dim_coord_order_as_input(func, f_prob, iterations):
    """check whether resampling function maintain dim and coord order and add iteration
    dimension to the end."""
    da = f_prob
    r1 = resample_iterations(da, iterations=iterations)
    # same as without having iteration
    assert_dim_coords(r1.isel(iteration=0, drop=True), da)
    # same as with having iteration added in the end as in expand_dims
    assert_dim_coords(
        r1,
        da.expand_dims("iteration")
        .transpose(..., "iteration")
        .isel(iteration=[0] * iterations)
        .assign_coords(iteration=range(iterations)),
    )


@pytest.mark.skip(reason="fails, dont know why and slow")
@pytest.mark.parametrize("func", resample_iterations_funcs)
def test_resampling_replace_True_larger_std_than_replace_False(f_prob, func):
    """check that resampling functions result in allclose iteration mean."""
    da = f_prob.isel(lon=0, lat=0, member=0, drop=True)
    iterations = 10000
    # I would hope to get the same random seed for both but probably thats unrealistic
    np.random.seed(42)
    rreplace = func(da, dim="time", iterations=iterations, replace=True)
    rnoreplace = func(da, dim="time", iterations=iterations, replace=False)
    assert (rreplace.std("iteration") > rnoreplace.std("iteration")).all(), print(
        rreplace.std("iteration"),
        "\nnot greater\n",
        rnoreplace.std("iteration"),
        "\nbut should\n",
        rreplace.std("iteration") > rnoreplace.std("iteration"),
    )


@pytest.mark.parametrize("replace", [True, False])
def test_gen_idx_replace(f_prob, replace):
    """check whether replace=True creates duplicate idx."""

    def find_duplicate(da, dim="iteration"):
        for i in da[dim]:
            if da.sel({dim: i}).to_index().duplicated().any():
                return True
        return False

    actual = _gen_idx(f_prob, "member", 10, f_prob["member"].size, replace, f_prob["member"])
    if replace:  # find identical values
        assert find_duplicate(actual)
    else:  # find no identicals
        assert not find_duplicate(actual)


def test_resample_iterations_dix_no_squeeze(f_prob):
    """Test _resample_iteration_idx with singular dimension."""
    da = f_prob.expand_dims("test_dim")
    actual = resample_iterations_idx(da, iterations=ITERATIONS)
    other = resample_iterations(da, iterations=ITERATIONS)
    assert "test_dim" in actual.dims
    assert actual.coords.to_dataset().equals(other.coords.to_dataset())


@pytest.mark.parametrize("func", resample_iterations_funcs)
def test_resample_replace_False_once_same_mean(f_prob, func):
    """resample replace=False on one dimension once gets same mean as origin."""
    da = f_prob.isel(lon=0, lat=0, member=0, drop=True)
    once = func(da, dim="time", replace=False, iterations=1).squeeze(drop=True)
    xr.testing.assert_allclose(once.mean("time"), da.mean("time"))


@pytest.mark.parametrize("func", resample_iterations_funcs)
@pytest.mark.parametrize("dim_max", [None, 5])
def test_resample_dim_max(f_prob, func, dim_max):
    """resample dim_max=x returns only x items in dim."""
    da = f_prob.isel(lon=0, lat=0, member=0, drop=True)
    dim = "time"
    actual = func(da, dim=dim, dim_max=dim_max, iterations=ITERATIONS)
    if dim_max:
        assert actual[dim].size == dim_max
    else:
        assert actual[dim].size == da[dim].size


@pytest.mark.parametrize("replace", [True, False])
@pytest.mark.parametrize("chunk", [True, False])
@pytest.mark.parametrize("input", ["Dataset", "multidim Dataset", "DataArray"])
@pytest.mark.parametrize("func", resample_iterations_funcs)
def test_resample_inputs(a_1d, func, input, chunk, replace):
    """Test sign_test with xr inputs and chunked."""
    if "Dataset" in input:
        name = "var"
        a_1d = a_1d.to_dataset(name=name)
        if input == "multidim Dataset":
            a_1d["var2"] = a_1d["var"] * 2
    if chunk:
        a_1d = a_1d.chunk()
    actual = func(a_1d, ITERATIONS, dim="time")
    # check dask collection preserved
    assert is_dask_collection(actual) if chunk else not is_dask_collection(actual)
    # input type preserved
    assert isinstance(a_1d, type(actual))


@pytest.mark.parametrize("func", resample_iterations_funcs)
def test_resample_dim_no_coord(func):
    """resample_iterations doesnt fail when no dim coords"""
    da = xr.DataArray(
        np.random.rand(100, 3, 3),
        coords=[("time", np.arange(100)), ("x", np.arange(3)), ("y", np.arange(3))],
    )
    del da.coords["time"]
    assert "time" not in func(da, 2, dim="time").coords


@pytest.mark.parametrize("func", resample_iterations_funcs)
@pytest.mark.parametrize("iterations", [1, 2])
@pytest.mark.parametrize("as_dataset", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_resample_preserves_input_without_dimension_coordinate(
    func, iterations, as_dataset, chunked
):
    forecast = xr.DataArray(np.arange(12).reshape(4, 3), dims=("time", "site"))
    if as_dataset:
        forecast = forecast.to_dataset(name="forecast")
    if chunked:
        forecast = forecast.chunk({"time": -1, "site": 1})
    original = forecast.copy(deep=True)

    for _ in range(2):
        actual = func(forecast, iterations, dim="time")
        xr.testing.assert_identical(forecast, original)
        assert "time" not in actual.coords
        assert is_dask_collection(actual) == chunked


@pytest.mark.parametrize("site_chunk", [1, 2])
@pytest.mark.parametrize("as_dataset", [False, True])
@pytest.mark.parametrize("replace", [False, True])
def test_resample_iterations_idx_singleton_chunks(site_chunk, as_dataset, replace):
    forecast = xr.DataArray(
        np.arange(30).reshape(3, 5, 2),
        dims=("site", "time", "level"),
        coords={"time": np.arange(5)},
    )
    if as_dataset:
        forecast = forecast.to_dataset(name="forecast")
    np.random.seed(42)
    expected = resample_iterations_idx(forecast, 2, dim="time", replace=replace)
    np.random.seed(42)
    actual = resample_iterations_idx(
        forecast.chunk({"time": -1, "site": site_chunk, "level": 1}),
        2,
        dim="time",
        replace=replace,
    )
    assert is_dask_collection(actual)
    xr.testing.assert_identical(actual.compute(), expected)
