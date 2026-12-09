import numpy as np
import numpy.testing as npt
import pytest
import xarray as xr
from scipy.stats.contingency import association
from sklearn.metrics import confusion_matrix

from xskillscore import Contingency
from xskillscore.core.utils import _to_dataarray

DIMS = (["time"], ["lon"], ["lat"], "time", ["lon", "lat", "time"])
CATEGORY_EDGES = [
    np.array([-np.inf, 0.5, np.inf]),
    np.array([-np.inf, 0.5, 1.5, np.inf]),
]


@pytest.mark.parametrize("type", ["da", "ds", "chunked_da", "chunked_ds"])
@pytest.mark.parametrize("dim", DIMS)
@pytest.mark.parametrize("category_edges", CATEGORY_EDGES)
@pytest.mark.parametrize("keep_attrs", [True, False])
def test_Contingency_table(
    observation_3d_int, forecast_3d_int, category_edges, dim, type, keep_attrs
):
    """Test that contingency table builds successfully"""
    observation_3d_int.attrs = {"source": "observations"}
    if "ds" in type:
        name = "var"
        observation_3d_int = observation_3d_int.to_dataset(name=name)
        forecast_3d_int = forecast_3d_int.to_dataset(name=name)
    if "chunked" in type:
        observation_3d_int = observation_3d_int.chunk()
        forecast_3d_int = forecast_3d_int.chunk()
    cont_table = Contingency(
        observation_3d_int,
        forecast_3d_int,
        category_edges,
        category_edges,
        dim=dim,
        keep_attrs=keep_attrs,
    )
    assert cont_table
    actual = cont_table.table["var"] if "ds" in type else cont_table.table
    expected = observation_3d_int["var"] if "ds" in type else observation_3d_int
    if keep_attrs:
        assert actual.attrs == expected.attrs
    else:
        assert actual.attrs == {}


@pytest.mark.parametrize("category_edges", CATEGORY_EDGES)
def test_Contingency_table_values(observation_3d_int, forecast_3d_int, category_edges):
    """Test contingency table values against sklearn.metrics.confusion_matrix
    for 1D data"""

    def logical(ds, edges):
        """Convert input xarray DataArray or Dataset to integers corresponding
        to which bin the data falls in.
        In first bin -> 0; in second bin -> 1; in third bin -> 2; etc
        """
        ds_out = 0 * ds.copy()
        for i in range(1, len(edges) - 1):
            ds_out += i * ((ds > edges[i]) & (ds <= edges[i + 1]))
        return ds_out

    cont_table = Contingency(
        observation_3d_int, forecast_3d_int, category_edges, category_edges, dim="time"
    )
    for lon in forecast_3d_int.lon:
        for lat in forecast_3d_int.lat:
            observation_1d = logical(observation_3d_int.sel(lon=lon, lat=lat), category_edges)
            forecast_1d = logical(forecast_3d_int.sel(lon=lon, lat=lat), category_edges)
            sklearn_cont_table_1d = confusion_matrix(
                observation_1d, forecast_1d, labels=range(len(category_edges) - 1)
            )
            xs_cont_table_1d = (
                cont_table.table.sel(lon=lon, lat=lat)
                .transpose("observations_category", "forecasts_category")
                .values
            )
            npt.assert_allclose(sklearn_cont_table_1d, xs_cont_table_1d)


@pytest.mark.parametrize(
    "method, expected",
    [
        ("hits", 2),
        ("misses", 2),
        ("false_alarms", 1),
        ("correct_negatives", 2),
        ("bias_score", 3 / 4),
        ("hit_rate", 1 / 2),
        ("false_alarm_ratio", 1 / 3),
        ("false_alarm_rate", 1 / 3),
        ("success_ratio", 2 / 3),
        ("threat_score", 2 / 5),
        ("equit_threat_score", (2 - 12 / 7) / (5 - 12 / 7)),
        ("odds_ratio", 2),
        ("odds_ratio_skill_score", 1 / 3),
        ("accuracy", 4 / 7),
        ("heidke_score", (4 - 24 / 7) / (7 - 24 / 7)),
        ("peirce_score", 1 / 2 - 1 / 3),
        ("gerrity_score", (2 * (3 / 4) + 1 * -1 + 2 * -1 + 2 * (4 / 3)) / 7),
    ],
)
def test_dichotomous_scores(dichotomous_Contingency_1d, method, expected):
    """Test score for simple 2x2 contingency table against hand-computed values
    Scores are for H/TP: 2, M/FN: 2, FA/FP: 1, CN/TN: 2
    """
    xs_score = getattr(dichotomous_Contingency_1d, method)().item()
    npt.assert_almost_equal(xs_score, expected)


def test_cramers_v_matches_scipy(dichotomous_Contingency_1d):
    """Test Cramer's V against scipy.stats.contingency.association."""
    table = dichotomous_Contingency_1d.table.transpose(
        "observations_category", "forecasts_category"
    )

    actual = dichotomous_Contingency_1d.cramers_v().item()

    npt.assert_allclose(actual, association(table.values, method="cramer"))


def test_cramers_v_dataset_and_dask(observation_3d_int, forecast_3d_int):
    """Test that Cramer's V preserves non-reduced dimensions and laziness."""
    category_edges = np.array([-np.inf, 2.5, 5.5, np.inf])
    contingency = Contingency(
        observation_3d_int.to_dataset(name="var").chunk(),
        forecast_3d_int.to_dataset(name="var").chunk(),
        category_edges,
        category_edges,
        dim="time",
    )

    result = contingency.cramers_v()

    assert result["var"].dims == ("lat", "lon")
    assert result["var"].chunks is not None
    assert _to_dataarray((result >= 0) & (result <= 1)).all().compute().item()


def test_cramers_v_ignores_empty_categories():
    """Test that declared but empty categories do not change Cramér's V."""
    observations = xr.DataArray([0, 0, 0, 1, 1, 1], dims="x")
    forecasts = xr.DataArray([0, 0, 1, 0, 1, 1], dims="x")
    category_edges = np.array([-0.5, 0.5, 1.5, 2.5])
    contingency = Contingency(
        observations,
        forecasts,
        category_edges,
        category_edges,
        dim="x",
    )

    actual = contingency.cramers_v().item()
    expected = association(np.array([[2, 1], [1, 2]]), method="cramer")

    npt.assert_allclose(actual, expected)


def test_cramers_v_requires_two_categories():
    """Test that Cramer's V rejects a table with only one category."""
    values = np.arange(4)
    category_edges = np.array([-0.5, 3.5])
    contingency = Contingency(
        xr.DataArray(values, dims="x"),
        xr.DataArray(values, dims="x"),
        category_edges,
        category_edges,
        dim="x",
    )

    with pytest.raises(ValueError, match="at least two observation and forecast categories"):
        contingency.cramers_v()


@pytest.mark.parametrize("dataset", [False, True])
@pytest.mark.parametrize("chunked", [False, True])
def test_cell_area_weighted_contingency(dataset, chunked):
    obs = xr.DataArray([[0, 0, 1], [1, 1, 0]], dims=("time", "cell"))
    fcst = xr.DataArray([[0, 1, 1], [0, 1, 1]], dims=obs.dims)
    weights = xr.DataArray([0.5, 0.0, 2.0], dims="cell")
    edges = np.array([-0.5, 0.5, 1.5])
    if dataset:
        obs = xr.Dataset({"a": obs, "b": 1 - obs})
        fcst = xr.Dataset({"a": fcst, "b": 1 - fcst})
    if chunked:
        obs, fcst = obs.chunk({"cell": 1}), fcst.chunk({"cell": 1})
        weights = weights.chunk({"cell": 1})

    scores = Contingency(obs, fcst, edges, edges, "cell", weights=weights)
    table = scores.table
    if chunked:
        assert table.chunks
    expected = [[[0.5, 0], [0, 2]], [[0, 2], [0.5, 0]]]
    npt.assert_allclose((table["a"] if dataset else table).values, expected)
    if dataset:
        npt.assert_allclose(table["b"].values, np.asarray(expected)[:, ::-1, ::-1])
    accuracy = scores.accuracy()
    if isinstance(accuracy, xr.Dataset):
        accuracy = accuracy["a"]
    npt.assert_allclose(accuracy.values, [1, 0])
