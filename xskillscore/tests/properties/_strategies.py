"""Hypothesis strategies for xskillscore property-based tests."""

import hypothesis.extra.numpy as npst
import hypothesis.strategies as st
import numpy as np
import xarray as xr

# Bounded, finite, normal values: the metrics are not designed for overflow or
# for subnormals (whose squares underflow to 0), and the bound keeps floating
# point error small enough for ``assert_allclose``.
FINITE = st.floats(
    min_value=-1e3, max_value=1e3, allow_nan=False, allow_infinity=False, allow_subnormal=False
)

DIMS = ("time", "x")

#: ``dim`` arguments accepted by the deterministic metrics for (time, x) inputs
reduce_dims = st.sampled_from(["time", ["time"], ["time", "x"], None])


def _da(data: np.ndarray, dims=DIMS) -> xr.DataArray:
    coords = {"time": np.arange(data.shape[0])}
    return xr.DataArray(data, dims=dims, coords=coords)


@st.composite
def pairs(draw, min_time: int = 2, max_time: int = 12, max_x: int = 4):
    """Two aligned ``(time, x)`` float DataArrays."""
    shape = (draw(st.integers(min_time, max_time)), draw(st.integers(1, max_x)))
    a = draw(npst.arrays(np.float64, shape, elements=FINITE))
    b = draw(npst.arrays(np.float64, shape, elements=FINITE))
    return _da(a), _da(b)


@st.composite
def nan_masked_series(draw, min_time: int = 4, max_time: int = 12):
    """Two 1D ``time`` series with independent random NaN masks."""
    n = draw(st.integers(min_time, max_time))
    a = draw(npst.arrays(np.float64, n, elements=FINITE))
    b = draw(npst.arrays(np.float64, n, elements=FINITE))
    mask_a = draw(npst.arrays(bool, n))
    mask_b = draw(npst.arrays(bool, n))
    a[mask_a] = np.nan
    b[mask_b] = np.nan
    return _da(a, dims=("time",)), _da(b, dims=("time",))


@st.composite
def ensembles(draw, max_time: int = 8, max_member: int = 6):
    """Observations ``(time,)`` and ensemble forecasts ``(time, member)``."""
    n_time = draw(st.integers(1, max_time))
    n_member = draw(st.integers(1, max_member))
    o = draw(npst.arrays(np.float64, n_time, elements=FINITE))
    f = draw(npst.arrays(np.float64, (n_time, n_member), elements=FINITE))
    return xr.DataArray(o, dims=["time"]), xr.DataArray(f, dims=["time", "member"])


def has_spread(*das: xr.DataArray, dim: str = "time", tol: float = 1e-3) -> bool:
    """True if every series has a standard deviation above ``tol`` along ``dim``."""
    return all(bool((da.std(dim) > tol).all()) for da in das)
