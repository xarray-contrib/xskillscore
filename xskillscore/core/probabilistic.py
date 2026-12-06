from __future__ import annotations

import warnings
from typing import Callable, List, Literal, Optional, Tuple, cast, overload

import numpy as np
import properscoring
import scipy.stats
import xarray as xr

from .contingency import Contingency, _get_category_bounds
from .np_probabilistic import _reliability
from .types import Dim, XArray, XArrayT
from .utils import (
    _add_as_coord,
    _bool_to_int,
    _check_identical_xr_types,
    _fail_if_dim_empty,
    _get_bin_centers,
    _keep_nans_masked,
    _preprocess_dims,
    _stack_input_if_needed,
    _to_dataarray,
    histogram,
)

try:
    from bottleneck import nanrankdata as rankdata
except ImportError:
    from scipy.stats import rankdata

# Remove when `numpy` v1.x support is dropped
try:
    from numpy import trapezoid
except ImportError:
    from numpy import trapz as trapezoid  # ty: ignore[missing-module-member]

__all__ = [
    "brier_score",
    "crps_ensemble",
    "crps_gaussian",
    "crps_quadrature",
    "threshold_brier_score",
    "rank_histogram",
    "discrimination",
    "reliability",
    "rps",
    "roc",
]

FORECAST_PROBABILITY_DIM = "forecast_probability"


def probabilistic_broadcast(
    observations: XArrayT, forecasts: XArrayT, member_dim: str = "member"
) -> Tuple[XArrayT, XArrayT]:
    """Broadcast dimension except for member_dim in forecasts."""
    observations = observations.broadcast_like(forecasts.isel({member_dim: 0}, drop=True))
    forecasts = forecasts.broadcast_like(observations)
    return observations, forecasts


def crps_gaussian(
    observations: XArrayT,
    mu: XArray | float | int,
    sig: XArray | float | int,
    dim: Optional[Dim] = None,
    weights: Optional[XArray] = None,
    keep_attrs: bool = False,
) -> XArrayT:
    """Continuous Ranked Probability Score with a Gaussian distribution.

    Parameters
    ----------
    observations : xarray.Dataset or xarray.DataArray
        The observations or set of observations.
    mu : xarray.Dataset or xarray.DataArray
        The mean of the forecast normal distribution.
    sig : xarray.Dataset or xarray.DataArray
        The standard deviation of the forecast distribution.
    dim : str or list of str, optional
        Dimension over which to compute mean after computing ``crps_gaussian``.
        Defaults to None implying averaging over all dimensions.
    weights : xr.DataArray with dimensions from dim, optional
        Weights for `weighted.mean(dim)`.
        Defaults to None, such that no weighting is applied.
    keep_attrs : bool
        If True, the attributes (attrs) will be copied
        from the first input to the new one.
        If False (default), the new object will
        be returned without attributes.

    Returns
    -------
    xarray.Dataset or xarray.DataArray reduced by dimension dim

    Examples
    --------
    >>> observations = xr.DataArray(
    ...     np.random.normal(size=(3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3))],
    ... )
    >>> forecasts = xr.DataArray(
    ...     np.random.normal(size=(3, 3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3)), ("member", np.arange(3))],
    ... )
    >>> mu = forecasts.mean("member")
    >>> sig = forecasts.std("member")
    >>> xs.crps_gaussian(observations, mu, sig, dim="x")
    <xarray.DataArray (y: 3)> Size: 24B
    array([1.0349773 , 0.36521376, 0.39017126])
    Coordinates:
      * y        (y) int64 24B 0 1 2

    See Also
    --------
    properscoring.crps_gaussian
    """
    xmu = xr.DataArray(mu) if isinstance(mu, (int, float)) else mu
    xsig = xr.DataArray(sig) if isinstance(sig, (int, float)) else sig
    if xmu.sizes != observations.sizes:
        observations, xmu = xr.broadcast(observations, xmu)
    if xsig.sizes != observations.sizes:
        observations, xsig = xr.broadcast(observations, xsig)
    res = xr.apply_ufunc(
        properscoring.crps_gaussian,
        observations,
        xmu,
        xsig,
        input_core_dims=[[], [], []],
        dask="parallelized",
        output_dtypes=[float],
        keep_attrs=keep_attrs,
    )
    if weights is not None:
        return res.weighted(weights).mean(dim, keep_attrs=keep_attrs)
    else:
        return res.mean(dim, keep_attrs=keep_attrs)


def crps_quadrature(
    observations: XArrayT,
    cdf_or_dist: Callable,
    xmin: Optional[float] = None,
    xmax: Optional[float] = None,
    tol: float = 1e-6,
    dim: Optional[Dim] = None,
    weights: Optional[bool] = None,
    keep_attrs: bool = False,
) -> XArrayT:
    """Continuous Ranked Probability Score with numerical integration
    of the normal distribution.

    Parameters
    ----------
    observations : xarray.Dataset or xarray.DataArray
        Observations associated with the forecast distribution ``cdf_or_dist``.
    cdf_or_dist : callable or scipy.stats.distribution
        Function which returns the cumulative density of the forecast
        distribution at value x.
    xmin, xmax, tol: see properscoring.crps_quadrature
    dim : str or list of str, optional
        Dimension over which to compute mean after computing ``crps_quadrature``.
        Defaults to None implying averaging over all dimensions.
    weights : xr.DataArray with dimensions from dim, optional
        Weights for `weighted.mean(dim)`.
        Defaults to None, such that no weighting is applied.
    keep_attrs : bool
        If True, the attributes (attrs) will be copied
        from the first input to the new one.
        If False (default), the new object will
        be returned without attributes.

    Returns
    -------
    xarray.Dataset or xarray.DataArray

    Examples
    --------
    >>> observations = xr.DataArray(
    ...     np.random.normal(size=(3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3))],
    ... )
    >>> from scipy.stats import norm
    >>> xs.crps_quadrature(observations, norm, dim="x")
    <xarray.DataArray (y: 3)> Size: 24B
    array([0.80280921, 0.31818197, 0.32364912])
    Coordinates:
      * y        (y) int64 24B 0 1 2

    See Also
    --------
    properscoring.crps_quadrature
    """
    res = xr.apply_ufunc(
        properscoring.crps_quadrature,
        observations,
        cdf_or_dist,
        xmin,
        xmax,
        tol,
        input_core_dims=[[], [], [], [], []],
        dask="parallelized",
        output_dtypes=[float],
        keep_attrs=keep_attrs,
    )
    if weights is not None:
        return res.weighted(weights).mean(dim, keep_attrs=keep_attrs)
    else:
        return res.mean(dim, keep_attrs=keep_attrs)


def crps_ensemble(
    observations: XArrayT,
    forecasts: XArrayT,
    member_weights: Optional[XArray] = None,
    issorted: bool = False,
    member_dim: str = "member",
    fair: bool = False,
    dim: Optional[Dim] = None,
    weights: Optional[XArray] = None,
    keep_attrs: bool = False,
) -> XArrayT:
    """Continuous Ranked Probability Score with the ensemble distribution.

    .. math::
        CRPS(F, o) = \\frac{1}{M} \\sum_{m=1}^{M} |x_m - o|
                     - \\frac{1}{2 M^{2}} \\sum_{i=1}^{M} \\sum_{j=1}^{M}
                       |x_i - x_j|

    The ensemble estimator above is biased for finite ensemble size ``M`` and
    only converges to the true CRPS as ``M`` goes to infinity. ``fair=True``
    replaces the denominator of the spread term by :math:`M (M-1)`, which
    yields the unbiased, ensemble-size independent "fair" CRPS of Ferro (2014):

    .. math::
        CRPS_{fair}(F, o) = \\frac{1}{M} \\sum_{m=1}^{M} |x_m - o|
                            - \\frac{1}{2 M (M-1)} \\sum_{i=1}^{M}
                              \\sum_{j=1}^{M} |x_i - x_j|

    Parameters
    ----------
    observations : xarray.Dataset or xarray.DataArray
        The observations or set of observations.
    forecasts : xarray.Dataset or xarray.DataArray
        Forecast with required member dimension ``member_dim``.
    member_weights : xarray.Dataset or xarray.DataArray
        If provided, the CRPS is calculated exactly with the assigned
        probability weights to each forecast. Weights should be positive,
        but do not need to be normalized. By default, each forecast is
        weighted equally.
    issorted : bool, optional
        Optimization flag to indicate that the elements of `ensemble` are
        already sorted along `axis`.
    member_dim : str, optional
        Name of ensemble member dimension. By default, 'member'.
    fair: boolean
        Apply ensemble member-size adjustment for unbiased, fair metric;
        see Ferro (2014). Requires at least two members and equally weighted
        members, i.e. ``member_weights=None``. Defaults to False.
    dim : str or list of str, optional
        Dimension over which to compute mean after computing ``crps_ensemble``.
        Defaults to None implying averaging over all dimensions.
    weights : xr.DataArray with dimensions from dim, optional
        Weights for `weighted.mean(dim)`.
        Defaults to None, such that no weighting is applied.
    keep_attrs : bool
        If True, the attributes (attrs) will be copied
        from the first input to the new one.
        If False (default), the new object will
        be returned without attributes.

    Returns
    -------
    xarray.Dataset or xarray.DataArray

    Examples
    --------
    >>> observations = xr.DataArray(
    ...     np.random.normal(size=(3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3))],
    ... )
    >>> forecasts = xr.DataArray(
    ...     np.random.normal(size=(3, 3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3)), ("member", np.arange(3))],
    ... )
    >>> xs.crps_ensemble(observations, forecasts, dim="x")
    <xarray.DataArray (y: 3)> Size: 24B
    array([1.04497153, 0.48997746, 0.47994095])
    Coordinates:
      * y        (y) int64 24B 0 1 2

    >>> xs.crps_ensemble(observations, forecasts, dim="x", fair=True)
    <xarray.DataArray (y: 3)> Size: 24B
    array([0.86487601, 0.26399584, 0.3083712 ])
    Coordinates:
      * y        (y) int64 24B 0 1 2

    See Also
    --------
    properscoring.crps_ensemble

    References
    ----------
    * Ferro, C. A. T. (2014). Fair scores for ensemble forecasts. Quarterly
      Journal of the Royal Meteorological Society, 140(683), 1917–1923.
      doi: 10.1002/qj.2270.
    """
    observations, forecasts = probabilistic_broadcast(
        observations, forecasts, member_dim=member_dim
    )
    if fair:
        if member_weights is not None:
            raise ValueError(
                "fair=True is only defined for equally weighted members, "
                "found member_weights not None."
            )
        if forecasts.sizes[member_dim] < 2:
            raise ValueError(
                f"fair=True requires at least 2 members, found {forecasts.sizes[member_dim]}."
            )
    res = xr.apply_ufunc(
        properscoring.crps_ensemble,
        observations,
        forecasts,
        input_core_dims=[[], [member_dim]],
        kwargs={"axis": -1, "issorted": issorted, "weights": member_weights},
        dask="parallelized",
        output_dtypes=[float],
        keep_attrs=keep_attrs,
    )
    if fair:  # for ensemble member adjustment, see Ferro 2014
        with xr.set_options(keep_attrs=keep_attrs):
            # M counts only non-NaN members, matching properscoring's nan handling
            M = forecasts.notnull().sum(member_dim)
            M = M.where(M > 1)  # fair CRPS is undefined for M < 2
            # cast: ty does not support operators on a TypeVar bound to a union
            skill = abs(cast(XArray, forecasts) - observations).mean(member_dim)
            # spread = skill - res = 1 / (2 * M ** 2) * sum_ij |x_i - x_j|
            # hence: fair = skill - spread * M / (M - 1) = res - spread / (M - 1),
            # which avoids O(M**2) memory. res stays the left operand so that
            # keep_attrs takes the attributes of observations, as for fair=False.
            res = res - (skill - res) / (M - 1)
    if weights is not None:
        return res.weighted(weights).mean(dim, keep_attrs=keep_attrs)
    else:
        return res.mean(dim, keep_attrs=keep_attrs)


def brier_score(
    observations: XArrayT | float,
    forecasts: XArrayT | float,
    member_dim: str = "member",
    fair=False,
    dim: Optional[Dim] = None,
    weights: Optional[xr.DataArray] = None,
    keep_attrs: bool = False,
) -> XArrayT:
    """Calculate Brier score (BS).

    .. math:
        BS(p, k) = (p_1 - k)^{2}

    Parameters
    ----------
    observations : xarray.Dataset or xarray.DataArray
        The observations or set of observations of the event.
        Data should be boolean or logical \
        (True or 1 for event occurance, False or 0 for non-occurance).
    forecasts : xarray.Dataset or xarray.DataArray
        The forecast likelihoods of the event.
        If ``fair==False``, forecasts should be between 0 and 1 without a dimension
        ``member_dim`` or should be boolean (True,False) or binary (0, 1) containing a
        member dimension (probabilities will be internally calculated by
        ``.mean(member_dim))``. If ``fair==True``, forecasts must be boolean
        (True,False) or binary (0, 1) containing dimension ``member_dim``.
    member_dim : str, optional
        Name of ensemble member dimension. By default, 'member'.
    fair: boolean
        Apply ensemble member-size adjustment for unbiased, fair metric;
        see Ferro (2013). Defaults to False.
    dim : str or list of str, optional
        Dimension over which to compute mean after computing ``brier_score``.
        Defaults to None implying averaging over all dimensions.
    weights : xr.DataArray with dimensions from dim, optional
        Weights for `weighted.mean(dim)`.
        Defaults to None, such that no weighting is applied.
    keep_attrs : bool
        If True, the attributes (attrs) will be copied
        from the first input to the new one.
        If False (default), the new object will
        be returned without attributes.

    Returns
    -------
    xarray.Dataset or xarray.DataArray

    Examples
    --------
    >>> observations = xr.DataArray(
    ...     np.random.normal(size=(3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3))],
    ... )
    >>> forecasts = xr.DataArray(
    ...     np.random.normal(size=(3, 3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3)), ("member", np.arange(3))],
    ... )
    >>> xs.brier_score(observations > 0.5, (forecasts > 0.5).mean("member"), dim="y")
    <xarray.DataArray (x: 3)> Size: 24B
    array([0.37037037, 0.14814815, 0.51851852])
    Coordinates:
      * x        (x) int64 24B 0 1 2

    See Also
    --------
    properscoring.brier_score

    References
    ----------
    * Gneiting, Tilmann, and Adrian E Raftery. “Strictly Proper Scoring Rules,
      Prediction, and Estimation.” Journal of the American Statistical
      Association 102, no. 477 (March 1, 2007): 359–78.
      https://doi.org/10/c6758w.
    * Brier, Glenn W. "VERIFICATION OF FORECASTS EXPRESSED IN TERMS OF PROBABILITY."
      Monthly Weather Review, 78(1): 1-3
      https://journals.ametsoc.org/doi/abs/10.1175/1520-0493%281950%29078%3C0001%3AVOFEIT%3E2.0.CO%3B2
    * C. A. T. Ferro. Fair scores for ensemble forecasts. Q.R.J. Meteorol. Soc., 140:
      1917–1923, 2013. doi: 10.1002/qj.2270.
    * https://www-miklip.dkrz.de/about/problems/
    """
    with xr.set_options(keep_attrs=keep_attrs):
        if fair:
            if (
                not isinstance(forecasts, (xr.Dataset, xr.DataArray))
                or member_dim not in forecasts.dims
            ):
                raise ValueError("need forecast with member dim")
            else:
                M = forecasts[member_dim].size
                e = (forecasts == 1).sum(member_dim)
                o = observations
                res = (e / M - o) ** 2 - e * (M - e) / (M**2 * (M - 1))
        else:
            if isinstance(forecasts, (xr.Dataset, xr.DataArray)):
                if member_dim in forecasts.dims:
                    forecasts = forecasts.mean(member_dim)
            res = xr.apply_ufunc(
                properscoring.brier_score,
                observations,
                forecasts,
                input_core_dims=[[], []],
                dask="parallelized",
                output_dtypes=[float],
                keep_attrs=keep_attrs,
            )
        if weights is not None:
            res = res.weighted(weights).mean(dim)
        else:
            res = res.mean(dim)
    # Dataset if any input is a Dataset, else DataArray
    return cast(XArrayT, res)


def threshold_brier_score(
    observations: XArrayT,
    forecasts: XArrayT,
    threshold: float | List[float] | XArray,
    issorted: bool = False,
    member_dim: str = "member",
    dim: Optional[Dim] = None,
    weights: Optional[XArray] = None,
    keep_attrs: bool = False,
) -> XArrayT:
    """Calculate the Brier scores of an ensemble for exceeding given thresholds.

    Parameters
    ----------
    observations : xarray.Dataset or xarray.DataArray
        The observations or set of observations.
    forecasts : xarray.Dataset or xarray.DataArray
        Forecast with required member dimension ``member_dim``.
    threshold : scalar or 1d scalar
        Threshold values at which to calculate exceedence Brier scores.
    issorted : bool, optional
        Optimization flag to indicate that the elements of `ensemble` are
        already sorted along `axis`.
    member_dim : str, optional
        Name of ensemble member dimension. By default, 'member'.
    dim : str or list of str, optional
        Dimension over which to compute mean after computing ``threshold_brier_score``.
        Defaults to None implying averaging over all dimensions.
    weights : xr.DataArray with dimensions from dim, optional
        Weights for `weighted.mean(dim)`. Defaults to None, such that no weighting is
        applied.
    keep_attrs : bool
        If True, the attributes (attrs) will be copied from the first input to the new
        one. If False (default), the new object will be returned without attributes.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        (If ``threshold`` is a scalar, the result will have the same shape as
        observations. Otherwise, it will have an additional final dimension
        corresponding to the threshold levels. Not implemented yet.)

    Examples
    --------
    >>> observations = xr.DataArray(
    ...     np.random.normal(size=(3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3))],
    ... )
    >>> forecasts = xr.DataArray(
    ...     np.random.normal(size=(3, 3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3)), ("member", np.arange(3))],
    ... )
    >>> threshold = [0.2, 0.5, 0.8]
    >>> xs.threshold_brier_score(observations, forecasts, threshold)
    <xarray.DataArray (threshold: 3)> Size: 24B
    array([0.27160494, 0.34567901, 0.18518519])
    Coordinates:
      * threshold  (threshold) float64 24B 0.2 0.5 0.8

    See Also
    --------
    properscoring.threshold_brier_score

    References
    ----------
    Gneiting, T. and Ranjan, R. Comparing density forecasts using threshold-
      and quantile-weighted scoring rules. J. Bus. Econ. Stat. 29, 411-422
      (2011). http://www.stat.washington.edu/research/reports/2008/tr533.pdf
    """
    if isinstance(threshold, list):
        threshold.sort()
        threshold = xr.DataArray(threshold, dims="threshold", coords={"threshold": threshold})

    if isinstance(threshold, (xr.DataArray, xr.Dataset)):
        if "threshold" not in threshold.dims:
            raise ValueError(
                "please provide threshold as xr.DataArray with threshold dim, found",
                f"dim = {threshold.dims}, type = {type(threshold)}",
            )
        input_core_dims = [[], [member_dim], ["threshold"]]
        output_core_dims = [["threshold"]]
    elif isinstance(threshold, (int, float)):
        input_core_dims = [[], [member_dim], []]
        output_core_dims = [[]]
    else:
        raise ValueError(
            "Please provide threshold as list, int, float \
            or xr.object with threshold dimension; found",
            type(threshold),
        )
    res = xr.apply_ufunc(
        properscoring.threshold_brier_score,
        observations,
        forecasts,
        threshold,
        input_core_dims=input_core_dims,
        kwargs={"axis": -1, "issorted": issorted},
        output_core_dims=output_core_dims,
        dask="parallelized",
        output_dtypes=[float],
        keep_attrs=keep_attrs,
    )
    res = res.assign_coords(threshold=threshold)
    if dim is None:  # dont average over threshold dim
        dim = cast(List[str], list(observations.dims))
    if weights is not None:
        return res.weighted(weights).mean(dim, keep_attrs=keep_attrs)
    else:
        return res.mean(dim, keep_attrs=keep_attrs)


def _assign_rps_category_bounds(
    res: XArray, edges: XArray, name: str, bin_dim: str = "category_edge"
) -> XArray:
    """Add category_edge coord to rps return.
    Additionally adds left-most -np.inf category and right-most +np.inf category."""
    if edges[bin_dim].size >= 2:
        res = res.assign_coords(
            {f"{name}_category_edge": ", ".join(_get_category_bounds(edges[bin_dim].values))}
        )
        res[f"{name}_category_edge"] = (
            f"[-np.inf, {edges[bin_dim].isel({bin_dim: 0}).values}), "
            f"{str(res[f'{name}_category_edge'].values)[:-1]}), "
            f"[{edges[bin_dim].isel({bin_dim: -1}).values}, np.inf]"
        )
    return res


def rps(
    observations: XArrayT,
    forecasts: XArrayT,
    category_edges: np.ndarray | XArray | Tuple[XArray, XArray] | None,
    dim: Optional[Dim] = None,
    fair: bool = False,
    weights: Optional[xr.DataArray] = None,
    keep_attrs: bool = False,
    member_dim: str = "member",
    input_distributions: Optional[Literal["c", "p"]] = None,
) -> XArrayT:
    """Calculate Ranked Probability Score.

     .. math::
        RPS = \\sum_{m=1}^{M}[(\\sum_{k=1}^{m} y_k) - (\\sum_{k=1}^{m} o_k)]^{2}

    where ``y`` and ``o`` are forecast and observation probabilities in ``M``
    categories.

     .. note::
        Takes the sum over all categories as in Weigel et al. 2007 and not the mean as
        in https://www.cawcr.gov.au/projects/verification/verif_web_page.html#RPS.
        Therefore RPS has no upper boundary.

    Parameters
    ----------
    observations : xarray.Dataset or xarray.DataArray
        The observations of the event.
        Further requirements are specified based on ``category_edges``.
    forecasts : xarray.Dataset or xarray.DataArray
        The forecast of the event with dimension specified by ``member_dim``.
        Further requirements are specified based on ``category_edges``.
    category_edges : array_like, xr.Dataset, xr.DataArray, None
        If forecasts and observations are probabilistic, use ``category_edges=None``
        and set ``input_distributions``. If forecasts are deterministic and given in
        absolute units, set ``category_edges`` and leave ``input_distributions=None``.

        Edges (left-edge inclusive) of the bins used to calculate the cumulative
        density function (cdf). Note that here the bins have to include the full range
        of observations and forecasts data. Effectively, negative infinity is appended
        to the left side of category_edges, and positive infinity is appended to the
        right side. Thus, N category edges produces N+1 bins. For example, specifying
        category_edges = [0,1] will compute the RPS for bins [-inf, 0), [0, 1) and
        [1, inf), which results in CDF bins [-inf, 0), [-inf, 1) and [-inf, inf).
        Note that the edges are right-edge exclusive. Forecasts, observations and
        category_edge are expected in absolute units or probabilities consistently.
        dtypes are handled accordingly:

        - np.ndarray (1d): will be internally converted and broadcasted to observations.
          Use this if you wish to use the same category edges for all elements of both
          forecasts and observations.

        - xr.Dataset/xr.DataArray: edges of the categories provided
          as dimension ``category_edge`` with optional category labels as
          ``category_edge`` coordinate. Use xr.Dataset/xr.DataArray if edges
          multi-dimensional and vary across dimensions. Use this if your category edges
          vary across dimensions of forecasts and observations, but are the same for
          both.

        - tuple of np.ndarray/xr.Dataset/xr.DataArray: same as above, where the
          first item is taken as ``category_edges`` for observations and the second item
          for ``category_edges`` for forecasts. Use this if your category edges vary
          across dimensions of forecasts and observations, and are different for each.

        - None: expect that observations and forecasts are already cumulative
          distribution functions (``c``) or probability density functions (``p``), as
          specified by the ``input_distributions`` arg. In this case, the inputs
          observations and forecasts must contain a dimension named ``category`` with
          the bin values of the density function.

    dim : str or list of str, optional
        Dimension over which to mean after computing ``rps``. This represents a mean
        over multiple forecasts-observations pairs. Defaults to None implying averaging
        over all dimensions.
    fair: boolean
        Apply ensemble member-size adjustment for unbiased, fair metric; see Ferro
        (2013). If ``fair==True`` and ``category_edges==None``, require forecasts to
        have number of members in coordinates as forecasts[member_dim].
    weights : xr.DataArray with dimensions from dim, optional
        Weights for `weighted.mean(dim)`. Defaults to None, such that no weighting is
        applied.
    keep_attrs : bool
        If True, the attributes (attrs) will be copied from the first input to the new
        one. If False (default), the new object will be returned without attributes.
    member_dim : str, optional
        Name of ensemble member dimension. By default, 'member'.
    input_distributions: str or None
        Indicates whether observations and forecasts are probability distributions by
        ``p`` or cumulative distributions by ``c``.
        Only valid if `category_edges` is None. Defaults: None.

    Returns
    -------
    xarray.Dataset or xarray.DataArray:
        ranked probability score with coords ``forecasts_category_edge`` and
        ``observations_category_edge`` as str


    Examples
    --------
    In the examples below `o` is used for observations and `f` for forecasts.

    >>> o = xr.DataArray(
    ...     np.random.random(size=(3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3))],
    ... )
    >>> f = xr.DataArray(
    ...     np.random.random(size=(3, 3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3)), ("member", np.arange(3))],
    ... )
    >>> category_edges = np.array([0.33, 0.66])
    >>> xs.rps(o, f, category_edges, dim="x")
    <xarray.DataArray (y: 3)> Size: 24B
    array([0.37037037, 0.81481481, 1.        ])
    Coordinates:
      * y                           (y) int64 24B 0 1 2
        observations_category_edge  <U45 180B '[-np.inf, 0.33), [0.33, 0.66), [0....
        forecasts_category_edge     <U45 180B '[-np.inf, 0.33), [0.33, 0.66), [0....

    You can also define multi-dimensional ``category_edges``, e.g. with xr.quantile.
    However, you still need to ensure that ``category_edges`` covers the forecasts
    and observations distributions.

    >>> category_edges = o.quantile(q=[0.33, 0.66]).rename({"quantile": "category_edge"})
    >>> xs.rps(o, f, category_edges, dim="x")
    <xarray.DataArray (y: 3)> Size: 24B
    array([0.37037037, 0.81481481, 0.88888889])
    Coordinates:
      * y                           (y) int64 24B 0 1 2
        observations_category_edge  <U45 180B '[-np.inf, 0.33), [0.33, 0.66), [0....
        forecasts_category_edge     <U45 180B '[-np.inf, 0.33), [0.33, 0.66), [0....

    If you have probabilistic forecasts, i.e. without a ``member`` dimension but
    different ``category`` probabilities, you can also provide probability
    distribution inputs by specifying ``category_edges=None`` and
    ``input_distributions``:

    >>> category_edges = category_edges.rename({"category_edge": "category"})
    >>> categories = ["below normal", "normal", "above_normal"]
    >>> o_p = xr.concat(
    ...     [
    ...         (o < category_edges.isel(category=0)).assign_coords(category=categories[0]),
    ...         (
    ...             (o >= category_edges.isel(category=0)) & (o < category_edges.isel(category=1))
    ...         ).assign_coords(category=categories[1]),
    ...         (o >= category_edges.isel(category=1)).assign_coords(category=categories[2]),
    ...     ],
    ...     "category",
    ... )
    >>> assert (o_p.sum("category") == 1).all()
    >>> f_p = xr.concat(
    ...     [
    ...         (f < category_edges.isel(category=0)).assign_coords(category=categories[0]),
    ...         (
    ...             (f >= category_edges.isel(category=0)) & (f < category_edges.isel(category=1))
    ...         ).assign_coords(category=categories[1]),
    ...         (f >= category_edges.isel(category=1)).assign_coords(category=categories[2]),
    ...     ],
    ...     "category",
    ... ).mean("member")
    >>> assert (f_p.sum("category") == 1).all()
    >>> xs.rps(o_p, f_p, category_edges=None, dim="x", input_distributions="p")
    <xarray.DataArray (y: 3)> Size: 24B
    array([0.37037037, 0.81481481, 0.88888889])
    Coordinates:
      * y        (y) int64 24B 0 1 2

    Providing cumulative distribution inputs yields identical results, where highest
    category equals 1 by default and can be ignored:

    >>> o_c = o < category_edges
    >>> f_c = (f < category_edges).mean("member")
    >>> xs.rps(o_c, f_c, category_edges=None, dim="x", input_distributions="c")
    <xarray.DataArray (y: 3)> Size: 24B
    array([0.37037037, 0.81481481, 0.88888889])
    Coordinates:
      * y        (y) int64 24B 0 1 2

    References
    ----------
    * Weigel, A. P., Liniger, M. A., & Appenzeller, C. (2007). The Discrete Brier and
      Ranked Probability Skill Scores. Monthly Weather Review, 135(1), 118–124.
      doi: 10/b59qz5
    * C. A. T. Ferro. Fair scores for ensemble forecasts. Q.R.J. Meteorol. Soc., 140:
      1917–1923, 2013. doi: 10.1002/qj.2270.
    * https://www-miklip.dkrz.de/about/problems/
    """
    if isinstance(dim, str):
        dim = [dim]
    bin_dim = "category_edge"
    if category_edges is not None:
        if member_dim not in forecasts.dims:
            raise ValueError(
                f"Expect to find {member_dim} in forecasts dimensions, found{forecasts.dims}."
            )
        if fair:
            M = forecasts[member_dim].size
    elif category_edges is None and fair:
        if member_dim in forecasts.coords and member_dim not in forecasts.dims:
            M = forecasts[member_dim].astype("int")
        else:
            raise ValueError(
                "category_edges=None and fair=True only works "
                "if forecast[member_dim] is a number in forecasts.coords."
            )

    forecasts = _bool_to_int(forecasts)

    _check_identical_xr_types(observations, forecasts)

    # different entry point of calculating RPS based on category_edges
    # category_edges tuple of two: use for obs and forecast category_edges separately
    if isinstance(category_edges, (tuple, np.ndarray, xr.DataArray, xr.Dataset)):
        if isinstance(category_edges, tuple):
            assert isinstance(category_edges[0], type(category_edges[1]))
            observations_edges, forecasts_edges = category_edges
        else:  # category_edges only given once, so use for both obs and forecasts
            observations_edges, forecasts_edges = category_edges, category_edges

        if isinstance(observations_edges, np.ndarray):
            # convert category_edges as xr object
            observations_edges = xr.DataArray(
                observations_edges,
                dims="category_edge",
                coords={"category_edge": observations_edges},
            )
            observations_edges = xr.ones_like(observations) * observations_edges

            forecasts_edges = xr.DataArray(
                forecasts_edges,
                dims="category_edge",
                coords={"category_edge": forecasts_edges},
            )
            forecasts_edges = (
                xr.ones_like(
                    forecasts
                    if member_dim not in forecasts.dims
                    else forecasts.isel({member_dim: 0}, drop=True)
                )
                * forecasts_edges
            )

        _check_identical_xr_types(forecasts_edges, forecasts)
        _check_identical_xr_types(observations_edges, forecasts)

        # cumulative probability functions
        # lowest category is [-np.inf, category_edges.isel(category_edge=0)]
        # ignores the right-most edge. The effective right-most edge is np.inf.
        # therefore the CDFs Fc and Oc both reach 1 for the right-most edge.
        # < makes edges right-edge exclusive
        Fc = (forecasts < forecasts_edges).mean(member_dim)
        Oc = (observations < observations_edges).astype("int")

    elif category_edges is None:  # expect inputs as cdfs or pdfs
        if input_distributions not in ["c", "p"]:
            raise ValueError(
                "If forecasts and observations are probabilistic, you use correctly"
                " ``category_edges==None``, but ``input_distributions`` must be"
                " either ``c`` for cumulative or ``p`` for probability"
                f" found ``input_distributions={input_distributions}``"
            )
        category_dim = "category"
        if category_dim not in forecasts.dims:
            raise ValueError(
                f"Expected dimension {category_dim} in cumulative forecasts, found {forecasts.dims}"
            )
        if category_dim not in observations.dims:
            raise ValueError(
                f"Expected dimension {category_dim} in cumulative observations, "
                f"found {observations.dims}"
            )

        if member_dim in forecasts.dims:
            forecasts = forecasts.mean(member_dim)

        forecasts = forecasts.rename({category_dim: bin_dim})
        observations = observations.rename({category_dim: bin_dim})

        if input_distributions == "p":  # convert to cdf
            Fc = forecasts.cumsum(bin_dim)
            Oc = observations.cumsum(bin_dim)
        else:
            Fc = forecasts
            Oc = observations

    else:
        raise ValueError(
            "category_edges must be xr.DataArray, xr.Dataset, tuple of xr.objects, "
            f" None or array-like, found {type(category_edges)}"
        )

    # RPS formulas
    if fair:  # for ensemble member adjustment, see Ferro 2013
        Ec = Fc * M
        res = ((Ec / M - Oc) ** 2 - Ec * (M - Ec) / (M**2 * (M - 1))).sum(bin_dim)
    else:  # normal formula
        res = ((Fc - Oc) ** 2).sum(bin_dim)

    # add category_edge as str into coords
    if category_edges is not None:
        res = _assign_rps_category_bounds(res, observations_edges, "observations")
        # ty does not narrow forecasts_edges, which is an xarray object by now
        res = _assign_rps_category_bounds(
            res,
            forecasts_edges,  # ty: ignore[invalid-argument-type]
            "forecasts",
        )
    if weights is not None:
        res = res.weighted(weights)
    # combine many forecasts-observations pairs
    res = res.mean(dim)

    res = _keep_nans_masked(observations, forecasts, res, dim=dim, member_dim=member_dim)

    if keep_attrs:  # attach by hand
        res.attrs.update(forecasts.attrs)
        res.attrs.update(observations.attrs)
        if isinstance(res, xr.Dataset):
            for v in res.data_vars:
                res[v].attrs.update(forecasts[v].attrs)
                res[v].attrs.update(observations[v].attrs)
    return res


def rank_histogram(
    observations: XArrayT,
    forecasts: XArrayT,
    dim: Optional[Dim] = None,
    member_dim: str = "member",
    random_for_tied: bool = True,
    keep_attrs: bool = True,
) -> XArrayT:
    """Returns the rank histogram (Talagrand diagram) along the specified dimensions.

    Parameters
    ----------
    observations : xarray.Dataset or xarray.DataArray
        The observations or set of observations.
    forecasts : xarray.Dataset or xarray.DataArray
        Forecast with required member dimension ``member_dim``.
    dim : str or list of str, optional
        Dimension(s) over which to compute the histogram of ranks.
        Defaults to None meaning compute over all dimensions
    member_dim : str, optional
        Name of ensemble member dimension. By default, 'member'.
    random_for_tied : bool
        Whether to randomly generate ranks for tied values so that,
        on average, tied values result in a flat histogram - see Hamill 2001
    keep_attrs : bool, optional
        Whether to copy attributes from the first argument to the output.

    Returns
    -------
    rank_histogram : xarray.Dataset or xarray.DataArray
        New object containing the histogram of ranks

    Reference
    ---------
    * Hamill, T. M. (2001). Interpretation of Rank Histograms for Verifying
        Ensemble Forecasts. Monthly Weather Review, 129(3), 550–560.
        doi: 10/dkkvh3

    Examples
    --------
    >>> observations = xr.DataArray(
    ...     np.random.normal(size=(3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3))],
    ... )
    >>> forecasts = xr.DataArray(
    ...     np.random.normal(size=(3, 3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3)), ("member", np.arange(3))],
    ... )
    >>> xs.rank_histogram(observations, forecasts, dim="x")
    <xarray.DataArray 'histogram_rank' (y: 3, rank: 4)> Size: 96B
    array([[0, 0, 1, 2],
           [0, 1, 2, 0],
           [0, 0, 2, 1]])
    Coordinates:
      * y        (y) int64 24B 0 1 2
      * rank     (rank) float64 32B 1.0 2.0 3.0 4.0

    Notes
    -----
    See http://www.cawcr.gov.au/projects/verification/
    """

    def _rank_first(x, y):
        """Concatenates x and y and returns the rank of the
        first element along the last axes"""
        xy = np.concatenate((x[..., np.newaxis], y), axis=-1)
        if random_for_tied:
            ranks_min = scipy.stats.rankdata(xy, axis=-1, method="min")
            ranks_max = scipy.stats.rankdata(xy, axis=-1, method="max")
            ranks = ranks_min + np.int32((ranks_max - ranks_min + 1) * np.random.rand(*xy.shape))
        else:  # no special handling of ties
            ranks = rankdata(xy, axis=-1)
        ranks = ranks[..., 0]  # take obs rank
        return ranks

    if dim is not None:
        if len(dim) == 0:
            raise ValueError(
                "At least one dimension must be supplied to compute rank histogram over"
            )
        if member_dim in dim:
            raise ValueError(f'"{member_dim}" cannot be specified as an input to dim')

    ranks = xr.apply_ufunc(
        _rank_first,
        observations,
        forecasts,
        input_core_dims=[[], [member_dim]],
        dask="parallelized",
        output_dtypes=[int],
        keep_attrs=keep_attrs,
    )

    bin_edges = np.arange(0.5, len(forecasts[member_dim]) + 2)
    hist = histogram(ranks, bins=[bin_edges], bin_names=["rank"], dim=dim, bin_dim_suffix="")
    if keep_attrs:  # attach by hand
        hist.attrs.update(observations.attrs)
        hist.attrs.update(forecasts.attrs)
        if isinstance(hist, xr.Dataset):
            for v in hist.data_vars:
                hist[v].attrs.update(observations[v].attrs)
                hist[v].attrs.update(forecasts[v].attrs)
    return hist


def discrimination(
    observations: XArrayT,
    forecasts: XArrayT,
    dim: Optional[Dim] = None,
    probability_bin_edges: xr.DataArray | np.ndarray = np.linspace(0, 1, 6),
    keep_attrs: bool = False,
) -> XArrayT:
    """Returns the data required to construct the discrimination diagram for an event;
       the histogram of forecasts likelihood when observations indicate an event has
       occurred and has not occurred.

    Parameters
    ----------
    observations : xarray.Dataset or xarray.DataArray
        The observations or set of observations of the event.
        Data should be boolean or logical \
        (True or 1 for event occurance, False or 0 for non-occurance).
    forecasts : xarray.Dataset or xarray.DataArray
        The forecast likelihoods of the event. Data should be between 0 and 1.
    dim : str or list of str, optional
        Dimension(s) over which to compute the histograms
        Defaults to None meaning compute over all dimensions.
    probability_bin_edges : array_like, optional
        Probability bin edges used to compute the histograms. Similar to np.histogram, \
        all but the last (righthand-most) bin include the left edge and exclude the \
        right edge. The last bin includes both edges. Defaults to 6 equally spaced \
        edges between 0 and 1
    keep_attrs : bool, optional
        Whether to copy attributes from the first argument to the output.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        Array with added dimension "event" containing the histograms of
        forecast probabilities when the event was observed and not observed

    Examples
    --------
    >>> observations = xr.DataArray(
    ...     np.random.normal(size=(30, 30)),
    ...     coords=[("x", np.arange(30)), ("y", np.arange(30))],
    ... )
    >>> forecasts = xr.DataArray(
    ...     np.random.normal(size=(30, 30, 10)),
    ...     coords=[
    ...         ("x", np.arange(30)),
    ...         ("y", np.arange(30)),
    ...         ("member", np.arange(10)),
    ...     ],
    ... )
    >>> forecast_event_likelihood = (forecasts > 0).mean("member")
    >>> observed_event = observations > 0
    >>> xs.discrimination(observed_event, forecast_event_likelihood, dim=["x", "y"])
    <xarray.DataArray (event: 2, forecast_probability: 5)> Size: 80B
    array([[0.00437637, 0.15536105, 0.66739606, 0.12472648, 0.04814004],
           [0.00451467, 0.16704289, 0.66365688, 0.1241535 , 0.04063205]])
    Coordinates:
      * event                 (event) bool 2B True False
      * forecast_probability  (forecast_probability) float64 40B 0.1 0.3 0.5 0.7 0.9

    References
    ----------
    http://www.cawcr.gov.au/projects/verification/
    """

    _fail_if_dim_empty(dim)

    hist_event = histogram(
        forecasts.where(observations),
        bins=[probability_bin_edges],
        bin_names=[FORECAST_PROBABILITY_DIM],
        bin_dim_suffix="",
        dim=dim,
    ) / (observations).sum(dim=dim)

    hist_no_event = histogram(
        forecasts.where(np.logical_not(observations)),
        bins=[probability_bin_edges],
        bin_names=[FORECAST_PROBABILITY_DIM],
        bin_dim_suffix="",
        dim=dim,
    ) / (observations == 0).sum(dim=dim)  # same as np.logical_not, typed as xarray

    result = xr.concat([hist_event, hist_no_event], dim="event").assign_coords(
        {"event": [True, False]}
    )
    # Ensure consistent dimension and coordinate order across versions
    result = result.transpose("event", FORECAST_PROBABILITY_DIM, ...)

    # Reconstruct to ensure coordinate order, but preserve Dataset vs DataArray type
    if isinstance(result, xr.DataArray):
        result = xr.DataArray(
            result.data,  # Use .data instead of .values to preserve dask arrays
            dims=result.dims,
            coords={
                "event": result.coords["event"],
                FORECAST_PROBABILITY_DIM: result.coords[FORECAST_PROBABILITY_DIM],
            },
            attrs=observations.attrs if keep_attrs else None,
        )
    elif keep_attrs:
        result.attrs.update(observations.attrs)
        for var in result.data_vars:
            result[var].attrs.update(observations[var].attrs)
    else:
        result.attrs.clear()
        for var in result.data_vars:
            result[var].attrs.clear()
    # DataArray for DataArray inputs, Dataset for Dataset inputs
    return cast(XArrayT, result)


def reliability(
    observations: XArrayT,
    forecasts: XArrayT,
    dim: Optional[Dim] = None,
    probability_bin_edges: xr.DataArray | np.ndarray = np.linspace(0, 1, 6),
    keep_attrs: bool = False,
) -> XArrayT:
    """Returns the data required to construct the reliability diagram for an event;
        the relative frequencies of occurrence of an event
        for a range of forecast probability bins

    Parameters
    ----------
    observations : xarray.Dataset or xarray.DataArray
        The observations or set of observations of the event.
        Data should be boolean or logical \
        (True or 1 for event occurance, False or 0 for non-occurance).
    forecasts : xarray.Dataset or xarray.DataArray
        The forecast likelihoods of the event. Data should be between 0 and 1.
    dim : str or list of str, optional
        Dimension(s) over which to compute the histograms
        Defaults to None meaning compute over all dimensions.
    probability_bin_edges : array_like, optional
        Probability bin edges used to compute the reliability. Similar to np.histogram,
        all but the last (righthand-most) bin include the left edge and exclude the \
        right edge. The last bin includes both edges. Defaults to 6 equally spaced \
        edges between 0 and 1
    keep_attrs : bool, optional
        If True, the attributes (attrs) will be copied from the first input to
        the new one.
        If False (default), the new object will be returned without attributes.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The relative frequency of occurrence for each probability bin

    Examples
    --------
    >>> forecasts = xr.DataArray(
    ...     np.random.normal(size=(3, 3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3)), ("member", np.arange(3))],
    ... )
    >>> observations = xr.DataArray(
    ...     np.random.normal(size=(3, 3)),
    ...     coords=[("x", np.arange(3)), ("y", np.arange(3))],
    ... )
    >>> xs.reliability(observations > 0.1, (forecasts > 0.1).mean("member"), dim="x")
    <xarray.DataArray (y: 3, forecast_probability: 5)> Size: 120B
    array([[nan, 0. , nan, 1. , nan],
           [1. , 0.5, nan, nan, nan],
           [nan, 0. , nan, 0. , nan]])
    Coordinates:
      * y                     (y) int64 24B 0 1 2
      * forecast_probability  (forecast_probability) float64 40B 0.1 0.3 0.5 0.7 0.9
        samples               (y, forecast_probability) float64 120B 0.0 2.0 ... 0.0

    Notes
    -----
    See http://www.cawcr.gov.au/projects/verification/
    """
    _fail_if_dim_empty(dim)

    # Compute over all dims if dim is None
    if dim is None:
        dim = cast(List[str], list(observations.dims))

    dim, _ = _preprocess_dims(dim, observations)
    observations, forecasts, stack_dim, _ = _stack_input_if_needed(
        observations, forecasts, dim, weights=None
    )

    rel, samp = xr.apply_ufunc(
        _reliability,
        observations,
        forecasts,
        probability_bin_edges,
        input_core_dims=[[stack_dim], [stack_dim], []],
        dask="allowed",
        output_core_dims=[[FORECAST_PROBABILITY_DIM], [FORECAST_PROBABILITY_DIM]],
        keep_attrs=keep_attrs,
    )

    # Add probability bin coordinate
    rel = rel.assign_coords({FORECAST_PROBABILITY_DIM: _get_bin_centers(probability_bin_edges)})
    samp = samp.assign_coords({FORECAST_PROBABILITY_DIM: _get_bin_centers(probability_bin_edges)})

    # Move samples to a coordinate
    return _add_as_coord(rel, samp, coordinate_suffix="samples")


def _drop_intermediate(fpr, tpr):
    """Attempt to drop thresholds corresponding to points in between and
    collinear with other points. These are always suboptimal and do not
    appear on a plotted ROC curve (and thus do not affect the AUC).
    Here xr.diff(_, 2) is used as a "second derivative" to tell if there is a
    corner at the point. (...) This keeps all cases where the point should be
    kept, but does not drop more complicated cases like fps = [1, 3, 7],
    # tps = [1, 2, 4]; there is no harm in keeping too many thresholds.
    https://github.com/scikit-learn/scikit-learn/blob/42aff4e2edd8e8887478f6ff1628f27de97be6a3/sklearn/metrics/_ranking.py#L916
    """
    optimal_idxs = xr.concat(
        [
            fpr.isel(probability_bin=0, drop=False).astype("bool"),
            np.logical_or(fpr.diff("probability_bin", 2), tpr.diff("probability_bin", 2)),
            fpr.isel(probability_bin=0, drop=False).astype("bool"),
        ],
        "probability_bin",
    ).compute()
    optimal_idxs["probability_bin"] = np.arange(optimal_idxs.probability_bin.size)
    if isinstance(optimal_idxs, xr.Dataset):
        optimal_idxs = _to_dataarray(optimal_idxs)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        optimal_idxs = optimal_idxs.where(optimal_idxs, drop=True).probability_bin.values
    tpr = tpr.isel(probability_bin=optimal_idxs)
    fpr = fpr.isel(probability_bin=optimal_idxs)
    return fpr, tpr


def _assign_long_name(x, long_name):
    """Assign ``long_name`` to a DataArray or to each data variable of a Dataset,
    and give the ``probability_bin`` coordinate a ``long_name`` if present."""
    x = x.copy()
    if isinstance(x, xr.Dataset):
        for v in x.data_vars:
            x[v].attrs["long_name"] = long_name
    else:
        x.attrs["long_name"] = long_name
    if "probability_bin" in x.coords:
        x["probability_bin"].attrs["long_name"] = "probability bin edge"
    return x


def _auc(fpr, tpr, dim="probability_bin"):
    """Get area under the curve with trapez method."""
    # reverse tpr, fpr to fpr, tpr, see numpy.trapezoid(y, x=None)
    # dask="parallelized": dask arrays do not implement numpy.trapezoid, so
    # dask="allowed" fell back to numpy with a FutureWarning. `dim` is small
    # (probability bins) but split over several chunks after padding in `roc`.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        area = xr.apply_ufunc(
            trapezoid,
            tpr,
            fpr,
            input_core_dims=[[dim], [dim]],
            dask="parallelized",
            output_dtypes=[float],
            dask_gufunc_kwargs={"allow_rechunk": True},
        )
    area = abs(area)
    if (area > 1).any():
        area = area.clip(0, 1)  # allow only values between 0 and 1
    return area


@overload
def roc(
    observations: XArrayT,
    forecasts: XArrayT,
    bin_edges: str | np.ndarray | xr.DataArray = ...,
    dim: Optional[Dim] = ...,
    drop_intermediate: bool = ...,
    *,
    return_results: Literal["all_as_tuple"],
) -> Tuple[XArrayT, XArrayT, XArrayT]: ...


@overload
def roc(
    observations: XArrayT,
    forecasts: XArrayT,
    bin_edges: str | np.ndarray | xr.DataArray = ...,
    dim: Optional[Dim] = ...,
    drop_intermediate: bool = ...,
    return_results: Literal["area", "all_as_metric_dim"] = ...,
) -> XArrayT: ...


def roc(
    observations: XArray,
    forecasts: XArray,
    bin_edges: str | np.ndarray | xr.DataArray = "continuous",
    dim: Optional[Dim] = None,
    drop_intermediate: bool = False,
    return_results: Literal["area", "all_as_tuple", "all_as_metric_dim"] = "area",
) -> XArray | Tuple[XArray, XArray, XArray]:
    """Computes the relative operating characteristic for a range of thresholds.

    Parameters
    ----------
    observations : xarray.Dataset or xarray.DataArray
        Labeled array(s) over which to apply the function.
        If ``bin_edges=='continuous'``, observations are binary.
    forecasts : xarray.Dataset or xarray.DataArray
        Labeled array(s) over which to apply the function.
        If ``bin_edges=='continuous'``, forecasts are probabilities.
    bin_edges : array_like, str, default='continuous'
        Bin edges for categorising observations and forecasts.
        Similar to np.histogram,
        all but the last (righthand-most) bin include the left edge
        and exclude the
        right edge. The last bin includes both edges. ``bin_edges``
        will be sorted in
        ascending order. If ``bin_edges=='continuous'``, calculate
        ``bin_edges`` from
        forecasts, equal to ``sklearn.metrics.roc_curve(f_boolean, o_prob)``.
    dim : str, list
        The dimension(s) over which to compute the contingency table
    drop_intermediate : bool, default=False
        Whether to drop some suboptimal thresholds which would not appear on a plotted
        ROC curve. This is useful in order to create lighter ROC curves.
        Defaults to ``True`` in ``sklearn.metrics.roc_curve``.
    return_results: str, default='area'
        Specify how return is structed:

            - 'area': return only the ``area under curve`` of ROC

            - 'all_as_tuple': return ``true positive rate`` and ``false positive rate``
              at each bin and area under the curve of ROC as tuple

            - 'all_as_metric_dim': return ``true positive rate`` and
              ``false positive rate`` at each bin and ``area under curve`` of ROC
              concatenated into new ``metric`` dimension

    Returns
    -------
    xarray.Dataset or xarray.DataArray :
        reduced by dimensions ``dim``, see ``return_results`` parameter.
        ``true positive rate`` and ``false positive rate`` contain
        ``probability_bin`` dimension with ascending ``bin_edges`` as coordinates.
        Each output carries a ``long_name`` attribute (``"false positive rate"``,
        ``"true positive rate"``, ``"area under curve"``), e.g. for plot labels.

    Examples
    --------
    >>> f = xr.DataArray(np.random.normal(size=(1000)), coords=[("time", np.arange(1000))])
    >>> o = f.copy()
    >>> category_edges = np.linspace(-2, 2, 5)
    >>> xs.roc(o, f, category_edges, dim=["time"])
    <xarray.DataArray 'histogram_observations_forecasts' ()> Size: 8B
    array(1.)
    Attributes:
        long_name:  area under curve

    See also
    --------
    xskillscore.Contingency
    sklearn.metrics.roc_curve

    References
    ----------
    https://www.cawcr.gov.au/projects/verification/
    """

    if dim is None:
        dim = cast(List[str], list(forecasts.dims))
    if isinstance(dim, str):
        dim = [dim]

    continuous = False
    if isinstance(bin_edges, str):
        if bin_edges == "continuous":
            continuous = True
            # check that o binary
            if isinstance(observations, xr.Dataset):
                o_check = _to_dataarray(observations)
            else:
                o_check = observations
            if str(o_check.dtype) != "bool":
                if not ((o_check == 0) | (o_check == 1)).all():
                    raise ValueError(
                        ('Input "observations" must represent logical (True/False) outcomes'),
                        o_check,
                    )

            # works only for 1var
            if isinstance(forecasts, xr.Dataset):
                varlist = list(forecasts.data_vars)
                if len(varlist) == 1:
                    v = varlist[0]
                else:
                    raise ValueError(
                        "Only works for `xr.Dataset` with one variable, found"
                        f"{forecasts.data_vars}. Considering looping over `data_vars`"
                        "or `.to_dataarray()`."
                    )
                f_bin = forecasts[v]
            else:
                f_bin = forecasts
            f_bin = f_bin.stack(ndim=list(forecasts.dims))
            f_bin = f_bin.sortby(-f_bin)
            bin_edges = np.append(f_bin[0] + 1, f_bin)
            bin_edges = np.unique(bin_edges)  # ensure that in ascending order
        else:
            raise ValueError("If bin_edges is str, it can only be continuous.")
    else:
        bin_edges = np.sort(bin_edges)  # ensure that in ascending order

    # loop over each bin_edge and get true positive rate and false positive rate
    # from contingency
    if continuous:
        # observations are binary (0/1); categorise them with a fixed split at 0.5
        # rather than the forecast-derived threshold ``i`` (which may lie outside
        # the [0, 1] range of the observations). See GH #442.
        observation_category_edges = np.array([-np.inf, 0.5, np.inf])
    tpr_list, fpr_list = [], []
    for i in bin_edges:
        dichotomous_category_edges = np.array(
            [-np.inf, i, np.inf]
        )  # "dichotomous" means two-category
        dichotomous_contingency = Contingency(
            observations,
            forecasts,
            observation_category_edges if continuous else dichotomous_category_edges,
            dichotomous_category_edges,
            dim=dim,
        )
        fpr_list.append(dichotomous_contingency.false_alarm_rate())
        tpr_list.append(dichotomous_contingency.hit_rate())
    tpr = xr.concat(tpr_list, "probability_bin").assign_coords(probability_bin=bin_edges)
    fpr = xr.concat(fpr_list, "probability_bin").assign_coords(probability_bin=bin_edges)

    fpr = fpr.fillna(1.0)
    tpr = tpr.fillna(0.0)

    # pad (0,0) and (1,1)
    fpr_pad = xr.concat(
        [
            xr.ones_like(fpr.isel(probability_bin=0, drop=False)),
            fpr,
            xr.zeros_like(fpr.isel(probability_bin=-1, drop=False)),
        ],
        "probability_bin",
    )
    tpr_pad = xr.concat(
        [
            xr.ones_like(tpr.isel(probability_bin=0, drop=False)),
            tpr,
            xr.zeros_like(tpr.isel(probability_bin=-1, drop=False)),
        ],
        "probability_bin",
    )

    if drop_intermediate and fpr.probability_bin.size > 2:
        fpr, tpr = _drop_intermediate(fpr, tpr)
        fpr_pad, tpr_pad = _drop_intermediate(fpr_pad, tpr_pad)

    area = _auc(fpr_pad, tpr_pad)

    if continuous:
        # sklearn returns in reversed order
        fpr = fpr.sortby(-fpr.probability_bin)
        tpr = tpr.sortby(-fpr.probability_bin)

    # mask always nan
    def _keep_masked(new, ori, dim):
        """Keep mask from `ori` deprived of dimensions from `dim` in input `new`."""
        isel_dim = {d: 0 for d in forecasts.dims if d in dim}
        mask = ori.isel(isel_dim, drop=True)
        new_masked = new.where(mask.notnull())
        return new_masked

    fpr = _keep_masked(fpr, forecasts, dim=dim)
    tpr = _keep_masked(tpr, forecasts, dim=dim)
    area = _keep_masked(area, forecasts, dim=dim)

    # assign long_name attrs, e.g. for axis labels when plotting (GH #240)
    fpr = _assign_long_name(fpr, "false positive rate")
    tpr = _assign_long_name(tpr, "true positive rate")
    area = _assign_long_name(area, "area under curve")

    if return_results == "area":
        return area
    elif return_results == "all_as_metric_dim":
        results = xr.concat([fpr, tpr, area], "metric", coords="minimal")
        results["metric"] = [
            "false positive rate",
            "true positive rate",
            "area under curve",
        ]
        results = _assign_long_name(results, "relative operating characteristic")
        return results
    elif return_results == "all_as_tuple":
        return fpr, tpr, area
    else:
        raise NotImplementedError(
            "expect `return_results` from [all_as_tuple, area, all_as_metric_dim], "
            f"found {return_results}"
        )
