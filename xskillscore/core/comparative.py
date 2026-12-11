from __future__ import annotations

import inspect
import warnings
from typing import Callable, Literal, Mapping, Optional, Tuple, cast

import numpy as np
import scipy.stats as st
import xarray as xr

from . import deterministic as dm
from .types import Dim, XArray, XArrayT


def sign_test(
    forecasts1: XArrayT,
    forecasts2: XArrayT,
    observations: Optional[XArrayT] = None,
    time_dim: str = "time",
    dim: Dim = [],
    alpha: float = 0.05,
    metric: Callable | str | None = None,
    orientation: Literal["negative", "positive"] = "negative",
) -> Tuple[XArrayT, XArrayT, XArrayT]:
    """
    Returns the Delsole and Tippett sign test over the given time dimension.

    The sign test can be applied to a wide class of measures of forecast quality,
    including ordered (ranked) categorical data. It is independent of
    distributional assumptions about the forecast errors. This is different than
    alternative measures like correlation and mean square error, which assume that
    the metrics were computed from independent samples. However, skill metrics
    computed over a common period with a common set of observations are not
    independent. For example, different forecasts tend to bust for the same event.
    This procedure is equivalent to testing whether a coin is fair based on the
    frequency of heads. The null hypothesis is that the difference between the
    median scores is zero.

    Parameters
    ----------
    forecasts1 : xarray.Dataset or xarray.DataArray
        forecasts1 to be compared to observations
    forecasts2 : xarray.Dataset or xarray.DataArray
        forecasts2 to be compared to observations
    observations : xarray.Dataset or xarray.DataArray or None
        observation to be compared to both forecasts. Only used if ``metric`` is
        provided, otherwise it is assumed that both forecasts have already been
        compared to observations and this input is ignored. Please
        adjust ``orientation`` accordingly. Defaults to None.
    time_dim : str
        time dimension of dimension over which to compute the random walk.
        This dimension is not reduced, unlike in other xskillscore functions.
        Defaults to ``'time'``.
    dim : str or list of str
        dimensions to apply metric to if ``metric`` is provided. Cannot contain
        ``time_dim``. Ignored if ``metric`` is None. Defaults to [].
    alpha : float
        significance level for random walk.
    metric : callable, str, optional
        metric to compare forecast# with observations if ``metric`` is not None. If
        ``metric`` is None, assume that forecast# have been compared observations
        before using ``sign_test``. Make sure to adjust ``orientation`` if
        ``metric`` is None. Use ``metric=categorical``, if the winning forecast
        should only be rewarded a point if it exactly equals the observations. Also
        allows strings to be convered to ``xskillscore.{metric}``. Defaults to None.
    orientation : str
        One of [``'positive'``, ``'negative'``]. Which skill values correspond to
        better skill? Smaller values (``'negative'``) or larger values
        (``'positive'``)? Defaults to ``'negative'``.
        Ignored if ``metric==categorical``.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        boolean whether ``forecast1`` is significantly different to ``forecast2``.
    xarray.DataArray or xarray.Dataset
        walk values shows how often ``forecast1`` is better ``forecast2``.
    xarray.DataArray or xarray.Dataset
        confidence boundary for a random walk at significance level ``alpha``.

    Examples
    --------
    >>> f1 = xr.DataArray(np.random.normal(size=(30)), coords=[("time", np.arange(30))])
    >>> f2 = f1 + 2
    >>> o = xr.DataArray(np.random.normal(size=(30)), coords=[("time", np.arange(30))])
    >>> significantly_different, walk, confidence = xs.sign_test(
    ...     f1, f2, o, time_dim="time", metric="mae", orientation="negative"
    ... )
    >>> walk.plot()  # doctest: +ELLIPSIS
    [<matplotlib.lines.Line2D object at 0x...>]
    >>> confidence.plot(color="gray")  # doctest: +ELLIPSIS
    [<matplotlib.lines.Line2D object at 0x...>]
    >>> (-1 * confidence).plot(color="gray")  # doctest: +ELLIPSIS
    [<matplotlib.lines.Line2D object at 0x...>]
    >>> walk
    <xarray.DataArray (time: 30)> Size: 240B
    array([ 1,  0,  1,  2,  1,  2,  3,  4,  5,  6,  5,  6,  7,  6,  7,  8,  9,
           10,  9, 10, 11, 12, 13, 12, 11, 12, 13, 14, 15, 14])
    Coordinates:
      * time     (time) int64 240B 0 1 2 3 4 5 6 7 8 ... 21 22 23 24 25 26 27 28 29
    >>> significantly_different
    <xarray.DataArray (time: 30)> Size: 30B
    array([False, False, False, False, False, False, False, False, False,
           False, False, False, False, False, False,  True,  True,  True,
            True,  True,  True,  True,  True,  True,  True,  True,  True,
            True,  True,  True])
    Coordinates:
      * time     (time) int64 240B 0 1 2 3 4 5 6 7 8 ... 21 22 23 24 25 26 27 28 29
        alpha    float64 8B 0.05

    References
    ----------
        * DelSole, T., & Tippett, M. K. (2016). Forecast Comparison Based on Random
          Walks. Monthly Weather Review, 144(2), 615–626. doi: 10/f782pf
    """

    def _categorical_metric(observations, forecasts, dim):
        """Returns True where forecasts exactly equals observations"""
        return observations == forecasts

    if orientation not in ["negative", "positive"]:
        raise ValueError(
            f'`orientation` requires to be either "positive" or"negative"], found {orientation}.'
        )

    if isinstance(dim, str):
        dim = [dim]
    elif dim is None:
        d = set(forecasts1.dims) | set(forecasts2.dims)
        if observations is not None:
            d = d | set(observations.dims)
        dim = list(d)
        dim.remove(time_dim)
    if time_dim in dim:
        raise ValueError("`dim` cannot contain `time_dim`")

    if metric is not None:
        # make sure metric is a callable
        if isinstance(metric, str):
            if metric == "categorical":
                metric = _categorical_metric
                if orientation != "positive":
                    warnings.warn(
                        'Changing to "orientation=positive" \
                            for consistency with "metric=categorical"',
                        UserWarning,
                    )
                orientation = "positive"
            else:
                import xskillscore as xs

                if hasattr(xs, metric):
                    metric = getattr(xs, metric)
                else:
                    raise ValueError(f"xskillscore.{metric} does not exist.")
        elif not callable(metric):
            raise ValueError(
                f'metric needs to be a function/callable, string ["categorical", '
                f"xskillscore.{{{metric}}}] or None, found {type(metric)}"
            )
        if observations is not None:
            # Compare the forecasts and observations using metric
            metric_f1o = metric(observations, forecasts1, dim=dim)
            metric_f2o = metric(observations, forecasts2, dim=dim)
        else:
            raise ValueError("observations must be provided when metric is provided")

    else:  # if metric=None, already evaluated
        if observations is not None:
            warnings.warn(
                "Ignoring provided observations because no metric was provided",
                UserWarning,
            )
        metric_f1o = forecasts1
        metric_f2o = forecasts2

    # Adjust for orientation of metric
    if orientation == "positive":
        if metric == _categorical_metric:
            metric_f1o = ~metric_f1o
            metric_f2o = ~metric_f2o
        else:
            metric_f1o = -metric_f1o
            metric_f2o = -metric_f2o

    walk = (1 * (metric_f1o < metric_f2o) - 1 * (metric_f2o < metric_f1o)).cumsum(time_dim)

    # Estimate 1 - alpha confidence interval -----
    notnan = 1 * (metric_f1o.notnull() & metric_f2o.notnull())
    N = notnan.cumsum(time_dim)
    # z_alpha is the value at which the standardized cumulative Gaussian distributed
    # exceeds alpha
    confidence = st.norm.ppf(1 - alpha / 2) * np.sqrt(N)
    confidence.coords["alpha"] = alpha
    significantly_different = abs(walk) > confidence
    # walk has the type of the metric results, i.e. of the inputs
    return significantly_different, cast(XArrayT, walk), confidence


def halfwidth_ci_test(
    forecasts1: XArray,
    forecasts2: XArray,
    observations: Optional[XArray] = None,
    metric: Optional[str] = None,
    dim: Optional[Dim] = None,
    time_dim: str = "time",
    alpha: float = 0.05,
    **kwargs: Mapping,
) -> Tuple[XArray, XArray, XArray]:
    """
    Returns the Jolliffe and Ebert significance test.

    Tests whether forecasts1 and forecasts2 have different distance from
    observations at significance level alpha.
    https://www.cawcr.gov.au/projects/verification/CIdiff/FAQ-CIdiff.html


    .. note::
        ``alpha`` is the desired significance level and the maximum acceptable risk of
        falsely rejecting the null-hypothesis. The smaller the value of α the greater
        the strength of the test. The confidence level of the test is defined as
        1 - alpha, and often expressed as a percentage. So for example a significance
        level of 0.05, is equivalent to a 95% confidence level.
        Source: NIST/SEMATECH e-Handbook of Statistical Methods.
        https://www.itl.nist.gov/div898/handbook/prc/section1/prc14.htm

    .. note::
        The sign of the returned difference follows the argument convention of the
        selected metric, which is called as ``metric(observations, forecast)``. For
        example, ``me(a, b)`` computes the mean of ``a - b``, so ``metric="me"``
        returns ``me(observations, forecasts2) - me(observations, forecasts1)``.
        This has the opposite sign from a forecast-minus-observation convention.
        The sign does not affect ``significantly_different``, which compares the
        absolute difference with the confidence-interval half-width.

    Parameters
    ----------
    forecasts1 : xarray.Dataset or xarray.DataArray
        first forecast to be compared to the observations.
    forecasts2 : xarray.Dataset or xarray.DataArray
        second forecast to be compared to the observations.
    observations : xarray.Dataset or xarray.DataArray, optional
        Observations to compare with both forecasts. If None, leave ``metric`` unset and
        pass precomputed scores as ``forecasts1`` and ``forecasts2``, retaining ``time_dim``.
        Defaults to None.
    metric : str, optional
        Name of distance metric function to be used for computing the error between
        forecasts and observation. It can be any of the xskillscore distance metric
        function except for ``mape``. Valid metrics are ``me``, ``rmse``, ``mse``,
        ``mae``, ``median_absolute_error`` and ``smape``. Note that if metric is None,
        observations must also be None.
        Defaults to None.
    time_dim : str, optional
        time dimension of dimension over which to compute the temporal correlation.
        Defaults to ``'time'``.
    dim : str or list of str, optional
        dimensions to apply metric function to. Cannot contain ``time_dim``.
        Defaults to None which is then converted to ``[]`` since ``dim=None`` must not
        be passed to metric functions.
    alpha : float, optional
        significance level alpha that forecast1 is different than forecast2.
    **kwargs : dict, optional
        Optional keyword arguments passed directly on to call ``metric``,
        excluding ``dim``.

    Returns
    -------
    xarray.DataArray or xarray.Dataset
        boolean whether the difference in scores
        (score(f2) - score(f1)) are significant.
    xarray.DataArray or xarray.Dataset
        difference in scores (score(f2) - score(f1))
        reduced by ``dim`` and ``time_dim``.
    xarray.DataArray or xarray.Dataset
        half-width of the confidence interval at the significance level ``alpha``.

    Examples
    --------
    >>> f1 = xr.DataArray(np.random.normal(size=(30)), coords=[("time", np.arange(30))])
    >>> f2 = xr.DataArray(np.random.normal(size=(30)), coords=[("time", np.arange(30))])
    >>> o = xr.DataArray(np.random.normal(size=(30)), coords=[("time", np.arange(30))])
    >>> significantly_different, diff, hwci = xs.halfwidth_ci_test(
    ...     f1, f2, o, "mae", time_dim="time", dim=[], alpha=0.05
    ... )
    >>> significantly_different
    <xarray.DataArray ()> Size: 1B
    array(False)
    >>> diff
    <xarray.DataArray ()> Size: 8B
    array(-0.01919449)
    >>> hwci
    <xarray.DataArray ()> Size: 8B
    array(0.38729387)
    >>> # absolute magnitude of difference is smaller than half-width of
    >>> # confidence interval, therefore not significant at level alpha=0.05
    >>> # now comparing against an offset f2, the difference in MAE is significant
    >>> significantly_different, diff, hwci = xs.halfwidth_ci_test(
    ...     f1, f2 + 2.0, o, "mae", time_dim="time", dim=[], alpha=0.05
    ... )
    >>> significantly_different
    <xarray.DataArray ()> Size: 1B
    array(True)

    To use forecast minus observation rather than the built-in mean-error convention,
    pass precomputed errors without specifying ``metric`` or ``observations``.

    >>> obs = xr.DataArray([10.0, 11.0, 12.0, 13.0], dims="time")
    >>> f1 = xr.DataArray([10.0, 12.0, 11.0, 13.0], dims="time")
    >>> f2 = xr.DataArray([12.0, 13.0, 15.0, 14.0], dims="time")
    >>> _, diff, _ = xs.halfwidth_ci_test(f1 - obs, f2 - obs)
    >>> diff.item()
    2.0
    >>> _, diff, _ = xs.halfwidth_ci_test(f1, f2, obs, metric="me")
    >>> diff.item()
    -2.0

    References
    ----------
        * https://www.cawcr.gov.au/projects/verification/CIdiff/FAQ-CIdiff.html
    """
    if isinstance(dim, str):
        dim = [dim]
    elif dim is None:
        dim = []

    if time_dim in dim:
        raise ValueError("`dim` cannot contain `time_dim`")

    msg = f"`alpha` must be between 0 and 1 or `return_p`, found {alpha}."
    if isinstance(alpha, (str, int)) and alpha != "return_p":
        raise ValueError(msg)

    if isinstance(alpha, float) and not (0 < alpha < 1):
        raise ValueError(msg)

    if observations is not None and isinstance(metric, str):
        valid_metrics = [
            "me",
            "rmse",
            "mse",
            "mae",
            "median_absolute_error",
            "smape",
        ]
        if metric not in valid_metrics:
            msg = (
                f"`metric` should be a valid distance metric function, found {metric}."
                " Valid metrics are:\n"
                ", ".join(valid_metrics)
            )
            raise ValueError(msg)

        err_func = getattr(dm, metric)
        if dim is not None and "dim" in kwargs:
            kwargs.pop("dim")

        params = inspect.signature(err_func).parameters
        missing_args = [
            p
            for p, v in params.items()
            if v.default == inspect._empty and p not in kwargs and p not in ["a", "b"]
        ]
        if len(missing_args) > 0:
            msg = f"The following positional arguments for {metric} are missing:\n, ".join(
                missing_args
            )
            raise ValueError(msg)

        # Compare the forecasts and observations using metric
        score_f1o = err_func(observations, forecasts1, dim=dim, **kwargs)
        score_f2o = err_func(observations, forecasts2, dim=dim, **kwargs)
    elif observations is None and metric is None:
        score_f1o = forecasts1
        score_f2o = forecasts2
    else:
        msg = "Both `metric` and `observations` arguments must be either None or valid inputs."
        raise ValueError(msg)

    # require identical time coordinates, as before masking was added, so that
    # mismatched dates raise instead of being silently intersected
    other_dims = (set(score_f1o.dims) | set(score_f2o.dims)) - {time_dim}
    score_f1o, score_f2o = xr.align(
        score_f1o, score_f2o, join="exact", exclude=other_dims, copy=False
    )

    # only use time steps where both scores are valid, so that the means, variances,
    # correlation and sample size are all computed from the same pairs
    notnan = score_f1o.notnull() & score_f2o.notnull()
    score_f1o = score_f1o.where(notnan)
    score_f2o = score_f2o.where(notnan)

    pearson_r_f1f2 = dm.pearson_r(score_f1o, score_f2o, dim=time_dim, skipna=True)

    # diff metric
    diff = score_f2o.mean(time_dim) - score_f1o.mean(time_dim)

    N = (1 * notnan).sum(time_dim)
    # average variances and take square root instead of averaging standard deviations
    std = ((score_f1o.var(time_dim) + score_f2o.var(time_dim)) * 0.5) ** 0.5

    confidence = st.norm.ppf(1.0 - 0.5 * alpha)
    # half width of the confidence interval
    hwci = (2 * (1 - pearson_r_f1f2)) ** 0.5 * confidence * std / N**0.5

    significantly_different = abs(diff) > hwci  # metric difference significant?
    return significantly_different, diff, hwci
