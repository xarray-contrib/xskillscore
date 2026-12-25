=================
Changelog History
=================


.. _whats-new.unreleased:

xskillscore vNext (unreleased)
------------------------------

Breaking Changes
~~~~~~~~~~~~~~~~
- Dropped support for Python 3.9 and 3.10. The minimum supported version is now
  Python 3.11, following xarray's support window (3.11 to 3.14). (:issue:`468`)
  `Aaron Spring`_

Features
~~~~~~~~
- Unweighted :py:func:`~xskillscore.rmse` can now reduce dimensions split across Dask
  chunks. (:issue:`207`, :issue:`315`) `Boulea7`_
- Add sample weights to :py:class:`xskillscore.Contingency` for area-weighted categorical
  forecast verification. (:issue:`411`, :pr:`487`) `bingdongni`_
- Added :py:meth:`xskillscore.Contingency.cramers_v` for measuring association
  between categorical observations and forecasts. (:pr:`459`) `Kkkakania`_
- Added ``fair`` keyword to :py:func:`~xskillscore.crps_ensemble` implementing the
  ensemble-size adjusted, unbiased CRPS of Ferro (2014), matching the ``fair``
  keyword of :py:func:`~xskillscore.rps` and :py:func:`~xskillscore.brier_score`.
  (:issue:`461`, :pr:`462`) `Aaron Spring`_
- Added :py:func:`~xskillscore.crmse`, the centered root mean squared error
  (RMSE of the anomalies about each input's mean, Taylor 2001), supporting
  ``dim``, ``weights``, ``skipna`` and ``keep_attrs`` like the other distance
  metrics. (:issue:`284`, :pr:`480`) `Abderrahmane El Aoudi`_
- :py:func:`~xskillscore.roc` outputs now carry ``long_name`` attributes
  (``"false positive rate"``, ``"true positive rate"``, ``"area under curve"``, and
  ``"probability bin edge"`` on the ``probability_bin`` coordinate), giving proper
  axis labels when plotting. (:issue:`240`, :pr:`479`) `Abderrahmane El Aoudi`_

Bug Fixes
~~~~~~~~~
- Fixed :py:func:`~xskillscore.smape` to count matching zero values as zero error.
  (:issue:`232`) `Aryan R. Ganjoo`_
- Fixed :py:func:`~xskillscore.spearman_r` and its p-values returning ``NaN``
  with ``skipna=True`` when bottleneck is not installed. The scipy ``rankdata``
  fallback now ranks the finite values, matching ``bottleneck.nanrankdata``.
  (:issue:`513`) `Ahmed Elashazlly`_
- Fixed weighted deterministic metrics rejecting valid weights when an unreduced
  dimension name is a substring of the reduction dimension, such as ``t`` and
  ``time``. (:pr:`488`)
- Fixed :py:func:`~xskillscore.resample_iterations_idx` adding a coordinate to its
  input in place when the resampled dimension has no coordinate.
- Fixed :py:func:`~xskillscore.resample_iterations_idx` failing during computation
  when an unreduced dimension has Dask chunks of length one.
- Fixed :py:func:`~xskillscore.roc` with ``bin_edges="continuous"`` returning
  incorrect areas (down to ``0.0`` instead of ``1.0``) when forecast values fall
  outside the ``[0, 1]`` range of the binary observations. Observations are now
  categorised with a fixed split rather than the forecast-derived threshold, so
  results match ``sklearn.metrics.roc_auc_score``. (:issue:`442`, :pr:`450`) `Aaron Spring`_
- Fixed :py:func:`~xskillscore.halfwidth_ci_test` returning a ``NaN`` half-width
  and no significant difference when either score is missing at some time steps.
  The score means, variances and correlation now use only time steps where both
  scores are valid, consistent with the sample size. Time coordinates must still
  match exactly. (:issue:`495`, :issue:`508`, :pr:`496`) `pranjalbhatia710`_ and
  `CAOShurong`_
- Fixed :py:func:`~xskillscore.pearson_r`, :py:func:`~xskillscore.pearson_r_p_value`,
  :py:func:`~xskillscore.r2` and :py:func:`~xskillscore.linslope` for inputs that are
  constant along ``dim``. Rounding noise (~1e-14) in the mean of a constant series made
  ``pearson_r`` return ``±1`` with a p-value of ``0`` on numpy arrays but ``NaN`` on dask
  arrays, and ``r2`` return values like ``-4e31``. Anomalies of constant series are now
  exactly zero, so ``pearson_r`` and ``linslope`` (constant ``a``) return ``NaN`` and ``r2``
  with constant ``a`` returns ``-inf`` (or ``NaN`` for a perfect forecast), as
  ``sklearn.metrics.r2_score(..., force_finite=False)``. Found with the new
  property-based tests. `Aaron Spring`_

Documentation
~~~~~~~~~~~~~
- Made the documentation discoverable and parseable by LLMs and coding agents by
  generating ``llms.txt``, ``llms-full.txt`` and per-page markdown during the docs
  build (via ``sphinx-llm``) and adding documentation breadcrumbs to the package
  ``__init__``. (:pr:`451`) `Aaron Spring`_
- Added a `Context7 <https://context7.com/xarray-contrib/xskillscore>`_ documentation
  badge to the README and docs landing page. (:pr:`451`) `Aaron Spring`_
- Added rules for AI-assisted contributions (shared with ``climpred``) to
  ``AGENTS.md``, ``CONTRIBUTING.md`` and the contribution guide, a pull request
  template that asks for a human-written gist and the prompt, and a workflow that
  closes pull requests from non-maintainers that link no issue. (:pr:`504`) `Aaron Spring`_

Internal Changes
~~~~~~~~~~~~~~~~
- The ``require-linked-issue.yml`` comment links the contribution guide and asks to
  open pull requests as draft first, until all checks pass locally. First-time
  contributors who link an issue get a welcome comment with the same request. The pull
  request template asks for a short before/after code example. `Aaron Spring`_
- Replaced ``mypy`` with ``ty`` for type checking in pre-commit and CI, and fixed its
  diagnostics. Metrics are now typed to return the type of their inputs.
  (:pr:`497`) `Aaron Spring`_
- Fixed the Read the Docs build, which had been failing since Sphinx 9 was released:
  ``sphinx-autosummary-accessors`` (2025.3.1, latest) calls
  ``Autosummary.create_documenter``, removed in Sphinx 9, so importing it in
  ``docs/source/conf.py`` aborted the build. Pinned ``sphinx <9`` in ``ci/doc.yml``,
  ``ci/dev.yml``, ``ci/docs_notebooks.yml`` and the ``complete`` extra until the
  extension supports Sphinx 9. (:pr:`467`) `Aaron Spring`_
- Bumped GitHub Actions to versions running on Node.js 24 (``actions/checkout@v5``,
  ``actions/setup-python@v6``, ``actions/upload-artifact@v6``,
  ``actions/download-artifact@v7``, ``actions/github-script@v8``,
  ``mamba-org/setup-micromamba@v3``) to silence Node.js 20 deprecation warnings.
  `Aaron Spring`_
- Fixed the weekly upstream-dev CI, which failed while solving its environment
  because ``ci/dev.yml`` listed ``build``; the conda-forge package is
  ``python-build``. The job now runs on Python 3.13 (xarray main requires
  Python >= 3.12), ``ci/install-upstream-wheels.sh`` only uninstalls packages
  present in the environment (``conda uninstall`` removed nothing when one was
  missing) and fails on the first error, and xhistogram stays on its conda-forge
  release because its git main does not build on Python >= 3.12. `Aaron Spring`_
- Run the ``xskillscore testing`` and ``xskillscore installs`` workflows on pushes
  to ``main``, not only on pull requests. `Aaron Spring`_
- Replaced the deprecated ``Dataset.to_array`` with ``Dataset.to_dataarray``,
  falling back to ``to_array`` on xarray older than 2023.12. `Aaron Spring`_
- Removed ``uv.lock``, committed in :pr:`451` but used by neither CI nor the docs
  build, which install from ``ci/*.yml``. All open Dependabot alerts came from
  outdated transitive pins in it. `Aaron Spring`_
- :py:func:`~xskillscore.roc` computes the area with ``dask="parallelized"``, so
  dask inputs no longer fall back to ``numpy.trapezoid`` with a dask
  ``FutureWarning`` ("may stop working in a future release"). `Aaron Spring`_
- The scheduled upstream-dev CI now opens or updates its "Nightly upstream-dev CI
  failed" issue on every failure, including failures before pytest runs
  (environment solve, upstream installs), which were previously unreported. The
  ``report`` job uses ``xarray-contrib/issue-from-pytest-log`` with a
  ``pytest-reportlog`` log, replacing a download of xarray's ``parse_logs.py``,
  which no longer exists. `Aaron Spring`_
- Added property-based tests with `Hypothesis <https://hypothesis.readthedocs.io>`_ in
  ``xskillscore/tests/properties`` (metric identities, numpy/dask/accessor/weights/skipna
  consistency, agreement with scipy and scikit-learn). They run with 50 examples per test
  in the regular test suite; ``--hypothesis-profile=slow`` runs 1000 per test locally.
  ``hypothesis`` is a new test dependency. `Aaron Spring`_


xskillscore v0.0.29 (2026-02-18)
--------------------------------

Internal Changes
~~~~~~~~~~~~~~~~
- Lifted `numpy<2.4` dependency constraint and bumped minimum to `numpy>=1.25`.
  (:pr:`444`) `Aaron Spring`_


xskillscore v0.0.28 (2026-01-19)
--------------------------------

Bug Fixes
~~~~~~~~~
- Fixed a bug introduced in v0.0.27 where `numpy` v1.x support was broken for some
  algorithms. (:pr:`431`) `Trevor James Smith`_.
- Removed all `numpy.atleast_1d()` calls that were causing numerical differences in
  p-value calculations with `numpy` v2.x and fixed several doctest expected outputs.
  (:pr:`440`) `Aaron Spring`_.

Internal Changes
~~~~~~~~~~~~~~~~
- Pinned `numpy` below v2.4 due to breaking API changes. (:pr:`441`) `Trevor James Smith`_
- Adjusted tests to adapt to new `xarray` attributes preservation
  behaviour. (:pr:`441`) `Trevor James Smith`_
- Updated pre-commit configuration. (:pr:`434`)

xskillscore v0.0.27 (2025-07-14)
--------------------------------

Bug Fixes
~~~~~~~~~
- Updated and corrected the build configurations in the GitHub workflows so that the correct
  Python is used when running automated build tests. (:pr:`426`) `Trevor James Smith`_

Internal Changes
~~~~~~~~~~~~~~~~
- Adapted code base for modern `numpy` and `xarray`. (:pr:`426`) `Trevor James Smith`_
- Removed :py:func:`xskillscore.core.utils.suppress_warnings` in lieu of
  :py:func:`warnings.filterwarnings`. (:pr:`426`) `Trevor James Smith`_
- The minimum supported versions for several dependencies have been
  updated. (:pr:`426`) `Trevor James Smith`_
- `xskillscore` now uses `setuptools-scm` to automatically determine the
  version number. (:pr:`427`) `Trevor James Smith`_
- Updated GitHub Actions and `pre-commit` hook versions to more modern versions.
  (:pr:`428`) `Trevor James Smith`_
- Release documentation steps have been updated to to refer to the new
  `setuptools-scm`-based approach. (:pr:`428`) `Trevor James Smith`_
- The test suite now refers to the `xarray.testing` submodule for basic testing helpers.
  (:pr:`422`) `weipeng1999`_


xskillscore v0.0.26 (2024-03-10)
--------------------------------

Internal Changes
~~~~~~~~~~~~~~~~
- Fix build `Ray Bell`_.

xskillscore v0.0.25 (2024-03-10)
--------------------------------

Bug Fixes
~~~~~~~~~
- :py:func:`~xskillscore.rank_histogram` ``random_for_tied=True`` handles tied ranks
  correctly by default. ``random_for_tied=False`` ignores this and retains previous
  behaviour. (:issue:`335`, :pr:`364`) `Aaron Spring`_.
- Allow singleton dimension in :py:func:`~xskillscore.resample_iterations_idx` as
  this is allowed in :py:func:`~xskillscore.resample_iterations` also.
  (:issue:`375`, :pr:`376`) `Aaron Spring`_.

Internal Changes
~~~~~~~~~~~~~~~~
- Reduce dependencies (:issue:`359`, :pr:`363`) `Aaron Spring`_.
- Implement ``typing`` for all ``xs.{calls}``.
  (:issue:`317`, :pr:`366`) `Aaron Spring`_.
- Refactor masking ``NaN`` in :py:func:`~xskillscore.rps`.
  (:pr:`397`) `Aaron Spring`_.
- Use to ``pyproject.toml`` and use ``ruff`` for linting `Ray Bell`_.

xskillscore v0.0.24 (2021-10-08)
--------------------------------

Documentation
~~~~~~~~~~~~~
- Replaced Boston house data in ``tabular.ipynb`` (:pr:`352`) `Ray Bell`_.


xskillscore v0.0.23 (2021-08-09)
--------------------------------

Features
~~~~~~~~
- :py:func:`~xskillscore.multipletests` controlling the false discovery rate for
  multiple hypothesis tests. (:issue:`365`, :pr:`370`) `Aaron Spring`_.

Bug Fixes
~~~~~~~~~
- :py:func:`~xskillscore.crps_ensemble` broadcasts
  (:issue:`345`, :pr:`346`) `Aaron Spring`_.

Internal Changes
~~~~~~~~~~~~~~~~
- :py:func:`~xskillscore.resampling.resample_iterations_idx` do not break when ``dim`` is
  not coordinate. (:issue:`303`, :pr:`339`) `Aaron Spring`_.
- Allow ``float`` or ``integer`` forecasts in :py:func:`~xskillscore.brier_score`
  (:issue:`285`, :pr:`341`) `Aaron Spring`_.


xskillscore v0.0.22 (2021-06-29)
--------------------------------

Internal Changes
~~~~~~~~~~~~~~~~
- Created ``np_probabilistic.py`` (:pr:`333`) `Ray Bell`_.
- Require ``xhistogram>=0.3.0`` (:pr:`337`).


xskillscore v0.0.21 (2021-06-13)
--------------------------------

- Allow ``float`` or ``integer`` forecasts in :py:func:`~xskillscore.brier_score`
  (:issue:`285`, :pr:`342`) `Aaron Spring`_

Internal Changes
~~~~~~~~~~~~~~~~
- Added mypy to linting (:pr:`320`) `Zachary Blackwood`_.

Documentation
~~~~~~~~~~~~~
- Added more info in ``quick-start.ipynb`` (:pr:`316`) `Ray Bell`_.
- Created ``tabular-data.ipynb`` (:pr:`330`) `Ray Bell`_.

Breaking changes
~~~~~~~~~~~~~~~~
- Renamed `mae_test` to `halfwidth_ci_test` to make this comparative metric
  generic. Now, it accepts any of the distance metrics functions except for
  `mape`. The new function has an additional argument called `metric` which is a
  string and name of the target distance metric. (:pr:`319`) `Taher Chegini`_.


xskillscore v0.0.20 (2021-05-08)
--------------------------------

Features
~~~~~~~~
- Specify category distribution type with ``input_distributions`` in
  :py:func:`~xskillscore.rps` if ``category_edges==None`` that forecasts and
  observations are probability distributions ``p`` or cumulative
  distributionss ``c``. See :py:func:`~xskillscore.rps` docstrings and doctests for
  examples. (:pr:`300`) `Aaron Spring`_
- Added slope of linear fit :py:func:`~xskillscore.linslope`. (:pr:`307`) `Ray Bell`_

Internal Changes
~~~~~~~~~~~~~~~~
- Use ``pytest-xdist`` and ``matplotlib-base`` in environments to speed up CI.
  (:pr:`283`) `Aaron Spring`_
- :py:func:`~xskillscore.rps` does not break from masking NaNs anymore.
  :py:func:`~xskillscore.rps` expilicty checks for ``bin_dim`` if
  ``category_edges==None``. (:pr:`287`) `Aaron Spring`_
- Add doctest on the docstring examples. (:pr:`302`) `Ray Bell`_
- Removed a call to compute weights in testing. (:pr:`306`) `Ray Bell`_
- Use built in ``xarray`` clip method. (:pr:`309`) `Ray Bell`_


xskillscore v0.0.19 (2021-03-12)
--------------------------------

Features
~~~~~~~~
- Added mean error
  :py:func:`~xskillscore.me`. (:issue:`202`, :pr:`200`)
  `Andrew Huang`_
- :py:func:`~xskillscore.brier_score` and :py:func:`~xskillscore.rps` now contain
  keyword ``fair`` to account for ensemble-size adjustments, but defaults to ``False``.
  :py:func:`~xskillscore.brier_score` also accepts binary or boolean forecasts when a
  ``member_dim`` dimension is present. (:issue:`162`, :pr:`211`) `Aaron Spring`_
- Added MAE significance test :py:func:`~xskillscore.mae_test` from Jolliffe and Ebert
  https://www.cawcr.gov.au/projects/verification/CIdiff/FAQ-CIdiff.html
  (:issue:`192`, :pr:`209`) `Aaron Spring`_
- :py:func:`~xskillscore.resampling.resample_iterations` and faster
  :py:func:`~xskillscore.resampling.resample_iterations_idx` for resampling with and
  without replacement. (:issue:`215`, :pr:`225`) `Aaron Spring`_
- Added receiver operating characteristic (ROC) :py:func:`~xskillscore.roc`.
  (:issue:`114`, :issue:`256`, :pr:`236`, :pr:`259`) `Aaron Spring`_
- Added many options for ``category_edges`` in :py:func:`~xskillscore.rps`, which
  allows multi-dimensional edges. :py:func:`~xskillscore.rps` now
  requires dimension ``member_dim`` in forecasts. (:issue:`275`, :pr:`277`)
  `Aaron Spring`_

Breaking changes
~~~~~~~~~~~~~~~~
- Aligned output of :py:func:`~xskillscore.sign_test` with
  :py:func:`~xskillscore.mae_test`. Now tests from comparative.py return more than
  one object including a boolean indicating ``signficance`` based on ``alpha``.
  (:pr:`209`) `Aaron Spring`_
- Drop support for python 3.6. (:issue:`237`, :pr:`276`) `Ray Bell`_

Bug Fixes
~~~~~~~~~
- :py:func:`~xskillscore.sign_test` now works for ``xr.Dataset`` inputs.
  (:issue:`198`, :pr:`199`) `Aaron Spring`_
- :py:func:`~xskillscore.threshold_brier_score` does not average over thresholds when
  ``dim==None``. Now also carries ``threshold`` as coordinate.
  (:issue:`255`, :pr:`211`) `Aaron Spring`_
- Passing weights no longer triggers eager computation.
  (:issue:`218`, :pr:`224`). `Andrew Huang`_
- :py:func:`~xskillscore.rps` not restricted to ``[0, 1]``.
  (:issue:`266`, :pr:`277`) `Aaron Spring`_

Internal Changes
~~~~~~~~~~~~~~~~
- Added Python 3.7 and Python 3.8 to the CI. Use the latest version of Python 3
  for development. (:issue:`21`, :pr:`189`) `Aaron Spring`_
- Lint with the latest black. (:issue:`179`, :pr:`191`) `Ray Bell`_
- Update mape algorithm from scikit-learn v0.24.0 and test against it.
  (:issue:`160`, :pr:`230`) `Ray Bell`_
- Pin ``numba`` to ``>=0.52`` to fix CI (:issue:`233`, :pr:`234`) `Ray Bell`_
- Refactor ``asv`` benchmarks. (:pr:`231`) `Aaron Spring`_
- Added tests for nans in correlation metrics (:issue:`246`, :pr:`247`) `Ray Bell`_
- Added tests for weighted metrics against scikit-learn (:pr:`257`) `Ray Bell`_
- Pin ``xhistogram`` to ``>=0.1.2`` and adjust code/documentation so that, as in
  np.histogram, right-most bin is right-edge inclusive where bins are specified
  (:pr:`269`) `Dougie Squire`_
- Reduce warnings. (:issue:`41`, :pr:`268`) `Aaron Spring`_
- Use ``raise_if_dask_computes`` from xarray. (:issue:`272`, :pr:`273`) `Ray Bell`_
- :py:func:`~xskillscore.threshold_brier_score` now carries threshold values as
  coordinates. (:pr:`279`) `Aaron Spring`_


xskillscore v0.0.18 (2020-09-23)
--------------------------------

Features
~~~~~~~~
- Added the sign test described in DelSole and Tippett 2016:
  :py:func:`~xskillscore.sign_test`. (:issue:`133`, :pr:`176`)
  `Aaron Spring`_ and `Dougie Squire`_

Internal Changes
~~~~~~~~~~~~~~~~
- Removed an unused variable in ``_rmse``, resulting in 2x speedup
  (:pr:`182`). `Andrew Huang`_
- Require ``xarray=0.16.1`` (:issue:`183`, :pr:`184`) `Aaron Spring`_

Bug Fixes
~~~~~~~~~
- Fix incompatibility with ``xarray=0.16.1`` in ``apply_ufunc``
  (:issue:`183`, :pr:`184`) `Aaron Spring`_

Documentation
~~~~~~~~~~~~~
- Added ``CONTRIBUTING.md`` to trigger built-in Github
  contribution guide reference (:pr:`181`) `mcsitter`_.


xskillscore v0.0.17 (2020-09-06)
--------------------------------

Features
~~~~~~~~
- Added contingency table :py:func:`~xskillscore.Contingency` and associated metrics
  (:pr:`119`, :pr:`153`). `Dougie Squire`_
- Added :py:func:`~xskillscore.rank_histogram` and :py:func:`~xskillscore.discrimination`
  to probabilistic metrics (:pr:`136`). `Dougie Squire`_
- Added :py:func:`~xskillscore.reliability` to probabilistic metrics (:pr:`164`). `Dougie Squire`_
- Added ``dim`` and ``weights`` kwargs for probabilistic metrics. (:pr:`121`) `Aaron Spring`_
- Added ``keep_attrs`` kwarg for all metrics. (:pr:`122`) `Andrew Huang`_
- Added ranked probability score :py:func:`~xskillscore.rps`. (:pr:`163`) `Aaron Spring`_
- Deterministic metrics now automatically broadcast any non-core dimensions. E.g., a single
  time series can be compared to a gridded product spanning that same time span.
  (:issue:`165`, :issue:`71`, :issue:`156`, :pr:`166`) `Aaron Spring`_

Breaking Changes
~~~~~~~~~~~~~~~~
- Renamed ``dim`` to ``member_dim`` in probabilistic metrics. (:pr:`121`) `Aaron Spring`_
- Argument ``dim`` becomes keyword ``dim=None`` in all metrics.
  (:issue:`137`, :pr:`143`) `Aaron Spring`_
- ``dim=None`` reduces all dimensions as in ``xr.mean(dim=None)``.
  (:issue:`137`, :pr:`143`) `Aaron Spring`_

Bug Fixes
~~~~~~~~~
- Fixes ``weights=None`` type issue with latest version of ``dask``.
  (:issue:`168`, :pr:`171`) `Andrew Huang`_

Documentation
~~~~~~~~~~~~~
- Added ``sphinx`` documentation with full API and a `quick start <quick-start.html>`__ notebook.
  (:pr:`127`) `Riley X. Brady`_ and `Ray Bell`_.

Internal Changes
~~~~~~~~~~~~~~~~
- Added ``utils`` module to house utilities shared across multiple modules
  (:pr:`119`). `Dougie Squire`_
- Added ``conftest.py`` to gather all ``pytest.fixtures``. (:issue:`126`, :pr:`159`).
  `Aaron Spring`_ and `Ray Bell`_
- Removed ``test_np_deterministic`` covered by ``test_metric_results_accurate``.
  (:pr:`159`) `Aaron Spring`_


xskillscore v0.0.16 (2020-07-18)
--------------------------------

Internal Changes
~~~~~~~~~~~~~~~~
- Add community support documents: ``HOWTOCONTRIBUTE.rst``, issue template and pull request
  template. `Aaron Spring`_ and `Ray Bell`_
- Replace ``pandas`` with ``cftime`` in examples and tests. `Aaron Spring`_ and `Ray Bell`_
- Add coveralls for tests coverage. `Aaron Spring`_ and `Ray Bell`_
- Add ``black``, ``flake8``, ``isort``, ``doc8`` and ``pre-commit`` for formatting
  similar to ``climpred``. `Aaron Spring`_ and `Ray Bell`_

Bug Fixes
~~~~~~~~~
- Avoid mutating inputted arrays when `skipna=True`. (:pr:`111`) `Riley X. Brady`_.
- Avoid read-only error that appeared due to not copying input arrays when dealing
  with NaNs. (:pr:`111`) `Riley X. Brady`_.


xskillscore v0.0.15 (2020-03-24)
--------------------------------

Features
~~~~~~~~
- Update the ``XSkillScoreAccessor`` with all metrics. `Ray Bell`_


xskillscore v0.0.14 (2020-03-20)
--------------------------------

Features
~~~~~~~~
- Add ``r2`` as an implementation of ``sklearn.metrics.r2_score``. `Ray Bell`_


xskillscore v0.0.13 (2020-03-17)
--------------------------------

Bug Fixes
~~~~~~~~~
- Fixes https://github.com/xarray-contrib/xskillscore/issues/79 `assignment destination is read-only`
  error when ``skipna=True`` and weights are passed. `Andrew Huang`_


xskillscore v0.0.12 (2020-01-09)
--------------------------------

Internal Changes
~~~~~~~~~~~~~~~~
- ~30-50% speedup for deterministic metrics when ``weights=None``. `Aaron Spring`_


xskillscore v0.0.11 (2020-01-06)
--------------------------------

Features
~~~~~~~~
- Add ``effective_sample_size``, ``pearson_r_eff_p_value``, and ``spearman_r_eff_p_value``
  for computing statistical significance for temporally correlated data with
  autocorrelation. `Riley X. Brady`_


xskillscore v0.0.10 (2019-12-21)
--------------------------------

Deprecations
~~~~~~~~~~~~
- ``mad`` no longer works and is replaced by ``median_absolute_error``. `Riley X. Brady`_

Bug Fixes
~~~~~~~~~
- ``skipna`` for ``pearson_r`` and ``spearman_r`` and their p-values now reports
  accurate results when there are pairwise nans (i.e., nans that occur in different
  indices in ``a`` and ``b``) `Riley X. Brady`_

Testing
~~~~~~~
- Test that results from grid cells in a gridded product match the same value if their time
  series were input directly into functions. `Riley X. Brady`_
- Test that metric results from ``xskillscore`` are the same value as an external package
  (e.g. ``numpy``, ``scipy``, ``sklearn``). `Riley X. Brady`_
- Test that ``skipna=True`` works properly with pairwise nans. `Riley X. Brady`_


.. _`Aaron Spring`: https://github.com/aaronspring
.. _`Ahmed Elashazlly`: https://github.com/ahmedmshazly
.. _`Abderrahmane El Aoudi`: https://github.com/A2ELAOUDI
.. _`Andrew Huang`: https://github.com/ahuang11
.. _`Aryan R. Ganjoo`: https://github.com/AryanRG
.. _`CAOShurong`: https://github.com/CAOShurong
.. _`Boulea7`: https://github.com/Boulea7
.. _`bingdongni`: https://github.com/bingdongni
.. _`Dougie Squire`: https://github.com/dougiesquire
.. _`Kkkakania`: https://github.com/Kkkakania
.. _`mcsitter`: https://github.com/mcsitter
.. _`pranjalbhatia710`: https://github.com/pranjalbhatia710
.. _`Riley X. Brady`: https://github.com/bradyrx
.. _`Ray Bell`: https://github.com/raybellwaves
.. _`Taher Chegini`: https://github.com/cheginit
.. _`Trevor James Smith`: https://github.com/Zeitsperre
.. _`weipeng1999`: https://github.com/weipeng1999
.. _`Zachary Blackwood`: https://github.com/blackary
