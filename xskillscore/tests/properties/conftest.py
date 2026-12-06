"""Hypothesis settings profiles for the property-based tests.

* ``default``: few examples, used by the regular test suite on every PR.
* ``slow``: many examples, for a more thorough search before a release or when
  changing a metric. Run locally with::

      pytest xskillscore/tests/properties --hypothesis-profile=slow
"""

import importlib.util

# the test modules skip themselves via importorskip when hypothesis is missing
if importlib.util.find_spec("hypothesis") is not None:
    from hypothesis import HealthCheck, settings

    base = settings(
        # xarray/dask overhead makes per-example timing noisy
        deadline=None,
        # print a reproduction blob for every failure, also on CI
        print_blob=True,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
    )
    settings.register_profile("default", base, max_examples=50)
    settings.register_profile("slow", base, max_examples=1000)
    settings.load_profile("default")
