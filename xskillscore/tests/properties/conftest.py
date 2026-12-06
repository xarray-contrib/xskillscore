"""Hypothesis settings profiles for the property-based tests.

* ``default``: few examples, used by the regular test suite on every PR.
* ``slow``: many examples, for a more thorough search before a release or when
  changing a metric. Run locally with::

      pytest xskillscore/tests/properties --hypothesis-profile=slow
"""

try:
    from hypothesis import HealthCheck, settings
except ImportError:  # the test modules skip themselves via importorskip
    pass
else:
    _common = dict(
        # xarray/dask overhead makes per-example timing noisy
        deadline=None,
        # print a reproduction blob for every failure, also on CI
        print_blob=True,
        suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
    )
    settings.register_profile("default", max_examples=50, **_common)
    settings.register_profile("slow", max_examples=1000, **_common)
    settings.load_profile("default")
